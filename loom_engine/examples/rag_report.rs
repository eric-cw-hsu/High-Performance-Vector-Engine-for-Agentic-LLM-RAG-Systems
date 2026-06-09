//! End-to-end benchmark report for the loom HNSW engine.
//!
//! Produces the headline numbers for the RAG retrieval path: build throughput, ANN-vs-brute-force
//! latency across corpus sizes, and recall@k of the approximate search measured against the exact
//! brute-force ground truth.
//!
//! Run with: `cargo run --release --example rag_report`
//!
//! Methodology note: the dataset is *clustered* synthetic data (random unit cluster centers +
//! small per-dimension noise tuned so intra-cluster cosine similarity is ~0.9) rather than uniform
//! random vectors. Real embedding spaces have this kind of cluster structure, which is the regime
//! HNSW is designed for; uniform-random high-dimensional data is a pathological worst case that
//! understates recall and is not representative of an embedding workload.

use std::collections::HashSet;
use std::time::Instant;

use engine::engine::HnswEngine;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const DIM: usize = 768; // matches the Gemini embedding dimension used by the Go service
const MAX_NEIGHBORS: usize = 16;
const MAX_LEVEL: usize = 5;
// Candidate-list width for build and search. Standard HNSW uses ~100-200 for high recall.
const EF: usize = 64;
const K: usize = 10;
const NUM_CLUSTERS: usize = 512;
const NUM_QUERIES: usize = 200;
// Per-dimension noise. Centers are unit-norm (~0.036/dim over 768 dims); this keeps intra-cluster
// cosine similarity around 0.9, mimicking topically-related embeddings.
const NOISE: f32 = 0.02;

/// Generates a clustered vector: pick a cluster, return its center perturbed by bounded noise.
fn clustered_vector(rng: &mut StdRng, centers: &[Vec<f32>], noise: f32) -> Vec<f32> {
    let c = &centers[rng.gen_range(0..centers.len())];
    let mut v = vec![0.0f32; DIM];
    for i in 0..DIM {
        v[i] = c[i] + rng.gen_range(-noise..noise);
    }
    v
}

fn random_unit_center(rng: &mut StdRng) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    let mut norm = 0.0f32;
    for i in 0..DIM {
        v[i] = rng.gen_range(-1.0..1.0);
        norm += v[i] * v[i];
    }
    let norm = norm.sqrt();
    for x in v.iter_mut() {
        *x /= norm;
    }
    v
}

fn run_for_size(n: usize, centers: &[Vec<f32>], rng: &mut StdRng) {
    // ---- Build the index and measure insertion throughput ----
    let mut engine = HnswEngine::new(DIM, MAX_NEIGHBORS, MAX_LEVEL);
    engine.set_ef_construction(EF);
    let dataset: Vec<Vec<f32>> = (0..n).map(|_| clustered_vector(rng, centers, NOISE)).collect();

    let build_start = Instant::now();
    for v in &dataset {
        engine.insert(v);
    }
    let build_elapsed = build_start.elapsed();
    let inserts_per_sec = n as f64 / build_elapsed.as_secs_f64();

    // ---- Prepare held-out queries (same distribution, fresh noise) ----
    let queries: Vec<Vec<f32>> = (0..NUM_QUERIES)
        .map(|_| clustered_vector(rng, centers, NOISE))
        .collect();

    // ---- Measure ANN search latency + recall against exact ground truth ----
    let mut ann_nanos = 0u128;
    let mut exact_nanos = 0u128;
    let mut hits = 0usize;
    let mut total = 0usize;

    for q in &queries {
        let t_ann = Instant::now();
        let ann = engine.search(q, K);
        ann_nanos += t_ann.elapsed().as_nanos();

        let t_exact = Instant::now();
        let exact = engine.search_exact(q, K);
        exact_nanos += t_exact.elapsed().as_nanos();

        let truth: HashSet<usize> = exact.iter().map(|(id, _)| *id).collect();
        for (id, _) in &ann {
            if truth.contains(id) {
                hits += 1;
            }
        }
        total += exact.len();
    }

    let ann_us = ann_nanos as f64 / NUM_QUERIES as f64 / 1000.0;
    let exact_us = exact_nanos as f64 / NUM_QUERIES as f64 / 1000.0;
    let speedup = exact_us / ann_us;
    let recall = hits as f64 / total as f64;

    println!(
        "  N = {:>6} | build {:>6.0} vec/s | ANN {:>8.1} µs | exact {:>9.1} µs | speedup {:>6.1}x | recall@{} {:.3}",
        n, inserts_per_sec, ann_us, exact_us, speedup, K, recall
    );
}

fn main() {
    let mut rng = StdRng::seed_from_u64(42);
    let centers: Vec<Vec<f32>> = (0..NUM_CLUSTERS)
        .map(|_| random_unit_center(&mut rng))
        .collect();

    println!(
        "loom HNSW report  (dim={}, M={}, max_level={}, clusters={}, queries={}, k={})",
        DIM, MAX_NEIGHBORS, MAX_LEVEL, NUM_CLUSTERS, NUM_QUERIES, K
    );
    println!("{}", "-".repeat(110));

    for &n in &[1_000usize, 10_000, 50_000] {
        run_for_size(n, &centers, &mut rng);
    }
}
