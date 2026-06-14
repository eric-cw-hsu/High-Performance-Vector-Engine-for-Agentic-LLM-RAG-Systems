//! End-to-end k-NN search benchmark: the HNSW approximate engine vs. the brute-force linear scan
//! it is meant to replace.
//!
//! Brute force (`search_exact`) is the canonical baseline algorithm for nearest-neighbor search:
//! it scans every vector, so it is exact (100% recall) but O(N). The HNSW path (`search`) trades a
//! small, measured amount of recall for O(log N) traversal. Benchmarking them side by side at
//! several corpus sizes shows the speedup widening as N grows.
//!
//! Run with: `cargo bench --bench search_bench`

use std::cell::Cell;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use engine::engine::HnswEngine;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const NUM_QUERIES: usize = 128;

const DIM: usize = 768; // Gemini embedding dimension used by the service
const MAX_NEIGHBORS: usize = 16;
const MAX_LEVEL: usize = 5;
const EF: usize = 64;
const CLUSTERS: usize = 256;
const K: usize = 10;
const NOISE: f32 = 0.02;

fn unit_center(rng: &mut StdRng) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    let mut norm = 0.0f32;
    for x in v.iter_mut() {
        *x = rng.gen_range(-1.0..1.0);
        norm += *x * *x;
    }
    let norm = norm.sqrt();
    for x in v.iter_mut() {
        *x /= norm;
    }
    v
}

fn clustered(rng: &mut StdRng, centers: &[Vec<f32>]) -> Vec<f32> {
    let c = &centers[rng.gen_range(0..centers.len())];
    let mut v = vec![0.0f32; DIM];
    for i in 0..DIM {
        v[i] = c[i] + rng.gen_range(-NOISE..NOISE);
    }
    v
}

/// Builds a clustered index of `n` vectors plus a pool of held-out queries, deterministically.
fn build(n: usize) -> (HnswEngine, Vec<Vec<f32>>) {
    let mut rng = StdRng::seed_from_u64(7);
    let centers: Vec<Vec<f32>> = (0..CLUSTERS).map(|_| unit_center(&mut rng)).collect();

    let mut engine = HnswEngine::new(DIM, MAX_NEIGHBORS, MAX_LEVEL);
    engine.set_ef_construction(EF);
    for _ in 0..n {
        let v = clustered(&mut rng, &centers);
        engine.insert(&v);
    }
    // A pool of distinct queries so the timed loop touches varied regions of the graph rather than
    // hammering one cached traversal path (which would flatter the ANN numbers).
    let queries: Vec<Vec<f32>> = (0..NUM_QUERIES).map(|_| clustered(&mut rng, &centers)).collect();
    (engine, queries)
}

fn bench_search(c: &mut Criterion) {
    let mut group = c.benchmark_group("knn_search_768d");

    for &n in &[10_000usize, 50_000] {
        // The index is built once per size, outside the timed loop.
        let (engine, queries) = build(n);

        // Baseline algorithm: exact brute-force linear scan over all N vectors.
        group.bench_with_input(BenchmarkId::new("BruteForce_LinearScan", n), &n, |b, _| {
            let i = Cell::new(0usize);
            b.iter(|| {
                let q = &queries[i.get() % queries.len()];
                i.set(i.get().wrapping_add(1));
                engine.search_exact(q, K)
            })
        });

        // The HNSW approximate-nearest-neighbor search.
        group.bench_with_input(BenchmarkId::new("HNSW_ANN", n), &n, |b, _| {
            let i = Cell::new(0usize);
            b.iter(|| {
                let q = &queries[i.get() % queries.len()];
                i.set(i.get().wrapping_add(1));
                engine.search(q, K)
            })
        });
    }

    group.finish();
}

criterion_group!(benches, bench_search);
criterion_main!(benches);
