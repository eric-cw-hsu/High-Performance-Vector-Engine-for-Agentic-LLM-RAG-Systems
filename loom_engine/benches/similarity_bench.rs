// 🚀 FIX 1: Explicitly authorize the benchmarking binary crate to use experimental SIMD features
#![feature(portable_simd)]

use criterion::{criterion_group, criterion_main, Criterion};
// 🚀 FIX 2: Align with the dynamic [lib] name "engine" defined inside your Cargo.toml
use engine::core::compute_cosine_similarity_1_to_many;
use std::simd::prelude::*;

const LANES: usize = 8;

// --- Mocking the Baseline 1-to-1 Legacy Logic for precise control match ---

fn legacy_calculate_cosine_similarity_matrix(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    let (chunks_a, remainder_a) = a.as_chunks::<LANES>();
    let (chunks_b, remainder_b) = b.as_chunks::<LANES>();

    let mut mul_a_b_simd = f32x8::splat(0.0);
    let mut mul_a_a_simd = f32x8::splat(0.0);
    let mut mul_b_b_simd = f32x8::splat(0.0);

    for (chunk_a, chunk_b) in chunks_a.iter().zip(chunks_b.iter()) {
        let x = f32x8::from_array(*chunk_a);
        let y = f32x8::from_array(*chunk_b);

        mul_a_b_simd += x * y;
        mul_a_a_simd += x * x;
        mul_b_b_simd += y * y;
    }

    let mut dot_product_a_b = mul_a_b_simd.reduce_sum();
    let mut dot_product_a_a = mul_a_a_simd.reduce_sum();
    let mut dot_product_b_b = mul_b_b_simd.reduce_sum();

    for (x, y) in remainder_a.iter().zip(remainder_b.iter()) {
        dot_product_a_b += x * y;
        dot_product_a_a += x * x;
        dot_product_b_b += y * y;
    }

    (dot_product_a_b, dot_product_a_a, dot_product_b_b)
}

fn legacy_compute_cosine_similarity(vec_a: &[f32], vec_b: &[f32]) -> f32 {
    let (dot_ab, dot_aa, dot_bb) = legacy_calculate_cosine_similarity_matrix(vec_a, vec_b);
    if dot_aa <= 0.0 || dot_bb <= 0.0 {
        0.0
    } else {
        dot_ab / (dot_aa.sqrt() * dot_bb.sqrt())
    }
}

// --- Pure scalar baseline: a plain element-wise loop, no explicit SIMD types ---
// This is the "obvious" implementation a non-vectorized version would use; comparing it against
// the hand-vectorized f32x8 kernel isolates the speedup attributable to explicit SIMD.
fn scalar_compute_cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot_ab = 0.0f32;
    let mut dot_aa = 0.0f32;
    let mut dot_bb = 0.0f32;
    for i in 0..a.len() {
        dot_ab += a[i] * b[i];
        dot_aa += a[i] * a[i];
        dot_bb += b[i] * b[i];
    }
    if dot_aa <= 0.0 || dot_bb <= 0.0 {
        0.0
    } else {
        dot_ab / (dot_aa.sqrt() * dot_bb.sqrt())
    }
}

// --- Benchmark Runner Engine ---

fn run_similarity_benchmarks(c: &mut Criterion) {
    let dim = 1536;
    let batch_size = 1000;

    let query = vec![0.5f32; dim];
    let candidates = vec![0.5f32; dim * batch_size];
    let mut results = vec![0.0f32; batch_size];

    let mut group = c.benchmark_group("Vector_Similarity_Scan_1536_Dim");

    // Baseline: pure scalar element-wise loop (no explicit SIMD).
    group.bench_function("Scalar_Elementwise_Loop", |b| {
        b.iter(|| {
            for i in 0..batch_size {
                let offset = i * dim;
                let cand_slice = &candidates[offset..offset + dim];
                results[i] = scalar_compute_cosine_similarity(&query, cand_slice);
            }
        })
    });

    // Test Control Path: Legacy 1-to-1 Loop configuration
    group.bench_function("Legacy_1_to_1_Iterative_Loop", |b| {
        b.iter(|| {
            for i in 0..batch_size {
                let offset = i * dim;
                let cand_slice = &candidates[offset..offset + dim];
                results[i] = legacy_compute_cosine_similarity(&query, cand_slice);
            }
        })
    });

    // Test Experimental Path: Heavy 1-to-Many register loop using load_or_default
    group.bench_function("Refactored_1_to_Many_Hardware_Furnace", |b| {
        b.iter(|| {
            compute_cosine_similarity_1_to_many(&query, &candidates, dim, &mut results);
        })
    });

    group.finish();
}

criterion_group!(benches, run_similarity_benchmarks);
criterion_main!(benches);
