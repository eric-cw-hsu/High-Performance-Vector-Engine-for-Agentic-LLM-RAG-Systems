use std::simd::prelude::*;

/// SIMD vector lane width optimized for standard 256-bit registers (8 * f32 = 256 bits).
const LANES: usize = 8;

/// Computes cosine similarity between a single query vector and a flattened batch of candidate vectors.
/// This implementation uses direct hardware raw pointers to completely bypass Rust's runtime bounds checking,
/// achieving maximum instruction-level parallelism (ILP) and unlocking aggressive compiler loop unrolling.
///
/// # Safety
/// This function assumes that `dim` is a strict multiple of 8 (LANES), which is guaranteed by
/// industry-standard embedding models (e.g., 768, 1536).
pub fn compute_cosine_similarity_1_to_many(
    query: &[f32],
    candidates: &[f32],
    dim: usize,
    results: &mut [f32],
) {
    // Structural invariant enforcement: RAG dimensions must align with hardware register lanes
    assert!(
        dim % LANES == 0,
        "Fatal: Embedding dimension {} must be a multiple of {}",
        dim,
        LANES
    );

    let batch_size = results.len();

    // Hard memory-safety preconditions: the raw-pointer SIMD loop below bypasses bounds checking,
    // so we must guarantee here (not via debug-only asserts) that every read stays in bounds.
    assert!(
        query.len() >= dim,
        "query slice (len {}) shorter than dimension {}",
        query.len(),
        dim
    );
    assert!(
        candidates.len() >= batch_size * dim,
        "candidates slice (len {}) cannot hold {} vectors of dimension {}",
        candidates.len(),
        batch_size,
        dim
    );

    // Acquire native raw pointers to strip away slice generation overheads and fat-pointer checks
    let query_ptr = query.as_ptr();
    let candidates_ptr = candidates.as_ptr();

    // The query magnitude (||a||^2) is constant across the whole batch, so compute it exactly once
    // instead of recomputing it for every candidate.
    let mut sum_aa_simd = f32x8::splat(0.0);
    let mut offset = 0;
    while offset < dim {
        // Safety: offset + LANES <= dim (dim is a multiple of LANES) and query.len() >= dim.
        unsafe {
            let x = f32x8::from_slice(std::slice::from_raw_parts(query_ptr.add(offset), LANES));
            sum_aa_simd += x * x;
        }
        offset += LANES;
    }
    let dot_aa = sum_aa_simd.reduce_sum();
    let query_norm = dot_aa.sqrt();

    for i in 0..batch_size {
        let start_offset = i * dim;

        let mut sum_ab_simd = f32x8::splat(0.0);
        let mut sum_bb_simd = f32x8::splat(0.0);

        let mut offset = 0;

        // Linear raw pointer traversal runway
        while offset < dim {
            // Safety: Bound checking is bypassed here. offset + LANES <= dim, and the asserts above
            // guarantee both slices are long enough for query[offset..] and candidates[start_offset + offset..].
            unsafe {
                let x = f32x8::from_slice(std::slice::from_raw_parts(query_ptr.add(offset), LANES));
                let y = f32x8::from_slice(std::slice::from_raw_parts(
                    candidates_ptr.add(start_offset + offset),
                    LANES,
                ));

                sum_ab_simd += x * y;
                sum_bb_simd += y * y;
            }

            offset += LANES;
        }

        // Horizontal reduction over unified register registers
        let dot_ab = sum_ab_simd.reduce_sum();
        let dot_bb = sum_bb_simd.reduce_sum();

        results[i] = if dot_aa <= 0.0 || dot_bb <= 0.0 {
            0.0
        } else {
            dot_ab / (query_norm * dot_bb.sqrt())
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_cosine_similarity_perfect_alignment() {
        let dim = 8;
        let query = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let candidates = vec![
            1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
        ];

        let mut results = vec![0.0; 2];
        compute_cosine_similarity_1_to_many(&query, &candidates, dim, &mut results);

        assert!((results[0] - 1.0).abs() < f32::EPSILON);
        assert!((results[1] - 0.0).abs() < f32::EPSILON);
    }
}
