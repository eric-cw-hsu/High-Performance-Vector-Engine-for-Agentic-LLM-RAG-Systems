//! C-ABI surface for linking the HNSW engine into other languages (notably Go via cgo).
//!
//! Ownership model: `loom_new` hands out an opaque `*mut HnswEngine` allocated on the Rust heap.
//! The caller is responsible for eventually passing it back to `loom_free`. All other calls borrow
//! the pointer and must not be invoked concurrently with a mutating call (`loom_insert`) — callers
//! are expected to serialize writes (e.g. behind a Go `sync.RWMutex`). Concurrent `loom_search`
//! calls are safe because they only read.
//!
//! Every entry point is wrapped in `catch_unwind`: a Rust panic must never unwind across the FFI
//! boundary (that is undefined behaviour), so panics are converted into sentinel return values.

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::engine::HnswEngine;

/// Sentinel returned by `loom_insert` when the operation panicked or inputs were rejected.
pub const LOOM_INSERT_ERROR: usize = usize::MAX;

/// Allocates a new engine and returns an owning pointer, or null on failure.
///
/// # Safety
/// The returned pointer must be released exactly once with [`loom_free`].
#[no_mangle]
pub extern "C" fn loom_new(
    dimension: usize,
    max_neighbors: usize,
    max_level: usize,
) -> *mut HnswEngine {
    let result = catch_unwind(|| Box::into_raw(Box::new(HnswEngine::new(
        dimension,
        max_neighbors,
        max_level,
    ))));
    result.unwrap_or(std::ptr::null_mut())
}

/// Releases an engine previously returned by [`loom_new`]. Passing null is a no-op.
///
/// # Safety
/// `ptr` must be a pointer returned by [`loom_new`] that has not already been freed.
#[no_mangle]
pub unsafe extern "C" fn loom_free(ptr: *mut HnswEngine) {
    if ptr.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(Box::from_raw(ptr));
    }));
}

/// Inserts a vector and returns its assigned node id, or [`LOOM_INSERT_ERROR`] on failure
/// (null pointer, null data, dimension mismatch, or panic).
///
/// # Safety
/// `ptr` must be valid and not freed; `vec` must point to at least `len` readable `f32`s.
#[no_mangle]
pub unsafe extern "C" fn loom_insert(ptr: *mut HnswEngine, vec: *const f32, len: usize) -> usize {
    if ptr.is_null() || vec.is_null() {
        return LOOM_INSERT_ERROR;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let engine = &mut *ptr;
        if len != engine.dimension() {
            return LOOM_INSERT_ERROR;
        }
        let slice = std::slice::from_raw_parts(vec, len);
        engine.insert(slice)
    }));
    result.unwrap_or(LOOM_INSERT_ERROR)
}

/// Runs a k-NN search. Writes up to `k` results into the caller-provided `out_ids` and
/// `out_dists` buffers (each at least `k` long) and returns the number actually written.
/// Returns 0 on any error.
///
/// # Safety
/// `ptr` must be valid; `query` must point to at least `len` readable `f32`s; `out_ids` and
/// `out_dists` must each point to at least `k` writable elements.
#[no_mangle]
pub unsafe extern "C" fn loom_search(
    ptr: *const HnswEngine,
    query: *const f32,
    len: usize,
    k: usize,
    out_ids: *mut usize,
    out_dists: *mut f32,
) -> usize {
    if ptr.is_null() || query.is_null() || out_ids.is_null() || out_dists.is_null() || k == 0 {
        return 0;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let engine = &*ptr;
        if len != engine.dimension() {
            return 0;
        }
        let q = std::slice::from_raw_parts(query, len);
        let hits = engine.search(q, k);
        for (i, (id, dist)) in hits.iter().enumerate() {
            *out_ids.add(i) = *id;
            *out_dists.add(i) = *dist;
        }
        hits.len()
    }));
    result.unwrap_or(0)
}

/// Returns the number of vectors currently indexed (0 on null/panic).
///
/// # Safety
/// `ptr` must be a valid, non-freed engine pointer.
#[no_mangle]
pub unsafe extern "C" fn loom_count(ptr: *const HnswEngine) -> usize {
    if ptr.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| (*ptr).len())).unwrap_or(0)
}
