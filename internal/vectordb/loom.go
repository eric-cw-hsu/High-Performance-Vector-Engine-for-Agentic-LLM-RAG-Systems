// Package vectordb is the cgo bridge to the loom_engine HNSW vector index (Rust, statically linked).
//
// Build prerequisite: the Rust static library must be compiled first:
//
//	cd loom_engine && cargo build --release
//
// which produces loom_engine/target/release/libengine.a that the directives below link against.
package vectordb

/*
#cgo LDFLAGS: -L${SRCDIR}/../../loom_engine/target/release -lengine -lm -ldl
#cgo darwin LDFLAGS: -framework CoreFoundation -framework Security
#include <stdlib.h>
#include <stddef.h>

extern void*  loom_new(size_t dimension, size_t max_neighbors, size_t max_level);
extern void   loom_free(void* ptr);
extern size_t loom_insert(void* ptr, const float* vec, size_t len);
extern size_t loom_search(const void* ptr, const float* query, size_t len, size_t k,
                          size_t* out_ids, float* out_dists);
extern size_t loom_count(const void* ptr);
*/
import "C"

import (
	"errors"
	"runtime"
	"sync"
	"unsafe"
)

// insertError mirrors LOOM_INSERT_ERROR (usize::MAX) returned by the Rust FFI on failure.
const insertError = ^uint64(0)

var (
	// ErrClosed is returned when operating on an index that has already been freed.
	ErrClosed = errors.New("vectordb: index is closed")
	// ErrDimensionMismatch is returned when a vector's length does not match the index dimension.
	ErrDimensionMismatch = errors.New("vectordb: vector dimension mismatch")
	// ErrInsertFailed is returned when the engine rejects an insert.
	ErrInsertFailed = errors.New("vectordb: insert failed")
)

// Index is a thread-safe handle to a Rust-side HNSW engine.
//
// The engine itself is not internally synchronized, so all access is guarded here: writes
// (Insert) take the write lock, reads (Search/Len) take the read lock. This is safe because the
// Rust search path only borrows the engine immutably, allowing concurrent reads.
type Index struct {
	mu  sync.RWMutex
	ptr unsafe.Pointer // *HnswEngine
	dim int
}

// New allocates an HNSW index. dimension must be a multiple of 8 (a hard SIMD constraint in the
// engine). maxNeighbors is the graph fan-out (M); maxLevel caps the hierarchy height.
func New(dimension, maxNeighbors, maxLevel int) (*Index, error) {
	if dimension <= 0 || dimension%8 != 0 {
		return nil, errors.New("vectordb: dimension must be a positive multiple of 8")
	}
	ptr := C.loom_new(C.size_t(dimension), C.size_t(maxNeighbors), C.size_t(maxLevel))
	if ptr == nil {
		return nil, errors.New("vectordb: failed to allocate engine")
	}
	idx := &Index{ptr: ptr, dim: dimension}
	// Safety net: free the Rust allocation if the caller forgets to Close.
	runtime.SetFinalizer(idx, func(i *Index) { i.Close() })
	return idx, nil
}

// Dimension reports the vector width this index accepts.
func (i *Index) Dimension() int { return i.dim }

// Insert adds a vector and returns its assigned node id. Node ids are dense and monotonic,
// starting at 0, matching insertion order.
func (i *Index) Insert(vec []float32) (int, error) {
	if len(vec) != i.dim {
		return 0, ErrDimensionMismatch
	}
	i.mu.Lock()
	defer i.mu.Unlock()
	if i.ptr == nil {
		return 0, ErrClosed
	}

	id := uint64(C.loom_insert(
		i.ptr,
		(*C.float)(unsafe.Pointer(&vec[0])),
		C.size_t(len(vec)),
	))
	if id == insertError {
		return 0, ErrInsertFailed
	}
	return int(id), nil
}

// Search returns up to k nearest neighbours as parallel slices of node ids and their cosine
// distances (ascending — closest first).
func (i *Index) Search(query []float32, k int) ([]int, []float32, error) {
	if len(query) != i.dim {
		return nil, nil, ErrDimensionMismatch
	}
	if k <= 0 {
		return nil, nil, nil
	}
	i.mu.RLock()
	defer i.mu.RUnlock()
	if i.ptr == nil {
		return nil, nil, ErrClosed
	}

	outIDs := make([]C.size_t, k)
	outDists := make([]C.float, k)

	n := int(C.loom_search(
		i.ptr,
		(*C.float)(unsafe.Pointer(&query[0])),
		C.size_t(len(query)),
		C.size_t(k),
		&outIDs[0],
		&outDists[0],
	))

	ids := make([]int, n)
	dists := make([]float32, n)
	for j := 0; j < n; j++ {
		ids[j] = int(outIDs[j])
		dists[j] = float32(outDists[j])
	}
	return ids, dists, nil
}

// Len reports how many vectors are currently indexed.
func (i *Index) Len() int {
	i.mu.RLock()
	defer i.mu.RUnlock()
	if i.ptr == nil {
		return 0
	}
	return int(C.loom_count(i.ptr))
}

// Close releases the underlying Rust allocation. It is idempotent.
func (i *Index) Close() {
	i.mu.Lock()
	defer i.mu.Unlock()
	if i.ptr != nil {
		C.loom_free(i.ptr)
		i.ptr = nil
		runtime.SetFinalizer(i, nil)
	}
}
