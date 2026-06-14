package vectordb

import "testing"

// Exercises the full cgo round-trip against the statically linked Rust engine: allocate, insert,
// search, count, free. Requires loom_engine/target/release/libengine.a to be built (see Makefile).
func TestIndexInsertAndSearch(t *testing.T) {
	const dim = 8
	idx, err := New(dim, 16, 5)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer idx.Close()

	// Eight orthogonal unit vectors; each is its own nearest neighbour.
	for axis := 0; axis < dim; axis++ {
		v := make([]float32, dim)
		v[axis] = 1.0
		id, err := idx.Insert(v)
		if err != nil {
			t.Fatalf("Insert axis %d: %v", axis, err)
		}
		if id != axis {
			t.Fatalf("expected dense id %d, got %d", axis, id)
		}
	}

	if got := idx.Len(); got != dim {
		t.Fatalf("Len = %d, want %d", got, dim)
	}

	// An exact-match query must return its own node as the closest hit at ~zero distance.
	for axis := 0; axis < dim; axis++ {
		q := make([]float32, dim)
		q[axis] = 1.0
		ids, dists, err := idx.Search(q, 1)
		if err != nil {
			t.Fatalf("Search axis %d: %v", axis, err)
		}
		if len(ids) != 1 {
			t.Fatalf("axis %d: expected 1 hit, got %d", axis, len(ids))
		}
		if ids[0] != axis {
			t.Fatalf("axis %d: nearest id = %d, want %d", axis, ids[0], axis)
		}
		if dists[0] > 1e-4 {
			t.Fatalf("axis %d: self-distance = %f, want ~0", axis, dists[0])
		}
	}
}

func TestIndexDimensionValidation(t *testing.T) {
	if _, err := New(7, 16, 5); err == nil {
		t.Fatal("expected error for non-multiple-of-8 dimension")
	}

	idx, err := New(8, 16, 5)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer idx.Close()

	if _, err := idx.Insert([]float32{1, 2, 3}); err != ErrDimensionMismatch {
		t.Fatalf("Insert wrong dim: got %v, want ErrDimensionMismatch", err)
	}
	if _, _, err := idx.Search([]float32{1, 2, 3}, 5); err != ErrDimensionMismatch {
		t.Fatalf("Search wrong dim: got %v, want ErrDimensionMismatch", err)
	}
}

func TestIndexCloseIsIdempotent(t *testing.T) {
	idx, err := New(8, 16, 5)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	idx.Close()
	idx.Close() // must not panic or double-free

	if _, err := idx.Insert(make([]float32, 8)); err != ErrClosed {
		t.Fatalf("Insert after close: got %v, want ErrClosed", err)
	}
}
