package service

import (
	"context"
	"hash/fnv"
	"math"
	"path/filepath"
	"testing"
)

// fakeEmbedder is a deterministic, network-free embedder for tests: identical text always maps to
// the identical 8-dim unit vector, so an exact-text query is an exact-match (cosine 1.0) retrieval.
type fakeEmbedder struct{ dim int }

func (f *fakeEmbedder) Dimension() int { return f.dim }

func (f *fakeEmbedder) embedOne(text string) []float32 {
	h := fnv.New64a()
	_, _ = h.Write([]byte(text))
	seed := h.Sum64()

	vec := make([]float32, f.dim)
	var norm float64
	for i := 0; i < f.dim; i++ {
		// Cheap deterministic spread across dimensions.
		seed = seed*6364136223846793005 + 1442695040888963407
		v := float64(int64(seed>>33)) / float64(1<<31)
		vec[i] = float32(v)
		norm += v * v
	}
	norm = math.Sqrt(norm)
	if norm > 0 {
		for i := range vec {
			vec[i] = float32(float64(vec[i]) / norm)
		}
	}
	return vec
}

func (f *fakeEmbedder) EmbedDocuments(_ context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i, t := range texts {
		out[i] = f.embedOne(t)
	}
	return out, nil
}

func (f *fakeEmbedder) EmbedQuery(_ context.Context, text string) ([]float32, error) {
	return f.embedOne(text), nil
}

func TestRAGPersistenceRoundTrip(t *testing.T) {
	ctx := context.Background()
	emb := &fakeEmbedder{dim: 8}
	storePath := filepath.Join(t.TempDir(), "knowledge.json")

	// First boot: seeds the two default runbooks and persists them.
	svc, err := NewRAGService(ctx, emb, storePath)
	if err != nil {
		t.Fatalf("NewRAGService (first boot): %v", err)
	}

	// Add a custom document.
	const customText = "Refund policy: full refund within 30 days of purchase."
	chunk, count, err := svc.AddDocument(ctx, customText, "refund-policy.md")
	if err != nil {
		t.Fatalf("AddDocument: %v", err)
	}
	if count != 3 {
		t.Fatalf("expected 3 docs after add (2 seeded + 1), got %d", count)
	}
	svc.Close()

	// Second boot from the SAME store: must reload all 3 documents, NOT re-seed.
	svc2, err := NewRAGService(ctx, emb, storePath)
	if err != nil {
		t.Fatalf("NewRAGService (reload): %v", err)
	}
	defer svc2.Close()

	// An exact-text query for the custom doc must retrieve it after the restart.
	results, err := svc2.Search(ctx, customText)
	if err != nil {
		t.Fatalf("Search after reload: %v", err)
	}
	found := false
	for _, r := range results {
		if r.ID == chunk.ID && r.Content == customText {
			found = true
		}
	}
	if !found {
		t.Fatalf("custom document %q not retrievable after restart; got %+v", chunk.ID, results)
	}

	// Adding another doc after reload must continue id numbering (doc_004), not collide.
	next, _, err := svc2.AddDocument(ctx, "Some new policy text.", "new.md")
	if err != nil {
		t.Fatalf("AddDocument after reload: %v", err)
	}
	if next.ID != "doc_004" {
		t.Fatalf("expected continued id doc_004 after reload, got %s", next.ID)
	}
}
