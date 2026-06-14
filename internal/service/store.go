package service

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

// persistedChunk is the on-disk representation of one indexed document. The embedding is stored
// alongside the text so a restart can rebuild the loom index without re-calling (and re-paying for)
// the embedding API, and so the vectors are reproducible regardless of model nondeterminism.
type persistedChunk struct {
	ID        string    `json:"id"`
	Content   string    `json:"content"`
	Source    string    `json:"source"`
	Embedding []float32 `json:"embedding"`
}

// knowledgeStore is a tiny JSON-file snapshot store for the knowledge base. It is deliberately
// simple (whole-snapshot rewrite on each save): correctness and transparency over write throughput,
// which is appropriate for a low-churn document corpus.
type knowledgeStore struct {
	path string
}

func newKnowledgeStore(path string) *knowledgeStore {
	return &knowledgeStore{path: path}
}

// Load reads the persisted snapshot. A missing file is not an error — it returns (nil, nil),
// signalling a fresh, unseeded knowledge base.
func (s *knowledgeStore) Load() ([]persistedChunk, error) {
	data, err := os.ReadFile(s.path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("store: read %s: %w", s.path, err)
	}

	var chunks []persistedChunk
	if err := json.Unmarshal(data, &chunks); err != nil {
		return nil, fmt.Errorf("store: parse %s: %w", s.path, err)
	}
	return chunks, nil
}

// Save atomically overwrites the snapshot: it writes to a sibling temp file and renames it into
// place, so a crash mid-write can never leave a half-written (corrupt) knowledge base on disk.
func (s *knowledgeStore) Save(chunks []persistedChunk) error {
	dir := filepath.Dir(s.path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("store: mkdir %s: %w", dir, err)
	}

	data, err := json.MarshalIndent(chunks, "", "  ")
	if err != nil {
		return fmt.Errorf("store: marshal: %w", err)
	}

	tmp, err := os.CreateTemp(dir, ".knowledge-*.tmp")
	if err != nil {
		return fmt.Errorf("store: create temp: %w", err)
	}
	tmpName := tmp.Name()
	// Best-effort cleanup if we bail out before the rename succeeds.
	defer os.Remove(tmpName)

	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return fmt.Errorf("store: write temp: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("store: close temp: %w", err)
	}

	if err := os.Rename(tmpName, s.path); err != nil {
		return fmt.Errorf("store: rename into place: %w", err)
	}
	return nil
}
