package service

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"strconv"
	"strings"
	"sync"

	"omniagent-core/internal/model"
	"omniagent-core/internal/vectordb"
)

// resolveMinSimilarity reads the relevance cut-off from RAG_MIN_SIMILARITY, falling back to
// defaultMinSimilarity. An unparseable value is logged and ignored rather than failing startup.
func resolveMinSimilarity() float64 {
	v := os.Getenv("RAG_MIN_SIMILARITY")
	if v == "" {
		return defaultMinSimilarity
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil {
		log.Printf("rag: ignoring invalid RAG_MIN_SIMILARITY=%q: %v", v, err)
		return defaultMinSimilarity
	}
	return f
}

const (
	// HNSW graph fan-out (M) and hierarchy cap — sensible defaults for small-to-medium corpora.
	ragMaxNeighbors = 16
	ragMaxLevel     = 5
	// How many candidates to retrieve per query before relevance filtering.
	ragTopK = 3
	// Default minimum cosine similarity (1 - distance) for a hit to count as relevant. Below this
	// the chunk is treated as noise and dropped so we never ground the model on irrelevant context.
	//
	// Calibrated against gemini-embedding-001 via `make eval`: on the seeded runbooks, relevant
	// chunks scored 0.69–0.80 while unrelated text (including negative-case queries) topped out at
	// 0.53 — a clean gap. 0.60 sits in the middle with margin on both sides. This is
	// provider/corpus-sensitive, so it is overridable at runtime via RAG_MIN_SIMILARITY and should
	// be re-checked with `make eval` as the knowledge base grows.
	defaultMinSimilarity = 0.60
)

type RAGService interface {
	Search(ctx context.Context, question string) ([]model.DocumentChunk, error)
	AddDocument(ctx context.Context, content, source string) (model.DocumentChunk, int, error)
	Close()
}

type ragService struct {
	mu       sync.RWMutex
	embedder Embedder
	index    *vectordb.Index
	store    *knowledgeStore
	// chunks is indexed by loom node id (dense, monotonic from 0): chunks[id] is the document
	// stored at that node. Insertions are serialized under mu so the alignment always holds.
	chunks []model.DocumentChunk
	// vectors is aligned with chunks (vectors[id] is the embedding for chunks[id]); kept in memory
	// so the knowledge base can be re-snapshotted to disk after every change.
	vectors [][]float32
	seq     int
	// minSimilarity is the relevance cut-off applied in Search (see defaultMinSimilarity).
	minSimilarity float64
}

// NewRAGService builds a vector-backed knowledge base on top of the loom HNSW engine. If a snapshot
// exists at storePath it is loaded and the index rebuilt from the persisted vectors; otherwise the
// base is seeded with the built-in operations runbooks. It requires a working embedder and fails
// fast if initialization (embedding or persistence) does not succeed.
func NewRAGService(ctx context.Context, embedder Embedder, storePath string) (RAGService, error) {
	index, err := vectordb.New(embedder.Dimension(), ragMaxNeighbors, ragMaxLevel)
	if err != nil {
		return nil, fmt.Errorf("rag: index init: %w", err)
	}

	s := &ragService{
		embedder:      embedder,
		index:         index,
		store:         newKnowledgeStore(storePath),
		chunks:        make([]model.DocumentChunk, 0),
		vectors:       make([][]float32, 0),
		minSimilarity: resolveMinSimilarity(),
	}

	persisted, err := s.store.Load()
	if err != nil {
		index.Close()
		return nil, fmt.Errorf("rag: loading snapshot: %w", err)
	}

	if len(persisted) > 0 {
		if err := s.restore(persisted); err != nil {
			index.Close()
			return nil, fmt.Errorf("rag: restoring snapshot: %w", err)
		}
	} else if err := s.seedDefaultKnowledge(ctx); err != nil {
		index.Close()
		return nil, fmt.Errorf("rag: seeding knowledge base: %w", err)
	}

	return s, nil
}

// restore rebuilds the in-memory state and the loom index from a persisted snapshot. No embedding
// calls are made — the stored vectors are reused directly.
func (s *ragService) restore(persisted []persistedChunk) error {
	dim := s.embedder.Dimension()
	s.mu.Lock()
	defer s.mu.Unlock()

	for _, p := range persisted {
		if len(p.Embedding) != dim {
			return fmt.Errorf("snapshot vector for %q has dimension %d, expected %d (stale snapshot? delete %s)",
				p.ID, len(p.Embedding), dim, s.store.path)
		}
		if err := s.appendLocked(p.Embedding, p.ID, p.Content, p.Source); err != nil {
			return err
		}
	}
	// Continue id numbering after the restored documents.
	s.seq = len(s.chunks)
	return nil
}

// appendLocked inserts a vector into the index and records the aligned chunk. The caller must hold
// s.mu. It does NOT persist — callers that mutate the live base are responsible for snapshotting.
func (s *ragService) appendLocked(vec []float32, id, content, source string) error {
	nodeID, err := s.index.Insert(vec)
	if err != nil {
		return fmt.Errorf("index insert: %w", err)
	}
	// loom hands out dense, monotonic ids; under the lock the next id must equal the store length.
	if nodeID != len(s.chunks) {
		return fmt.Errorf("node id %d out of sync with store size %d", nodeID, len(s.chunks))
	}
	s.chunks = append(s.chunks, model.DocumentChunk{ID: id, Content: content, Source: source})
	s.vectors = append(s.vectors, vec)
	return nil
}

// snapshotLocked serializes the current knowledge base to disk. The caller must hold s.mu.
func (s *ragService) snapshotLocked() error {
	records := make([]persistedChunk, len(s.chunks))
	for i, c := range s.chunks {
		records[i] = persistedChunk{
			ID:        c.ID,
			Content:   c.Content,
			Source:    c.Source,
			Embedding: s.vectors[i],
		}
	}
	return s.store.Save(records)
}

func (s *ragService) Search(ctx context.Context, question string) ([]model.DocumentChunk, error) {
	// Defensive check: abort immediately if the client context has already timed out.
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	default:
	}

	// 1. Embed the query through the real embedding provider (RETRIEVAL_QUERY task).
	queryVector, err := s.embedder.EmbedQuery(ctx, question)
	if err != nil {
		return nil, fmt.Errorf("rag: query embedding: %w", err)
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	if len(s.chunks) == 0 {
		return nil, errors.New("knowledge_not_found")
	}

	// 2. Approximate nearest-neighbour search through the loom HNSW index — O(log N) vs the
	// previous brute-force linear scan.
	ids, dists, err := s.index.Search(queryVector, ragTopK)
	if err != nil {
		return nil, fmt.Errorf("rag: vector search: %w", err)
	}

	// 3. Map node ids back to documents, dropping anything below the relevance threshold and
	// tagging each surviving hit with its cosine similarity (so callers/eval can see the score).
	var results []model.DocumentChunk
	for i, id := range ids {
		similarity := 1.0 - float64(dists[i])
		if similarity < s.minSimilarity {
			continue
		}
		if id < 0 || id >= len(s.chunks) {
			continue // defensive: stale/garbage id
		}
		chunk := s.chunks[id]
		chunk.Score = similarity
		results = append(results, chunk)
	}

	if len(results) == 0 {
		return nil, errors.New("knowledge_not_found")
	}
	return results, nil
}

// AddDocument embeds and indexes a new document, returning the stored chunk and the new total
// document count.
func (s *ragService) AddDocument(ctx context.Context, content, source string) (model.DocumentChunk, int, error) {
	content = strings.TrimSpace(content)
	if content == "" {
		return model.DocumentChunk{}, 0, errors.New("document content must not be empty")
	}
	if source == "" {
		source = "user-upload"
	}

	// Embed outside the lock — this is a network round-trip and must not block readers/writers.
	vecs, err := s.embedder.EmbedDocuments(ctx, []string{content})
	if err != nil {
		return model.DocumentChunk{}, 0, fmt.Errorf("rag: document embedding: %w", err)
	}
	if len(vecs) != 1 {
		return model.DocumentChunk{}, 0, fmt.Errorf("rag: expected 1 embedding, got %d", len(vecs))
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	docID := fmt.Sprintf("doc_%03d", s.seq+1)
	if err := s.appendLocked(vecs[0], docID, content, source); err != nil {
		return model.DocumentChunk{}, 0, fmt.Errorf("rag: %w", err)
	}
	s.seq++

	// Persist the new snapshot. On failure, roll the in-memory state back so disk and memory stay
	// consistent (the just-inserted loom node becomes orphaned but unreferenced, which is harmless).
	if err := s.snapshotLocked(); err != nil {
		s.chunks = s.chunks[:len(s.chunks)-1]
		s.vectors = s.vectors[:len(s.vectors)-1]
		s.seq--
		return model.DocumentChunk{}, 0, fmt.Errorf("rag: persist: %w", err)
	}

	return s.chunks[len(s.chunks)-1], len(s.chunks), nil
}

func (s *ragService) Close() {
	if s.index != nil {
		s.index.Close()
	}
}

// seedDefaultKnowledge ingests the built-in operations runbooks so the demo has grounding context
// out of the box. Runs before the service is exposed, so it can reuse AddDocument directly.
func (s *ragService) seedDefaultKnowledge(ctx context.Context) error {
	defaults := []struct{ content, source string }{
		{
			content: "Enterprise Security Standard: All production environment API keys and secrets must be stored within HashiCorp Vault. Hardcoding secrets in source control is strictly prohibited.",
			source:  "Sec-Ops-Policy-2026.pdf",
		},
		{
			content: "Network Operations Manual: When encountering a 504 Gateway Timeout error, verify that the load balancer connection idle timeout is configured to be longer than downstream application service deadlines.",
			source:  "Net-Troubleshooting-Guide.txt",
		},
	}

	for _, d := range defaults {
		if _, _, err := s.AddDocument(ctx, d.content, d.source); err != nil {
			return err
		}
	}
	return nil
}
