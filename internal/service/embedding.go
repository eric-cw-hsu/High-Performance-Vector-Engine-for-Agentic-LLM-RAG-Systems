package service

import (
	"context"
	"errors"
	"fmt"

	"google.golang.org/genai"
)

// TaskType hints to the embedding model how the vector will be used, which lets it produce
// vectors better suited for asymmetric retrieval (a document indexed once, queried by short
// questions). Query and document embeddings must use matching task types to be comparable.
const (
	taskTypeRetrievalDocument = "RETRIEVAL_DOCUMENT"
	taskTypeRetrievalQuery    = "RETRIEVAL_QUERY"
)

// Embedder turns text into dense vectors. Like AgentBrain, it is an interface so the backing
// provider (Gemini today) can be swapped without touching the RAG pipeline.
type Embedder interface {
	// EmbedDocuments embeds passages destined for the index (RETRIEVAL_DOCUMENT task).
	EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error)
	// EmbedQuery embeds a single search query (RETRIEVAL_QUERY task).
	EmbedQuery(ctx context.Context, text string) ([]float32, error)
	// Dimension reports the fixed output dimensionality of produced vectors.
	Dimension() int
}

type geminiEmbedder struct {
	client    *genai.Client
	modelName string
	dimension int
}

// NewGeminiEmbedder builds a Gemini-backed embedder. An API key is mandatory — there is no
// offline fallback, so a missing key fails fast at startup rather than silently degrading recall.
func NewGeminiEmbedder(ctx context.Context, apiKey, modelName string, dimension int) (Embedder, error) {
	if apiKey == "" {
		return nil, errors.New("embedding: GEMINI_API_KEY is required (no offline fallback configured)")
	}
	if dimension <= 0 || dimension%8 != 0 {
		return nil, fmt.Errorf("embedding: dimension %d must be a positive multiple of 8 (loom SIMD constraint)", dimension)
	}
	client, err := genai.NewClient(ctx, &genai.ClientConfig{
		APIKey:  apiKey,
		Backend: genai.BackendGeminiAPI,
	})
	if err != nil {
		return nil, fmt.Errorf("embedding: client init: %w", err)
	}
	return &geminiEmbedder{
		client:    client,
		modelName: modelName,
		dimension: dimension,
	}, nil
}

func (e *geminiEmbedder) Dimension() int { return e.dimension }

func (e *geminiEmbedder) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	contents := make([]*genai.Content, 0, len(texts))
	for _, t := range texts {
		contents = append(contents, genai.NewContentFromText(t, genai.RoleUser))
	}
	return e.embed(ctx, contents, taskTypeRetrievalDocument)
}

func (e *geminiEmbedder) EmbedQuery(ctx context.Context, text string) ([]float32, error) {
	vecs, err := e.embed(ctx, []*genai.Content{genai.NewContentFromText(text, genai.RoleUser)}, taskTypeRetrievalQuery)
	if err != nil {
		return nil, err
	}
	if len(vecs) == 0 {
		return nil, errors.New("embedding: empty response from provider")
	}
	return vecs[0], nil
}

func (e *geminiEmbedder) embed(ctx context.Context, contents []*genai.Content, taskType string) ([][]float32, error) {
	dim := int32(e.dimension)
	resp, err := e.client.Models.EmbedContent(ctx, e.modelName, contents, &genai.EmbedContentConfig{
		TaskType:             taskType,
		OutputDimensionality: &dim,
	})
	if err != nil {
		return nil, fmt.Errorf("embedding: EmbedContent: %w", err)
	}
	if len(resp.Embeddings) != len(contents) {
		return nil, fmt.Errorf("embedding: expected %d vectors, got %d", len(contents), len(resp.Embeddings))
	}

	out := make([][]float32, len(resp.Embeddings))
	for i, emb := range resp.Embeddings {
		if emb == nil || len(emb.Values) != e.dimension {
			got := 0
			if emb != nil {
				got = len(emb.Values)
			}
			return nil, fmt.Errorf("embedding: vector %d has dimension %d, expected %d", i, got, e.dimension)
		}
		out[i] = emb.Values
	}
	return out, nil
}
