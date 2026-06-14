package model

// QueryRequest represents the incoming HTTP POST payload from the user.
type QueryRequest struct {
	// binding:"required" triggers Gin's structural validation.
	Question string `json:"question" binding:"required"`
}

// QueryResponse represents the structured answer returned to the client.
type QueryResponse struct {
	Answer    string   `json:"answer"`
	Citations []string `json:"citations"` // Used for source auditability to mitigate hallucination.
}

// DocumentChunk represents a text segment stored within our vector engine.
type DocumentChunk struct {
	ID      string `json:"id"`
	Content string `json:"content"` // The raw text chunk (e.g., 500 words)
	Source  string `json:"source"`  // Source document name or metadata
	// Embedding is no longer carried in the chunk — the vector lives inside the loom HNSW index.
	// Retained (omitempty) for backward compatibility with any persisted payloads.
	Embedding []float32 `json:"embedding,omitempty"`
	// Score is the cosine similarity (1 - distance) of this chunk against the query that retrieved
	// it. Populated by Search; zero on chunks that did not come from a search (e.g. AddDocument).
	Score float64 `json:"score,omitempty"`
}

// AddDocumentRequest is the payload for ingesting a new document into the knowledge base.
type AddDocumentRequest struct {
	Content string `json:"content" binding:"required"`
	Source  string `json:"source"`
}

// AddDocumentResponse confirms a successful ingestion.
type AddDocumentResponse struct {
	ID     string `json:"id"`
	Source string `json:"source"`
	// Count is the total number of documents in the knowledge base after this insert.
	Count int `json:"count"`
}
