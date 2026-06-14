// Command eval runs the RAG evaluation harness against the loom-backed knowledge base.
//
//	go run ./cmd/eval                         # full eval (retrieval + LLM-judged generation)
//	go run ./cmd/eval -retrieval-only         # deterministic retrieval metrics only (cheap)
//	go run ./cmd/eval -dataset path/to.json   # custom golden dataset
//	go run ./cmd/eval -store data/knowledge.json   # eval an existing KB instead of a fresh seed
//
// By default it builds a fresh, default-seeded knowledge base in a temp directory so scores are
// reproducible against the built-in runbooks the bundled dataset targets.
package main

import (
	"context"
	"flag"
	"log"
	"os"
	"path/filepath"
	"strings"

	"omniagent-core/internal/eval"
	"omniagent-core/internal/service"
)

func main() {
	datasetPath := flag.String("dataset", "eval/dataset.json", "path to the golden dataset JSON")
	storePath := flag.String("store", "", "existing knowledge store to evaluate (default: fresh seeded temp store)")
	retrievalOnly := flag.Bool("retrieval-only", false, "skip the LLM-judged generation metrics")
	flag.Parse()

	ctx := context.Background()

	apiKey := os.Getenv("GEMINI_API_KEY")
	if apiKey == "" {
		log.Fatal("GEMINI_API_KEY is required (embeddings, and the LLM judge unless -retrieval-only).")
	}
	modelName := envOr("GEMINI_MODEL_NAME", "gemini-2.5-flash")
	embeddingModel := envOr("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
	const embeddingDimension = 768

	dataset, err := eval.LoadDataset(*datasetPath)
	if err != nil {
		log.Fatalf("load dataset: %v", err)
	}

	embedder, err := service.NewGeminiEmbedder(ctx, apiKey, embeddingModel, embeddingDimension)
	if err != nil {
		log.Fatalf("embedder init: %v", err)
	}

	// Use a fresh, default-seeded store unless the caller points at an existing one.
	path := *storePath
	if path == "" {
		dir, err := os.MkdirTemp("", "rag-eval-*")
		if err != nil {
			log.Fatalf("temp store: %v", err)
		}
		defer os.RemoveAll(dir)
		path = filepath.Join(dir, "knowledge.json")
	}

	ragService, err := service.NewRAGService(ctx, embedder, path)
	if err != nil {
		log.Fatalf("rag init: %v", err)
	}
	defer ragService.Close()

	runner := &eval.Runner{Retriever: ragService}

	if !*retrievalOnly {
		brain, err := service.NewGeminiBrain(ctx, apiKey, modelName)
		if err != nil {
			log.Fatalf("brain init: %v", err)
		}
		judge, err := eval.NewGeminiJudge(ctx, apiKey, modelName)
		if err != nil {
			log.Fatalf("judge init: %v", err)
		}
		runner.Answerer = &brainAnswerer{brain: brain}
		runner.Judge = judge
	}

	report, err := runner.Run(ctx, dataset)
	if err != nil {
		log.Fatalf("eval run: %v", err)
	}
	report.WriteText(os.Stdout)
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

// brainAnswerer adapts service.AgentBrain into an eval.Answerer: it grounds the model on the
// retrieved passages and asks for an answer with no tools, isolating answer quality from the
// agent's tool-using behaviour.
type brainAnswerer struct {
	brain service.AgentBrain
}

func (b *brainAnswerer) Answer(ctx context.Context, question string, passages []string) (string, error) {
	var sb strings.Builder
	sb.WriteString("Answer the user's question using ONLY the context below. Be concise. ")
	sb.WriteString("If the context does not contain the answer, say you don't know.\n\nContext:\n")
	for _, p := range passages {
		sb.WriteString("- ")
		sb.WriteString(p)
		sb.WriteString("\n")
	}
	b.brain.SetSystemInstruction(sb.String())

	decision, err := b.brain.Predict(ctx, []service.UnifiedMessage{
		{Role: service.RoleUser, Content: question},
	}, nil)
	if err != nil {
		return "", err
	}
	return decision.Content, nil
}
