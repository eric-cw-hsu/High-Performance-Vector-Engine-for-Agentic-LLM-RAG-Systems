package main

import (
	"context"
	"fmt"
	"log"
	"omniagent-core/internal/handler"
	"omniagent-core/internal/service"
	"os"

	"github.com/gin-gonic/gin"
)

func main() {
	gin.SetMode(gin.DebugMode)

	ctx := context.Background()

	apiKey := os.Getenv("GEMINI_API_KEY")
	modelName := os.Getenv("GEMINI_MODEL_NAME")
	if modelName == "" {
		modelName = "gemini-2.5-flash"
	}
	embeddingModel := os.Getenv("GEMINI_EMBEDDING_MODEL")
	if embeddingModel == "" {
		embeddingModel = "gemini-embedding-001"
	}

	if apiKey == "" {
		log.Fatal("Critical: GEMINI_API_KEY is unset. It is required for embeddings and inference.")
	}
	fmt.Printf("Inference model: %s | Embedding model: %s\n", modelName, embeddingModel)

	// loom requires the embedding dimension to be a multiple of 8 (SIMD lane width).
	const embeddingDimension = 768

	storePath := os.Getenv("RAG_STORE_PATH")
	if storePath == "" {
		storePath = "data/knowledge.json"
	}

	// 1. Initialize MCP Client Service (Spawns the child subprocess via OS Pipe)
	mcpClient, err := service.NewMCPClientService("./mcp_server_bin")
	if err != nil {
		log.Fatalf("Critical Failure: Unable to bind or spawn MCP Server process: %v", err)
	}
	defer mcpClient.Close()

	// 2. Initialize Core LLM Service Brain
	// 2. Inject Gemini Brain via our abstracted Adapter contract
	brainEngine, err := service.NewGeminiBrain(ctx, apiKey, modelName)
	if err != nil {
		log.Fatalf("Critical Brain Initialization failure: %v", err)
	}

	// 3. Initialize the embedding provider (required — no offline fallback).
	embedder, err := service.NewGeminiEmbedder(ctx, apiKey, embeddingModel, embeddingDimension)
	if err != nil {
		log.Fatalf("Critical Embedder initialization failure: %v", err)
	}

	// 4. Initialize the loom-backed RAG knowledge base (seeds default runbooks on startup).
	ragService, err := service.NewRAGService(ctx, embedder, storePath)
	if err != nil {
		log.Fatalf("Critical RAG initialization failure: %v", err)
	}
	defer ragService.Close()

	// 5. Inject all components into the integrated handler controller
	ragHandler := handler.NewRAGHandler(ragService, mcpClient, brainEngine)

	router := gin.Default()
	v1 := router.Group("/api/v1")
	{
		v1.POST("/rag/query", ragHandler.Query)
		v1.POST("/rag/query/stream", ragHandler.QueryStream)
		v1.POST("/rag/documents", ragHandler.AddDocument)
	}

	log.Printf("🚀 OmniAgent-Core Live with Real LLM Engine [%s] on port :8080...", modelName)
	if err := router.Run(":8080"); err != nil {
		log.Fatalf("Critical system failure: %v", err)
	}
}
