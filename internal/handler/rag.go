package handler

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"omniagent-core/internal/model"
	"omniagent-core/internal/service"
	"time"

	"github.com/gin-gonic/gin"
)

type RAGHandler struct {
	ragService service.RAGService
	mcpClient  service.MCPClientService
	brain      service.AgentBrain
}

func NewRAGHandler(ragService service.RAGService, mcpClient service.MCPClientService, brain service.AgentBrain) *RAGHandler {
	return &RAGHandler{
		ragService: ragService,
		mcpClient:  mcpClient,
		brain:      brain,
	}
}

// AddDocument ingests a new document into the vector knowledge base. The text is embedded and
// inserted into the loom HNSW index so it becomes immediately retrievable by subsequent queries.
func (h *RAGHandler) AddDocument(c *gin.Context) {
	var req model.AddDocumentRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "Invalid request payload: 'content' is required"})
		return
	}

	// Embedding is a network round-trip; bound it so a slow provider can't hang the request.
	ctx, cancel := context.WithTimeout(c.Request.Context(), 30*time.Second)
	defer cancel()

	chunk, count, err := h.ragService.AddDocument(ctx, req.Content, req.Source)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": fmt.Sprintf("Failed to ingest document: %v", err)})
		return
	}

	c.JSON(http.StatusCreated, model.AddDocumentResponse{
		ID:     chunk.ID,
		Source: chunk.Source,
		Count:  count,
	})
}

func (h *RAGHandler) Query(c *gin.Context) {
	var req model.QueryRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "Invalid request payload"})
		return
	}

	ctx, cancel := context.WithTimeout(c.Request.Context(), 30*time.Second)
	defer cancel()

	// 1. Retrieve authoritative internal knowledge first (classic RAG) and assemble the grounded
	// system instruction. Retrieval misses are non-fatal — the agent proceeds without context.
	systemInstruction, totalCitations := h.ground(ctx, req.Question)

	// 2. Establish System Guidance (base persona + any retrieved knowledge) over the
	// decoupled interface.
	h.brain.SetSystemInstruction(systemInstruction)

	// 3. Initialize our proprietary Unified conversational history thread
	history := []service.UnifiedMessage{
		{
			Role:    service.RoleUser,
			Content: req.Question,
		},
	}

	mcpTools := h.mcpClient.GetCachedTools()
	const maxIterations = 3

	for i := 0; i < maxIterations; i++ {
		// 3. Predict next move via decoupled interface contract
		decision, err := h.brain.Predict(ctx, history, mcpTools)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": fmt.Sprintf("Brain failure: %v", err)})
			return
		}

		// Log the brain's action into our clean history track
		var historyToolCalls []service.UnifiedToolCall
		for _, tc := range decision.ToolCalls {
			historyToolCalls = append(historyToolCalls, service.UnifiedToolCall{
				Name:      tc.Name,
				Arguments: tc.Arguments,
				// Preserve the thought signature so it can be replayed on the next turn.
				ThoughtSignature: tc.ThoughtSignature,
			})
		}

		history = append(history, service.UnifiedMessage{
			Role:      service.RoleAssistant,
			Content:   decision.Content,
			ToolCalls: historyToolCalls,
		})

		// Scenario A: LLM decided to speak directly to user, loop ends gracefully
		if len(decision.ToolCalls) == 0 {
			c.JSON(http.StatusOK, model.QueryResponse{
				Answer:    decision.Content,
				Citations: totalCitations,
			})
			return
		}

		// Scenario B: LLM triggered tools. Execute and loop back.
		var executedToolResponses []service.UnifiedToolCall
		for _, tc := range decision.ToolCalls {
			totalCitations = append(totalCitations, "MCP-Subprocess: "+tc.Name)

			var toolResultMsg string
			rawResponse, err := h.mcpClient.CallTool(tc.Name, tc.Arguments)
			if err != nil {
				toolResultMsg = fmt.Sprintf(`{"error": "Execution failure: %v"}`, err)
			} else {
				toolResultMsg = string(rawResponse)
			}

			executedToolResponses = append(executedToolResponses, service.UnifiedToolCall{
				Name:      tc.Name,
				Arguments: json.RawMessage(toolResultMsg),
			})
		}

		// Feed the tool outcomes back as historical metadata for the next thinking epoch
		history = append(history, service.UnifiedMessage{
			Role:      service.RoleTool,
			ToolCalls: executedToolResponses,
		})
	}

	c.JSON(http.StatusLoopDetected, gin.H{"error": "Agent depth saturation reached safely."})
}
