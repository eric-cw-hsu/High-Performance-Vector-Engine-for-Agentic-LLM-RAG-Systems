package handler

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"omniagent-core/internal/model"
	"omniagent-core/internal/service"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
)

// baseSystemInstruction is the agent's persona, shared by the blocking and streaming endpoints.
const baseSystemInstruction = "You are an automated operations supervisor. You have access to real-time server infrastructure through tools. Use them to diagnose and act. Be concise."

// ground retrieves authoritative knowledge-base context for the question and assembles the system
// instruction (base persona + any retrieved grounding) together with the citation list. A
// retrieval miss (knowledge_not_found) is non-fatal: the agent proceeds without grounding.
func (h *RAGHandler) ground(ctx context.Context, question string) (string, []string) {
	systemInstruction := baseSystemInstruction
	var citations []string
	if chunks, err := h.ragService.Search(ctx, question); err == nil && len(chunks) > 0 {
		var kb strings.Builder
		kb.WriteString("\n\nAuthoritative internal knowledge base — prefer this over general knowledge and cite the source:\n")
		for _, chunk := range chunks {
			kb.WriteString(fmt.Sprintf("- (%s) %s\n", chunk.Source, chunk.Content))
			citations = append(citations, chunk.Source)
		}
		systemInstruction += kb.String()
	}
	return systemInstruction, citations
}

// QueryStream is the streaming counterpart of Query. It runs the same ReAct-style agent loop but
// emits Server-Sent Events as work happens instead of returning one JSON blob at the end:
//
//	event: retrieval    data: {"citations": [...]}              // grounding sources (once)
//	event: token        data: {"delta": "..."}                  // incremental answer text
//	event: tool_call    data: {"name": ..., "arguments": ...}   // a tool is being invoked
//	event: tool_result  data: {"name": ..., "result": ...}      // its raw output
//	event: done         data: {"answer": ..., "citations": ...} // final answer
//	event: error        data: {"error": "..."}                  // terminal failure
//
// Once the SSE stream has started, every outcome (including errors) is delivered as an event —
// the HTTP status is already committed, so we never switch back to c.JSON.
func (h *RAGHandler) QueryStream(c *gin.Context) {
	var req model.QueryRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "Invalid request payload"})
		return
	}

	// SSE transport headers. X-Accel-Buffering disables proxy (nginx) buffering so tokens are not
	// held back; SSEvent itself sets the text/event-stream content type.
	c.Header("Cache-Control", "no-cache")
	c.Header("Connection", "keep-alive")
	c.Header("X-Accel-Buffering", "no")

	// Streaming a multi-step agent run can outlast a single LLM call, so allow more headroom than
	// the blocking endpoint's 30s.
	ctx, cancel := context.WithTimeout(c.Request.Context(), 60*time.Second)
	defer cancel()

	emit := func(event string, payload any) {
		c.SSEvent(event, payload)
		c.Writer.Flush()
	}

	systemInstruction, citations := h.ground(ctx, req.Question)
	emit("retrieval", gin.H{"citations": citations})

	h.brain.SetSystemInstruction(systemInstruction)
	history := []service.UnifiedMessage{{Role: service.RoleUser, Content: req.Question}}
	mcpTools := h.mcpClient.GetCachedTools()
	const maxIterations = 3

	for i := 0; i < maxIterations; i++ {
		// Stream this turn's text deltas straight to the client as they arrive.
		decision, err := h.brain.PredictStream(ctx, history, mcpTools, func(delta string) {
			emit("token", gin.H{"delta": delta})
		})
		if err != nil {
			emit("error", gin.H{"error": fmt.Sprintf("Brain failure: %v", err)})
			return
		}

		// Record the assistant turn, preserving thought signatures for replay on the next turn.
		var historyToolCalls []service.UnifiedToolCall
		for _, tc := range decision.ToolCalls {
			historyToolCalls = append(historyToolCalls, service.UnifiedToolCall{
				Name:             tc.Name,
				Arguments:        tc.Arguments,
				ThoughtSignature: tc.ThoughtSignature,
			})
		}
		history = append(history, service.UnifiedMessage{
			Role:      service.RoleAssistant,
			Content:   decision.Content,
			ToolCalls: historyToolCalls,
		})

		// Scenario A: plain-text answer — the run is complete.
		if len(decision.ToolCalls) == 0 {
			emit("done", gin.H{"answer": decision.Content, "citations": citations})
			return
		}

		// Scenario B: tool calls — execute each, surface them, then loop back for the next turn.
		var executedToolResponses []service.UnifiedToolCall
		for _, tc := range decision.ToolCalls {
			citations = append(citations, "MCP-Subprocess: "+tc.Name)
			emit("tool_call", gin.H{"name": tc.Name, "arguments": json.RawMessage(tc.Arguments)})

			var toolResultMsg string
			rawResponse, err := h.mcpClient.CallTool(tc.Name, tc.Arguments)
			if err != nil {
				// Tool errors are fed back to the model (not surfaced as a terminal error) so it
				// can self-correct on the next turn.
				toolResultMsg = fmt.Sprintf(`{"error": "Execution failure: %v"}`, err)
			} else {
				toolResultMsg = string(rawResponse)
			}
			emit("tool_result", gin.H{"name": tc.Name, "result": json.RawMessage(toolResultMsg)})

			executedToolResponses = append(executedToolResponses, service.UnifiedToolCall{
				Name:      tc.Name,
				Arguments: json.RawMessage(toolResultMsg),
			})
		}

		history = append(history, service.UnifiedMessage{
			Role:      service.RoleTool,
			ToolCalls: executedToolResponses,
		})
	}

	emit("error", gin.H{"error": "Agent depth saturation reached safely."})
}
