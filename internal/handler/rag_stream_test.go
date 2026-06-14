package handler

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"omniagent-core/internal/mcp"
	"omniagent-core/internal/model"
	"omniagent-core/internal/service"

	"github.com/gin-gonic/gin"
)

// --- stubs (network-free) -------------------------------------------------

type stubRAG struct{ chunks []model.DocumentChunk }

func (s *stubRAG) Search(context.Context, string) ([]model.DocumentChunk, error) {
	if len(s.chunks) == 0 {
		return nil, errors.New("knowledge_not_found")
	}
	return s.chunks, nil
}
func (s *stubRAG) AddDocument(context.Context, string, string) (model.DocumentChunk, int, error) {
	return model.DocumentChunk{}, 0, nil
}
func (s *stubRAG) Close() {}

type stubMCP struct{}

func (stubMCP) GetCachedTools() []mcp.ToolDefinition { return nil }
func (stubMCP) CallTool(string, json.RawMessage) (json.RawMessage, error) {
	return json.RawMessage(`{"status":"ok"}`), nil
}
func (stubMCP) Close() {}

type scriptedTurn struct {
	tokens   []string
	decision *service.BrainDecision
}

// stubBrain replays scripted turns; each PredictStream call advances to the next turn.
type stubBrain struct {
	turns []scriptedTurn
	call  int
}

func (b *stubBrain) SetSystemInstruction(string) {}
func (b *stubBrain) Predict(context.Context, []service.UnifiedMessage, []mcp.ToolDefinition) (*service.BrainDecision, error) {
	return b.next(nil)
}
func (b *stubBrain) PredictStream(_ context.Context, _ []service.UnifiedMessage, _ []mcp.ToolDefinition, onToken service.TokenHandler) (*service.BrainDecision, error) {
	return b.next(onToken)
}
func (b *stubBrain) next(onToken service.TokenHandler) (*service.BrainDecision, error) {
	t := b.turns[b.call]
	b.call++
	for _, tok := range t.tokens {
		if onToken != nil {
			onToken(tok)
		}
	}
	return t.decision, nil
}

// --- helpers --------------------------------------------------------------

func doStream(t *testing.T, h *RAGHandler) string {
	t.Helper()
	gin.SetMode(gin.TestMode)
	r := gin.New()
	r.POST("/stream", h.QueryStream)

	req := httptest.NewRequest(http.MethodPost, "/stream", strings.NewReader(`{"question":"hi"}`))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	r.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", w.Code, w.Body.String())
	}
	return w.Body.String()
}

// assertOrder checks that each marker appears in the body, in the given order.
func assertOrder(t *testing.T, body string, markers ...string) {
	t.Helper()
	prev := -1
	for _, m := range markers {
		idx := strings.Index(body, m)
		if idx < 0 {
			t.Fatalf("missing %q in SSE stream:\n%s", m, body)
		}
		if idx <= prev {
			t.Fatalf("event %q out of order in SSE stream:\n%s", m, body)
		}
		prev = idx
	}
}

// --- tests ----------------------------------------------------------------

func TestQueryStreamPlainAnswer(t *testing.T) {
	h := NewRAGHandler(
		&stubRAG{chunks: []model.DocumentChunk{{ID: "d1", Content: "policy text", Source: "policy.md"}}},
		stubMCP{},
		&stubBrain{turns: []scriptedTurn{
			{tokens: []string{"Hello", " world"}, decision: &service.BrainDecision{Content: "Hello world"}},
		}},
	)

	body := doStream(t, h)
	assertOrder(t, body, "event:retrieval", "event:token", "event:done")
	if !strings.Contains(body, "policy.md") {
		t.Errorf("expected citation policy.md in stream:\n%s", body)
	}
	if !strings.Contains(body, "Hello") || !strings.Contains(body, "world") {
		t.Errorf("expected streamed tokens in stream:\n%s", body)
	}
}

func TestQueryStreamToolCallFlow(t *testing.T) {
	h := NewRAGHandler(
		&stubRAG{}, // no chunks → abstains, retrieval event still emitted with empty citations
		stubMCP{},
		&stubBrain{turns: []scriptedTurn{
			// Turn 1: the model calls a tool (no user-visible text).
			{decision: &service.BrainDecision{ToolCalls: []service.UnifiedToolCall{
				{Name: "fetch_system_status", Arguments: json.RawMessage(`{}`)},
			}}},
			// Turn 2: the model answers using the tool result.
			{tokens: []string{"All healthy."}, decision: &service.BrainDecision{Content: "All healthy."}},
		}},
	)

	body := doStream(t, h)
	assertOrder(t, body, "event:retrieval", "event:tool_call", "event:tool_result", "event:token", "event:done")
	if !strings.Contains(body, "fetch_system_status") {
		t.Errorf("expected tool name in stream:\n%s", body)
	}
}
