package service

import (
	"context"
	"encoding/json"
	"omniagent-core/internal/mcp"
)

// MessageRole defines standardized roles across different LLM vendors.
type MessageRole string

const (
	RoleSystem    MessageRole = "system"
	RoleUser      MessageRole = "user"
	RoleAssistant MessageRole = "assistant"
	RoleTool      MessageRole = "tool"
)

// UnifiedMessage bridges OpenAI messages and Gemini Content arrays.
type UnifiedMessage struct {
	Role    MessageRole
	Content string
	// ToolCalls holds tool execution intents emitted by the brain.
	ToolCalls []UnifiedToolCall
}

type UnifiedToolCall struct {
	ID        string
	Name      string
	Arguments json.RawMessage
	// ThoughtSignature carries the opaque signature Gemini 2.5 thinking models attach
	// to a function-call part. It must be replayed verbatim on the next turn or the
	// API rejects the tool history with a 400.
	ThoughtSignature []byte
}

// BrainDecision represents the normalized output from any LLM engine.
type BrainDecision struct {
	Content   string
	ToolCalls []UnifiedToolCall
}

// TokenHandler receives incremental text deltas during a streaming prediction. It is called
// synchronously, in order, from the goroutine driving the stream.
type TokenHandler func(delta string)

// AgentBrain is the golden interface allowing painless swap between OpenAI, Gemini, or Loom.
type AgentBrain interface {
	SetSystemInstruction(instruction string)
	Predict(ctx context.Context, history []UnifiedMessage, tools []mcp.ToolDefinition) (*BrainDecision, error)
	// PredictStream behaves like Predict but invokes onToken for each text delta as it arrives,
	// while still returning the fully accumulated decision (content + tool calls) once the turn
	// completes. This lets a caller stream the user-visible answer yet keep driving the same
	// tool-calling loop on the returned decision.
	PredictStream(ctx context.Context, history []UnifiedMessage, tools []mcp.ToolDefinition, onToken TokenHandler) (*BrainDecision, error)
}
