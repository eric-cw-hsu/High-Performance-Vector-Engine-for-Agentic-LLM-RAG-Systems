package service

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"omniagent-core/internal/mcp"

	"google.golang.org/genai"
)

type geminiAdapter struct {
	client            *genai.Client
	modelName         string
	systemInstruction string
}

func NewGeminiBrain(ctx context.Context, apiKey, modelName string) (AgentBrain, error) {
	client, err := genai.NewClient(ctx, &genai.ClientConfig{
		APIKey:  apiKey,
		Backend: genai.BackendGeminiAPI,
	})
	if err != nil {
		return nil, err
	}
	return &geminiAdapter{
		client:    client,
		modelName: modelName,
	}, nil
}

func (g *geminiAdapter) SetSystemInstruction(instruction string) {
	g.systemInstruction = instruction
}

func (g *geminiAdapter) Predict(ctx context.Context, history []UnifiedMessage, tools []mcp.ToolDefinition) (*BrainDecision, error) {
	config, err := g.buildConfig(tools)
	if err != nil {
		return nil, err
	}
	contents := buildContents(history)

	resp, err := g.client.Models.GenerateContent(ctx, g.modelName, contents, config)
	if err != nil {
		return nil, fmt.Errorf("gemini inference error: %w", err)
	}

	decision := &BrainDecision{}
	if len(resp.Candidates) == 0 || resp.Candidates[0].Content == nil {
		return decision, nil
	}
	accumulateParts(decision, resp.Candidates[0].Content.Parts, nil)
	return decision, nil
}

// PredictStream streams the model turn, forwarding text deltas to onToken as they arrive while
// accumulating the same BrainDecision that Predict would return. Tool calls and thought
// signatures are gathered across chunks, so the returned decision drives the agent loop exactly
// like the non-streaming path.
func (g *geminiAdapter) PredictStream(ctx context.Context, history []UnifiedMessage, tools []mcp.ToolDefinition, onToken TokenHandler) (*BrainDecision, error) {
	config, err := g.buildConfig(tools)
	if err != nil {
		return nil, err
	}
	contents := buildContents(history)

	decision := &BrainDecision{}
	for resp, err := range g.client.Models.GenerateContentStream(ctx, g.modelName, contents, config) {
		if err != nil {
			return nil, fmt.Errorf("gemini stream error: %w", err)
		}
		if len(resp.Candidates) == 0 || resp.Candidates[0].Content == nil {
			continue
		}
		accumulateParts(decision, resp.Candidates[0].Content.Parts, onToken)
	}
	return decision, nil
}

// buildConfig maps MCP tools to Gemini native function declarations and attaches the system
// instruction. MCP advertises JSON-Schema with string type names, so they are converted into the
// SDK's enum-typed *genai.Schema.
func (g *geminiAdapter) buildConfig(tools []mcp.ToolDefinition) (*genai.GenerateContentConfig, error) {
	var funcDeclarations []*genai.FunctionDeclaration
	for _, t := range tools {
		schema, err := toGeminiSchema(t.InputSchema)
		if err != nil {
			return nil, fmt.Errorf("gemini schema conversion error for tool %q: %w", t.Name, err)
		}

		decl := &genai.FunctionDeclaration{
			Name:        t.Name,
			Description: t.Description,
		}
		// Gemini rejects an OBJECT parameter schema with no properties; omit Parameters
		// entirely for parameter-less tools.
		if schema != nil && len(schema.Properties) > 0 {
			decl.Parameters = schema
		}
		funcDeclarations = append(funcDeclarations, decl)
	}

	config := &genai.GenerateContentConfig{}
	if len(funcDeclarations) > 0 {
		config.Tools = []*genai.Tool{{FunctionDeclarations: funcDeclarations}}
	}
	if g.systemInstruction != "" {
		config.SystemInstruction = genai.NewContentFromText(g.systemInstruction, genai.RoleUser)
	}
	return config, nil
}

// buildContents translates the full unified history into Gemini contents. GenerateContent is
// stateless, so the entire conversation is passed every turn — no chat-session juggling.
func buildContents(history []UnifiedMessage) []*genai.Content {
	contents := make([]*genai.Content, 0, len(history))
	for _, msg := range history {
		content := &genai.Content{}

		// Gemini only accepts the roles "user" and "model"; tool/function responses are
		// delivered inside a "user" turn.
		if msg.Role == RoleAssistant {
			content.Role = genai.RoleModel
		} else {
			content.Role = genai.RoleUser
		}

		if msg.Role == RoleTool {
			for _, tc := range msg.ToolCalls {
				var resMap map[string]any
				_ = json.Unmarshal(tc.Arguments, &resMap)
				content.Parts = append(content.Parts, &genai.Part{
					FunctionResponse: &genai.FunctionResponse{
						Name:     tc.Name,
						Response: resMap,
					},
				})
			}
		} else {
			if msg.Content != "" {
				content.Parts = append(content.Parts, genai.NewPartFromText(msg.Content))
			}
			for _, tc := range msg.ToolCalls {
				var argsMap map[string]any
				_ = json.Unmarshal(tc.Arguments, &argsMap)
				content.Parts = append(content.Parts, &genai.Part{
					FunctionCall: &genai.FunctionCall{
						Name: tc.Name,
						Args: argsMap,
					},
					// Replay the thought signature emitted with this call so Gemini 2.5
					// thinking models accept the multi-turn tool history.
					ThoughtSignature: tc.ThoughtSignature,
				})
			}
		}

		if len(content.Parts) > 0 {
			contents = append(contents, content)
		}
	}
	return contents
}

// accumulateParts folds a set of response parts into the decision, optionally forwarding each
// user-visible text delta to onToken. Shared by Predict (single response) and PredictStream
// (many chunks), so streamed and non-streamed turns normalize identically.
func accumulateParts(decision *BrainDecision, parts []*genai.Part, onToken TokenHandler) {
	for _, part := range parts {
		if part == nil {
			continue
		}
		// Skip internal "thought" summary parts; they are not user-facing content.
		if part.Text != "" && !part.Thought {
			decision.Content += part.Text
			if onToken != nil {
				onToken(part.Text)
			}
		}
		if part.FunctionCall != nil {
			argsBytes, _ := json.Marshal(part.FunctionCall.Args)
			decision.ToolCalls = append(decision.ToolCalls, UnifiedToolCall{
				Name:             part.FunctionCall.Name,
				Arguments:        argsBytes,
				ThoughtSignature: part.ThoughtSignature,
			})
		}
	}
}

// jsonSchema mirrors the subset of JSON-Schema that MCP tools advertise, using
// string type names so it can be unmarshaled from a tool's InputSchema, then
// translated into genai.Schema (whose Type field is an enum-style string).
type jsonSchema struct {
	Type        string                 `json:"type"`
	Description string                 `json:"description"`
	Properties  map[string]*jsonSchema `json:"properties"`
	Items       *jsonSchema            `json:"items"`
	Required    []string               `json:"required"`
	Enum        []string               `json:"enum"`
}

// toGeminiSchema converts an arbitrary MCP InputSchema into a *genai.Schema,
// recursively mapping string type names to genai.Type values.
func toGeminiSchema(raw interface{}) (*genai.Schema, error) {
	if raw == nil {
		return nil, nil
	}
	b, err := json.Marshal(raw)
	if err != nil {
		return nil, err
	}
	var js jsonSchema
	if err := json.Unmarshal(b, &js); err != nil {
		return nil, err
	}
	return js.toGenai(), nil
}

func (j *jsonSchema) toGenai() *genai.Schema {
	if j == nil {
		return nil
	}
	s := &genai.Schema{
		Type:        mapJSONType(j.Type),
		Description: j.Description,
		Required:    j.Required,
		Enum:        j.Enum,
		Items:       j.Items.toGenai(),
	}
	if len(j.Properties) > 0 {
		s.Properties = make(map[string]*genai.Schema, len(j.Properties))
		for name, prop := range j.Properties {
			s.Properties[name] = prop.toGenai()
		}
	}
	return s
}

func mapJSONType(t string) genai.Type {
	switch strings.ToLower(t) {
	case "string":
		return genai.TypeString
	case "number":
		return genai.TypeNumber
	case "integer":
		return genai.TypeInteger
	case "boolean":
		return genai.TypeBoolean
	case "array":
		return genai.TypeArray
	case "object":
		return genai.TypeObject
	default:
		return genai.TypeUnspecified
	}
}
