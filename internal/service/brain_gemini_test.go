package service

import (
	"testing"

	"google.golang.org/genai"
)

// TestToGeminiSchema guards the JSON-Schema -> genai.Schema conversion that the
// MCP tool definitions rely on. A regression here (e.g. leaving Type unset)
// produces an opaque Gemini 400 at inference time.
func TestToGeminiSchema(t *testing.T) {
	raw := map[string]interface{}{
		"type": "object",
		"properties": map[string]interface{}{
			"service_name": map[string]string{"type": "string"},
			"action":       map[string]string{"type": "string"},
		},
		"required": []string{"service_name", "action"},
	}

	schema, err := toGeminiSchema(raw)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if schema.Type != genai.TypeObject {
		t.Errorf("root type = %q, want %q", schema.Type, genai.TypeObject)
	}
	if len(schema.Properties) != 2 {
		t.Fatalf("got %d properties, want 2", len(schema.Properties))
	}
	if got := schema.Properties["service_name"].Type; got != genai.TypeString {
		t.Errorf("service_name type = %q, want %q", got, genai.TypeString)
	}
	if len(schema.Required) != 2 {
		t.Errorf("got %d required, want 2", len(schema.Required))
	}
}

// A parameter-less tool must not yield an OBJECT schema with empty properties,
// which Gemini rejects; the caller omits Parameters in that case.
func TestToGeminiSchemaEmptyObject(t *testing.T) {
	raw := map[string]interface{}{"type": "object", "properties": map[string]interface{}{}}

	schema, err := toGeminiSchema(raw)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(schema.Properties) != 0 {
		t.Errorf("expected no properties, got %d", len(schema.Properties))
	}
}

func TestMapJSONType(t *testing.T) {
	cases := map[string]genai.Type{
		"string":  genai.TypeString,
		"number":  genai.TypeNumber,
		"integer": genai.TypeInteger,
		"boolean": genai.TypeBoolean,
		"array":   genai.TypeArray,
		"object":  genai.TypeObject,
		"weird":   genai.TypeUnspecified,
	}
	for in, want := range cases {
		if got := mapJSONType(in); got != want {
			t.Errorf("mapJSONType(%q) = %q, want %q", in, got, want)
		}
	}
}
