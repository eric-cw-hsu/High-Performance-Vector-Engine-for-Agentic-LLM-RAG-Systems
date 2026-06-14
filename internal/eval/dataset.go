// Package eval is a RAG evaluation harness. It scores the retrieval layer with deterministic,
// network-free ranking metrics (Hit@k, MRR, Precision@k, Context Recall) and — when an LLM judge
// is supplied — the generation layer with RAGAS-style Faithfulness and Answer Relevance.
//
// The package is intentionally decoupled from internal/service: it depends only on small
// interfaces (Retriever, Answerer, Judge) and internal/model, so the same runner drives both a
// real Gemini-backed pipeline (cmd/eval) and stubbed unit tests.
package eval

import (
	"encoding/json"
	"fmt"
	"os"
)

// EvalCase is one labelled example in a golden dataset.
type EvalCase struct {
	ID       string `json:"id"`
	Question string `json:"question"`
	// RelevantSources are the document Source names that a correct retrieval should surface.
	// An empty list marks a NEGATIVE case: the corpus has no answer, so the system is expected
	// to abstain (retrieve nothing above the relevance threshold).
	RelevantSources []string `json:"relevant_sources"`
	// ReferenceAnswer is an optional gold answer, recorded for human review of the generation
	// step. The LLM judge does not require it (faithfulness/relevance are reference-free).
	ReferenceAnswer string `json:"reference_answer,omitempty"`
}

// IsNegative reports whether the case expects the system to abstain (no grounding in the corpus).
func (c EvalCase) IsNegative() bool { return len(c.RelevantSources) == 0 }

// Dataset is an ordered collection of eval cases.
type Dataset struct {
	Cases []EvalCase `json:"cases"`
}

// LoadDataset reads and validates a golden dataset from a JSON file.
func LoadDataset(path string) (*Dataset, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("eval: reading dataset %q: %w", path, err)
	}
	var ds Dataset
	if err := json.Unmarshal(raw, &ds); err != nil {
		return nil, fmt.Errorf("eval: parsing dataset %q: %w", path, err)
	}
	if len(ds.Cases) == 0 {
		return nil, fmt.Errorf("eval: dataset %q contains no cases", path)
	}
	seen := make(map[string]bool, len(ds.Cases))
	for i, c := range ds.Cases {
		if c.ID == "" {
			return nil, fmt.Errorf("eval: case %d has an empty id", i)
		}
		if seen[c.ID] {
			return nil, fmt.Errorf("eval: duplicate case id %q", c.ID)
		}
		seen[c.ID] = true
		if c.Question == "" {
			return nil, fmt.Errorf("eval: case %q has an empty question", c.ID)
		}
	}
	return &ds, nil
}
