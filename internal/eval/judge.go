package eval

import "context"

// Verdict is a single LLM-as-judge score in [0,1] with the model's justification. Keeping the
// reasoning lets a human audit why a score was assigned instead of trusting an opaque number.
type Verdict struct {
	Score     float64 `json:"score"`
	Reasoning string  `json:"reasoning"`
}

// Judge grades a generated answer. Both metrics are reference-free (they need no gold answer),
// mirroring the RAGAS framework:
//
//   - Faithfulness: of the claims the answer makes, what fraction is supported by the retrieved
//     context? Low faithfulness == hallucination.
//   - Answer Relevance: does the answer actually address the question, or does it dodge / pad?
//
// The interface exists so the runner can be unit-tested with a deterministic stub judge instead
// of a live model.
type Judge interface {
	Faithfulness(ctx context.Context, question, context, answer string) (Verdict, error)
	AnswerRelevance(ctx context.Context, question, answer string) (Verdict, error)
}
