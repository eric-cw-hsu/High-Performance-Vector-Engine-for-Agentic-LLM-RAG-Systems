package eval

import (
	"context"
	"errors"
	"testing"

	"omniagent-core/internal/model"
)

// stubRetriever returns canned chunks per question; a nil entry means "knowledge_not_found".
type stubRetriever struct{ byQuestion map[string][]model.DocumentChunk }

func (s *stubRetriever) Search(_ context.Context, q string) ([]model.DocumentChunk, error) {
	chunks, ok := s.byQuestion[q]
	if !ok || len(chunks) == 0 {
		return nil, errors.New(knowledgeNotFound)
	}
	return chunks, nil
}

type stubAnswerer struct{}

func (stubAnswerer) Answer(_ context.Context, _ string, _ []string) (string, error) {
	return "a grounded answer", nil
}

// stubJudge returns fixed scores so aggregation is deterministic.
type stubJudge struct{ faith, relev float64 }

func (j stubJudge) Faithfulness(_ context.Context, _, _, _ string) (Verdict, error) {
	return Verdict{Score: j.faith, Reasoning: "stub"}, nil
}
func (j stubJudge) AnswerRelevance(_ context.Context, _, _ string) (Verdict, error) {
	return Verdict{Score: j.relev, Reasoning: "stub"}, nil
}

func chunk(source string) model.DocumentChunk {
	return model.DocumentChunk{ID: source, Content: "content of " + source, Source: source}
}

func TestRunnerRetrievalOnly(t *testing.T) {
	ds := &Dataset{Cases: []EvalCase{
		{ID: "hit", Question: "q-hit", RelevantSources: []string{"A"}},
		{ID: "miss", Question: "q-miss", RelevantSources: []string{"Z"}},
		{ID: "neg-ok", Question: "q-neg-ok", RelevantSources: nil},
		{ID: "neg-leak", Question: "q-neg-leak", RelevantSources: nil},
	}}
	ret := &stubRetriever{byQuestion: map[string][]model.DocumentChunk{
		"q-hit":      {chunk("A"), chunk("B")},
		"q-miss":     {chunk("B")},
		"q-neg-ok":   nil, // abstains
		"q-neg-leak": {chunk("B")},
	}}

	rep, err := (&Runner{Retriever: ret}).Run(context.Background(), ds)
	if err != nil {
		t.Fatal(err)
	}

	if rep.GenerationEvaluated {
		t.Error("generation should be disabled without an answerer/judge")
	}
	if rep.PositiveCases != 2 || rep.NegativeCases != 2 {
		t.Fatalf("case split: positive=%d negative=%d", rep.PositiveCases, rep.NegativeCases)
	}
	// One of two positives hit → hit rate 0.5.
	if !approx(rep.MeanHitRate, 0.5) {
		t.Errorf("MeanHitRate = %v, want 0.5", rep.MeanHitRate)
	}
	// Negatives: one abstains correctly, one leaks → accuracy 0.5.
	if !approx(rep.AbstentionAccuracy, 0.5) {
		t.Errorf("AbstentionAccuracy = %v, want 0.5", rep.AbstentionAccuracy)
	}
}

func TestRunnerWithGeneration(t *testing.T) {
	ds := &Dataset{Cases: []EvalCase{
		{ID: "hit", Question: "q-hit", RelevantSources: []string{"A"}},
		{ID: "neg", Question: "q-neg", RelevantSources: nil},
	}}
	ret := &stubRetriever{byQuestion: map[string][]model.DocumentChunk{
		"q-hit": {chunk("A")},
		"q-neg": nil,
	}}

	runner := &Runner{Retriever: ret, Answerer: stubAnswerer{}, Judge: stubJudge{faith: 0.8, relev: 0.6}}
	rep, err := runner.Run(context.Background(), ds)
	if err != nil {
		t.Fatal(err)
	}

	if !rep.GenerationEvaluated {
		t.Fatal("expected generation to be evaluated")
	}
	// Only the positive case (with retrieved context) is scored; the negative is not.
	if rep.ScoredAnswers != 1 {
		t.Fatalf("ScoredAnswers = %d, want 1", rep.ScoredAnswers)
	}
	if !approx(rep.MeanFaithfulness, 0.8) || !approx(rep.MeanRelevance, 0.6) {
		t.Errorf("generation means: faith=%v relev=%v", rep.MeanFaithfulness, rep.MeanRelevance)
	}

	// The positive case result should carry both verdicts and a generated answer.
	var hit CaseResult
	for _, r := range rep.Results {
		if r.Case.ID == "hit" {
			hit = r
		}
	}
	if hit.Answer == "" || hit.Faithfulness == nil || hit.Relevance == nil {
		t.Errorf("positive case missing generation data: %+v", hit)
	}
}

func TestRunnerContextCancelled(t *testing.T) {
	ds := &Dataset{Cases: []EvalCase{{ID: "x", Question: "q", RelevantSources: []string{"A"}}}}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := (&Runner{Retriever: &stubRetriever{}}).Run(ctx, ds); err == nil {
		t.Fatal("expected cancellation error")
	}
}
