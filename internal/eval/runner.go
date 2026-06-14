package eval

import (
	"context"
	"strings"

	"omniagent-core/internal/model"
)

// knowledgeNotFound is the sentinel error string RAGService.Search returns when nothing clears the
// relevance threshold. The runner treats it as a (correct, for negative cases) abstention rather
// than a transport failure. Matched by string to keep this package decoupled from internal/service.
const knowledgeNotFound = "knowledge_not_found"

// Retriever is the retrieval surface under test. internal/service.RAGService satisfies it.
type Retriever interface {
	Search(ctx context.Context, question string) ([]model.DocumentChunk, error)
}

// Answerer generates a grounded answer from a question and the retrieved context passages. It is
// optional; supply one (together with a Judge) to enable generation-quality scoring.
type Answerer interface {
	Answer(ctx context.Context, question string, context []string) (string, error)
}

// CaseResult is the full evaluation outcome for one case.
type CaseResult struct {
	Case      EvalCase          `json:"case"`
	Retrieved []string          `json:"retrieved"`           // retrieved source names, rank order
	Scores    []float64         `json:"scores,omitempty"`    // cosine similarity aligned with Retrieved
	Abstained bool              `json:"abstained"`           // Search surfaced nothing above threshold
	Retrieval *RetrievalMetrics `json:"retrieval,omitempty"` // nil for negative cases
	// Negative-case outcome: did the system correctly abstain?
	CorrectAbstention *bool `json:"correct_abstention,omitempty"`

	Answer       string   `json:"answer,omitempty"`
	Faithfulness *Verdict `json:"faithfulness,omitempty"`
	Relevance    *Verdict `json:"relevance,omitempty"`

	// Err records a non-fatal per-case failure (e.g. embedding error); the run continues.
	Err string `json:"error,omitempty"`
}

// Report is the aggregate result of a run.
type Report struct {
	Results []CaseResult `json:"results"`

	// Retrieval aggregates over POSITIVE cases.
	PositiveCases int     `json:"positive_cases"`
	MeanHitRate   float64 `json:"mean_hit_rate"`
	MeanMRR       float64 `json:"mean_mrr"`
	MeanPrecision float64 `json:"mean_precision"`
	MeanRecall    float64 `json:"mean_context_recall"`

	// Negative-case aggregate: share of negatives the system correctly abstained on.
	NegativeCases      int     `json:"negative_cases"`
	AbstentionAccuracy float64 `json:"abstention_accuracy"`

	// Generation aggregates over scored cases (only populated when a judge ran).
	GenerationEvaluated bool    `json:"generation_evaluated"`
	ScoredAnswers       int     `json:"scored_answers"`
	MeanFaithfulness    float64 `json:"mean_faithfulness"`
	MeanRelevance       float64 `json:"mean_relevance"`
}

// Runner executes a dataset against a Retriever and, optionally, an Answerer+Judge.
type Runner struct {
	Retriever Retriever
	Answerer  Answerer // optional; generation eval runs only when both this and Judge are set
	Judge     Judge    // optional
}

// generationEnabled reports whether the runner will score generated answers.
func (r *Runner) generationEnabled() bool { return r.Answerer != nil && r.Judge != nil }

// Run evaluates every case in the dataset and returns the aggregated report. Per-case errors are
// recorded on the result and do not abort the run; a cancelled context does.
func (r *Runner) Run(ctx context.Context, ds *Dataset) (*Report, error) {
	report := &Report{Results: make([]CaseResult, 0, len(ds.Cases)), GenerationEvaluated: r.generationEnabled()}

	for _, c := range ds.Cases {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		report.Results = append(report.Results, r.runCase(ctx, c))
	}

	r.aggregate(report)
	return report, nil
}

func (r *Runner) runCase(ctx context.Context, c EvalCase) CaseResult {
	res := CaseResult{Case: c}

	chunks, err := r.Retriever.Search(ctx, c.Question)
	if err != nil {
		if strings.Contains(err.Error(), knowledgeNotFound) {
			res.Abstained = true
		} else {
			res.Err = err.Error()
			return res
		}
	}

	res.Retrieved = make([]string, 0, len(chunks))
	res.Scores = make([]float64, 0, len(chunks))
	for _, ch := range chunks {
		res.Retrieved = append(res.Retrieved, ch.Source)
		res.Scores = append(res.Scores, ch.Score)
	}

	if c.IsNegative() {
		correct := res.Abstained || len(chunks) == 0
		res.CorrectAbstention = &correct
		return res // nothing to ground a generation on
	}

	m := computeRetrieval(c.RelevantSources, res.Retrieved)
	res.Retrieval = &m

	// Generation eval: only meaningful when we retrieved context to ground the answer on.
	if r.generationEnabled() && len(chunks) > 0 {
		passages := make([]string, 0, len(chunks))
		for _, ch := range chunks {
			passages = append(passages, ch.Content)
		}
		answer, err := r.Answerer.Answer(ctx, c.Question, passages)
		if err != nil {
			res.Err = "answer generation: " + err.Error()
			return res
		}
		res.Answer = answer

		joinedContext := strings.Join(passages, "\n")
		if v, err := r.Judge.Faithfulness(ctx, c.Question, joinedContext, answer); err != nil {
			res.Err = "faithfulness: " + err.Error()
		} else {
			res.Faithfulness = &v
		}
		if v, err := r.Judge.AnswerRelevance(ctx, c.Question, answer); err != nil {
			res.Err = "relevance: " + err.Error()
		} else {
			res.Relevance = &v
		}
	}

	return res
}

func (r *Runner) aggregate(rep *Report) {
	var hitSum, mrrSum, precSum, recallSum float64
	var correctAbstentions int
	var faithSum, relSum float64
	var faithN, relN int

	for _, res := range rep.Results {
		switch {
		case res.Case.IsNegative():
			rep.NegativeCases++
			if res.CorrectAbstention != nil && *res.CorrectAbstention {
				correctAbstentions++
			}
		case res.Retrieval != nil:
			rep.PositiveCases++
			if res.Retrieval.Hit {
				hitSum++
			}
			mrrSum += res.Retrieval.MRR
			precSum += res.Retrieval.Precision
			recallSum += res.Retrieval.ContextRecall
		}

		if res.Faithfulness != nil {
			faithSum += res.Faithfulness.Score
			faithN++
		}
		if res.Relevance != nil {
			relSum += res.Relevance.Score
			relN++
		}
	}

	if rep.PositiveCases > 0 {
		n := float64(rep.PositiveCases)
		rep.MeanHitRate = hitSum / n
		rep.MeanMRR = mrrSum / n
		rep.MeanPrecision = precSum / n
		rep.MeanRecall = recallSum / n
	}
	if rep.NegativeCases > 0 {
		rep.AbstentionAccuracy = float64(correctAbstentions) / float64(rep.NegativeCases)
	}
	rep.ScoredAnswers = faithN
	if faithN > 0 {
		rep.MeanFaithfulness = faithSum / float64(faithN)
	}
	if relN > 0 {
		rep.MeanRelevance = relSum / float64(relN)
	}
}
