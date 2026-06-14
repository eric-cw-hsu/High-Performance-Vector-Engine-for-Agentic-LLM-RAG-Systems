package eval

import (
	"fmt"
	"io"
	"text/tabwriter"
)

// WriteText renders a human-readable report: a per-case table followed by aggregate scores.
func (rep *Report) WriteText(w io.Writer) {
	fmt.Fprintln(w, "RAG EVALUATION REPORT")
	fmt.Fprintln(w, "=====================")
	fmt.Fprintln(w)

	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "CASE\tTYPE\tHIT\tMRR\tPREC\tRECALL\tFAITH\tRELEV\tNOTE")
	for _, res := range rep.Results {
		typ := "positive"
		hit, mrr, prec, recall := "-", "-", "-", "-"
		note := ""

		switch {
		case res.Err != "":
			note = "ERROR: " + res.Err
		case res.Case.IsNegative():
			typ = "negative"
			if res.CorrectAbstention != nil && *res.CorrectAbstention {
				note = "abstained ✓"
			} else {
				note = fmt.Sprintf("leaked %d chunk(s) ✗", len(res.Retrieved))
			}
		case res.Retrieval != nil:
			hit = boolMark(res.Retrieval.Hit)
			mrr = fmt.Sprintf("%.2f", res.Retrieval.MRR)
			prec = fmt.Sprintf("%.2f", res.Retrieval.Precision)
			recall = fmt.Sprintf("%.2f", res.Retrieval.ContextRecall)
		}

		faith, relev := "-", "-"
		if res.Faithfulness != nil {
			faith = fmt.Sprintf("%.2f", res.Faithfulness.Score)
		}
		if res.Relevance != nil {
			relev = fmt.Sprintf("%.2f", res.Relevance.Score)
		}

		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
			res.Case.ID, typ, hit, mrr, prec, recall, faith, relev, note)
	}
	tw.Flush()

	fmt.Fprintln(w)
	fmt.Fprintln(w, "AGGREGATE")
	fmt.Fprintln(w, "---------")
	fmt.Fprintf(w, "Retrieval (%d positive cases):\n", rep.PositiveCases)
	fmt.Fprintf(w, "  Hit Rate@k      : %.3f\n", rep.MeanHitRate)
	fmt.Fprintf(w, "  Mean MRR        : %.3f\n", rep.MeanMRR)
	fmt.Fprintf(w, "  Mean Precision  : %.3f\n", rep.MeanPrecision)
	fmt.Fprintf(w, "  Mean Recall     : %.3f\n", rep.MeanRecall)
	if rep.NegativeCases > 0 {
		fmt.Fprintf(w, "Abstention (%d negative cases):\n", rep.NegativeCases)
		fmt.Fprintf(w, "  Accuracy        : %.3f\n", rep.AbstentionAccuracy)
	}
	if rep.GenerationEvaluated {
		fmt.Fprintf(w, "Generation (%d scored answers):\n", rep.ScoredAnswers)
		fmt.Fprintf(w, "  Mean Faithfulness : %.3f\n", rep.MeanFaithfulness)
		fmt.Fprintf(w, "  Mean Relevance    : %.3f\n", rep.MeanRelevance)
	}

	rep.writeRetrievalDetail(w)
}

// writeRetrievalDetail prints the cosine similarity of every retrieved chunk per case. This is the
// calibration view: comparing the scores of relevant hits against the noise pulled in by negative
// cases tells you where to set RAG_MIN_SIMILARITY (between the noise floor and the signal).
func (rep *Report) writeRetrievalDetail(w io.Writer) {
	hasScores := false
	for _, res := range rep.Results {
		if len(res.Scores) > 0 {
			hasScores = true
			break
		}
	}
	if !hasScores {
		return
	}

	fmt.Fprintln(w)
	fmt.Fprintln(w, "RETRIEVAL DETAIL (cosine similarity per retrieved chunk)")
	fmt.Fprintln(w, "-------------------------------------------------------")
	fmt.Fprintln(w, "  * marks a chunk whose source is in the case's relevant set (signal vs noise).")
	for _, res := range rep.Results {
		relevant := make(map[string]bool, len(res.Case.RelevantSources))
		for _, s := range res.Case.RelevantSources {
			relevant[s] = true
		}
		typ := "positive"
		if res.Case.IsNegative() {
			typ = "negative"
		}
		fmt.Fprintf(w, "%-22s (%s)\n", res.Case.ID, typ)
		if len(res.Retrieved) == 0 {
			fmt.Fprintln(w, "    (abstained — nothing above threshold)")
			continue
		}
		for i, src := range res.Retrieved {
			mark := " "
			if relevant[src] {
				mark = "*"
			}
			fmt.Fprintf(w, "    %s %.4f  %s\n", mark, res.Scores[i], src)
		}
	}
}

func boolMark(b bool) string {
	if b {
		return "✓"
	}
	return "✗"
}
