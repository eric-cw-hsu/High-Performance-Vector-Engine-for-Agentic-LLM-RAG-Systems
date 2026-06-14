package eval

// RetrievalMetrics holds the ranking-quality scores for a single positive case (one whose
// corpus genuinely contains relevant documents). All values are computed against the ordered
// list of retrieved source names; relevance is judged at source granularity (a retrieved chunk
// counts as relevant iff its Source is in the case's RelevantSources set).
type RetrievalMetrics struct {
	// Hit is true if at least one relevant document appears anywhere in the retrieved list
	// (a.k.a. binary recall / hit rate@k).
	Hit bool `json:"hit"`
	// MRR is the reciprocal of the 1-indexed rank of the first relevant document, or 0 if none
	// were retrieved. Rewards ranking relevant context higher.
	MRR float64 `json:"mrr"`
	// Precision is the fraction of retrieved documents that are relevant — measures how much
	// noise was pulled into the context window.
	Precision float64 `json:"precision"`
	// ContextRecall is the fraction of the case's expected relevant sources that were retrieved.
	ContextRecall float64 `json:"context_recall"`
}

// computeRetrieval scores a ranked list of retrieved source names against the expected relevant
// set. retrieved is in rank order (closest first); relevant is the gold set for the case.
func computeRetrieval(relevant, retrieved []string) RetrievalMetrics {
	relevantSet := make(map[string]bool, len(relevant))
	for _, s := range relevant {
		relevantSet[s] = true
	}

	var relevantRetrieved int
	firstRelevantRank := 0 // 1-indexed; 0 means "not found"
	foundSources := make(map[string]bool)
	for i, src := range retrieved {
		if relevantSet[src] {
			relevantRetrieved++
			foundSources[src] = true
			if firstRelevantRank == 0 {
				firstRelevantRank = i + 1
			}
		}
	}

	m := RetrievalMetrics{Hit: relevantRetrieved > 0}
	if firstRelevantRank > 0 {
		m.MRR = 1.0 / float64(firstRelevantRank)
	}
	if len(retrieved) > 0 {
		m.Precision = float64(relevantRetrieved) / float64(len(retrieved))
	}
	if len(relevantSet) > 0 {
		m.ContextRecall = float64(len(foundSources)) / float64(len(relevantSet))
	}
	return m
}
