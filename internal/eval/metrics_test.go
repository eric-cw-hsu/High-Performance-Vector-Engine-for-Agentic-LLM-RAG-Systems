package eval

import (
	"math"
	"testing"
)

func TestComputeRetrieval(t *testing.T) {
	tests := []struct {
		name      string
		relevant  []string
		retrieved []string
		wantHit   bool
		wantMRR   float64
		wantPrec  float64
		wantRecal float64
	}{
		{"relevant first", []string{"A"}, []string{"A", "B"}, true, 1.0, 0.5, 1.0},
		{"relevant second", []string{"A"}, []string{"B", "A"}, true, 0.5, 0.5, 1.0},
		{"miss", []string{"A"}, []string{"B", "C"}, false, 0.0, 0.0, 0.0},
		{"partial recall", []string{"A", "B"}, []string{"A"}, true, 1.0, 1.0, 0.5},
		{"empty retrieval", []string{"A"}, nil, false, 0.0, 0.0, 0.0},
		{"perfect", []string{"A", "B"}, []string{"A", "B"}, true, 1.0, 1.0, 1.0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			m := computeRetrieval(tc.relevant, tc.retrieved)
			if m.Hit != tc.wantHit {
				t.Errorf("Hit = %v, want %v", m.Hit, tc.wantHit)
			}
			if !approx(m.MRR, tc.wantMRR) {
				t.Errorf("MRR = %v, want %v", m.MRR, tc.wantMRR)
			}
			if !approx(m.Precision, tc.wantPrec) {
				t.Errorf("Precision = %v, want %v", m.Precision, tc.wantPrec)
			}
			if !approx(m.ContextRecall, tc.wantRecal) {
				t.Errorf("ContextRecall = %v, want %v", m.ContextRecall, tc.wantRecal)
			}
		})
	}
}

func TestComputeRetrievalIgnoresDuplicateRelevantSource(t *testing.T) {
	// Two retrieved chunks from the same relevant source: recall is still 1/1, precision 2/2.
	m := computeRetrieval([]string{"A"}, []string{"A", "A"})
	if !approx(m.ContextRecall, 1.0) {
		t.Errorf("ContextRecall = %v, want 1.0 (distinct sources, not chunks)", m.ContextRecall)
	}
	if !approx(m.Precision, 1.0) {
		t.Errorf("Precision = %v, want 1.0", m.Precision)
	}
}

func TestParseJudgeJSON(t *testing.T) {
	t.Run("bare", func(t *testing.T) {
		r, err := parseJudgeJSON(`{"score":0.75,"reasoning":"ok","supported_claims":3,"total_claims":4}`)
		if err != nil {
			t.Fatal(err)
		}
		if !approx(r.Score, 0.75) || r.TotalClaims != 4 {
			t.Fatalf("got %+v", r)
		}
	})
	t.Run("fenced", func(t *testing.T) {
		r, err := parseJudgeJSON("```json\n{\"score\":1,\"reasoning\":\"x\"}\n```")
		if err != nil {
			t.Fatal(err)
		}
		if !approx(r.Score, 1.0) {
			t.Fatalf("got %+v", r)
		}
	})
	t.Run("empty", func(t *testing.T) {
		if _, err := parseJudgeJSON("   "); err == nil {
			t.Fatal("expected error on empty input")
		}
	})
}

func approx(a, b float64) bool { return math.Abs(a-b) < 1e-9 }
