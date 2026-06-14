package eval

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadDatasetValidation(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}

	if _, err := LoadDataset(write("empty.json", `{"cases":[]}`)); err == nil {
		t.Error("expected error for empty dataset")
	}
	if _, err := LoadDataset(write("dup.json", `{"cases":[{"id":"a","question":"q"},{"id":"a","question":"q2"}]}`)); err == nil {
		t.Error("expected error for duplicate ids")
	}
	if _, err := LoadDataset(write("noq.json", `{"cases":[{"id":"a","question":""}]}`)); err == nil {
		t.Error("expected error for empty question")
	}
	if _, err := LoadDataset(write("bad.json", `not json`)); err == nil {
		t.Error("expected error for malformed json")
	}
}

// TestShippedDatasetIsValid guards the dataset bundled with the repo so a malformed edit fails CI.
func TestShippedDatasetIsValid(t *testing.T) {
	path := filepath.Join("..", "..", "eval", "dataset.json")
	ds, err := LoadDataset(path)
	if err != nil {
		t.Fatalf("shipped dataset %s is invalid: %v", path, err)
	}
	var negatives int
	for _, c := range ds.Cases {
		if c.IsNegative() {
			negatives++
		}
	}
	// A credible RAG eval set exercises abstention, not just happy-path retrieval.
	if negatives == 0 {
		t.Error("shipped dataset has no negative (abstention) cases")
	}
}
