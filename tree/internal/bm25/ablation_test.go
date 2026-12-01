package bm25

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func writeLE(t *testing.T, path string, v interface{}) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := binary.Write(f, binary.LittleEndian, v); err != nil {
		t.Fatal(err)
	}
}

func TestQTermBM25Score(t *testing.T) {
	dir := t.TempDir()
	// 4 docs; "a" in docs 0 (tf 2) and 3 (tf 1); "b" in doc 3 (tf 5)
	meta := map[string]interface{}{"N": 4, "avgdl": 10.0, "terms": map[string][2]int{"a": {0, 2}, "b": {2, 1}}}
	raw, _ := json.Marshal(meta)
	if err := os.WriteFile(filepath.Join(dir, "meta.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	writeLE(t, filepath.Join(dir, "doclen.u32"), []uint32{10, 20, 5, 15})
	writeLE(t, filepath.Join(dir, "docs.i32"), []int32{0, 3, 3})
	writeLE(t, filepath.Join(dir, "tfs.u16"), []uint16{2, 1, 5})
	q, err := LoadQTermBM25(dir, 0.9, 0.4)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()
	bm := func(tf, df, dl float64) float64 {
		idf := math.Log(1 + (4-df+0.5)/(df+0.5))
		return idf * tf * 1.9 / (tf + 0.9*(1-0.4+0.4*dl/10))
	}
	cases := []struct {
		doc   int
		terms []string
		want  float64
	}{
		{0, []string{"a"}, bm(2, 2, 10)},
		{3, []string{"a", "b"}, bm(1, 2, 15) + bm(5, 1, 15)},
		{3, []string{"b", "b"}, 2 * bm(5, 1, 15)}, // each occurrence counts
		{1, []string{"a", "b", "zzz"}, 0},
		{2, nil, 0},
	}
	for _, c := range cases {
		if got := q.Score(c.doc, c.terms); math.Abs(got-c.want) > 1e-12 {
			t.Errorf("Score(%d, %v) = %g, want %g", c.doc, c.terms, got, c.want)
		}
	}
}

func TestCentroidTopGroups(t *testing.T) {
	// 3 groups of 2 docs (last group 1 doc), dim 2
	ci := &CentroidIndex{G: 2, Dim: 2, N: 5, Groups: 3, C: []float32{1, 0, 0, 1, 0.6, 0.8}}
	for _, threads := range []int{1, 2, 4} {
		hits := ci.TopGroups([]float32{0, 2}, 2, threads)
		if len(hits) != 2 || hits[0].Start != 2 || hits[0].End != 4 || hits[1].Start != 4 || hits[1].End != 5 {
			t.Fatalf("threads=%d: TopGroups = %+v, want groups 1 then 2", threads, hits)
		}
	}
	if hits := ci.TopGroups([]float32{1, 0}, 10, 2); len(hits) != 3 || hits[0].Start != 0 {
		t.Fatalf("c above the group count: %+v", hits)
	}
}
