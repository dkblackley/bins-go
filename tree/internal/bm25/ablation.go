package bm25

// Helpers for the tree ablation (pir_app -t tree -treeVariant ..., tree_ablation_grid.sh):
//   - CentroidIndex: the "centroid" variant. No Round 1 / 2: the client keeps one centroid per run of G consecutive
//     docs (in the index's doc order, i.e. the tree's leaf blocks when G = B), picks the c nearest to the query and
//     fetches their docs' embeddings through the Stage 3 PIR, then re-ranks them by cosine as the tree does.
//   - QTermBM25: the "bm25final" variant. Exact BM25 of a candidate doc for the full query, from the postings of every
//     query term and the docs' lengths (tree/build_bm25_qterms.py writes them).

import (
	"container/heap"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"sync"
	"unsafe"
)

// InternalToExternal is the external doc ID Stage 3 uses for an internal (index-order) doc ID: the docmap's entry,
// or the internal ID itself when there is no docmap or the ID is past its end.
// (Until 2026-12-01 an entry of 0 also fell back to the internal ID. Doc "0" sat at internal ID 0 in every layout
// that ran, so nothing changes for them, but in a reordered index (tree ablation) it picked the wrong embedding.)
func InternalToExternal(luceneIdx *LuceneIndex, internalID int) string {
	if luceneIdx != nil {
		if extID, err := luceneIdx.ConvertInternalToExternalID(internalID); err == nil {
			return strconv.Itoa(extID)
		}
	}
	return strconv.Itoa(internalID)
}

// ------------------------------------------------------------------------------------------------ centroids

// CentroidIndex holds one unit-length centroid per group of G consecutive internal doc IDs.
type CentroidIndex struct {
	G, Dim, N int       // group size, embedding dim, docs
	Groups    int       // ceil(N / G)
	C         []float32 // Groups x Dim, each row unit length (all zero if no doc of the group has an embedding)
	Missing   int       // docs without an embedding (left out of their centroid)
}

// StorageMB is what the client stores: the centroids as float32.
func (ci *CentroidIndex) StorageMB() float64 {
	return float64(ci.Groups) * float64(ci.Dim) * 4 / 1024 / 1024
}

// BuildCentroids averages the unit-length Stage 3 embeddings of every group of G consecutive internal doc IDs
// [g*G, (g+1)*G) of the n docs, then normalises the mean (spherical k-means style, as the re-rank is cosine).
// Embeddings are read directly (not through the PIR): the centroids are public, built once by the server.
func BuildCentroids(sr *Stage3Reranker, luceneIdx *LuceneIndex, n, G, threads int) (*CentroidIndex, error) {
	if G < 1 || n < 1 {
		return nil, fmt.Errorf("centroids need G >= 1 and docs >= 1, got G=%d n=%d", G, n)
	}
	if threads < 1 {
		threads = 1
	}
	ci := &CentroidIndex{G: G, Dim: sr.EmbedDim, N: n, Groups: (n + G - 1) / G}
	ci.C = make([]float32, ci.Groups*ci.Dim)
	var missing int64
	var mu sync.Mutex
	var wg sync.WaitGroup
	per := (ci.Groups + threads - 1) / threads
	for t := 0; t < threads; t++ {
		lo, hi := t*per, min((t+1)*per, ci.Groups)
		if lo >= hi {
			break
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			miss := 0
			for g := lo; g < hi; g++ {
				row := ci.C[g*ci.Dim : (g+1)*ci.Dim]
				for doc := g * G; doc < min((g+1)*G, n); doc++ {
					embIdx, ok := sr.DocIDReverseMap[InternalToExternal(luceneIdx, doc)]
					if !ok {
						miss++
						continue
					}
					emb := sr.getDocEmbeddingDirect(embIdx)
					if nrm := norm(emb); nrm > 0 {
						for j, v := range emb {
							row[j] += v / nrm
						}
					}
				}
				if nrm := norm(row); nrm > 0 {
					for j := range row {
						row[j] /= nrm
					}
				}
			}
			mu.Lock()
			missing += int64(miss)
			mu.Unlock()
		}(lo, hi)
	}
	wg.Wait()
	ci.Missing = int(missing)
	return ci, nil
}

func norm(v []float32) float32 {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	return float32(math.Sqrt(s))
}

type scoredGroup struct {
	g     int
	score float32
}

// minHeap of scoredGroup by score (lowest on top), ties: the higher group ID is "lower" so ranks stay deterministic.
type groupHeap []scoredGroup

func (h groupHeap) Len() int { return len(h) }
func (h groupHeap) Less(i, j int) bool {
	if h[i].score == h[j].score {
		return h[i].g > h[j].g
	}
	return h[i].score < h[j].score
}
func (h groupHeap) Swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *groupHeap) Push(x interface{}) { *h = append(*h, x.(scoredGroup)) }
func (h *groupHeap) Pop() interface{} {
	old := *h
	x := old[len(old)-1]
	*h = old[:len(old)-1]
	return x
}

// TopGroups returns the c groups whose centroids are closest (cosine) to the query, best first, as the doc ranges
// Stage 3 fetches (ScoreUB = the centroid's cosine).
func (ci *CentroidIndex) TopGroups(query []float32, c, threads int) []HitSubBlock {
	if c < 1 || len(query) != ci.Dim {
		return nil
	}
	c = min(c, ci.Groups)
	if threads < 1 {
		threads = 1
	}
	q := make([]float32, len(query))
	if nrm := norm(query); nrm > 0 {
		for j, v := range query {
			q[j] = v / nrm
		}
	}
	per := (ci.Groups + threads - 1) / threads
	parts := make([]groupHeap, threads)
	var wg sync.WaitGroup
	for t := 0; t < threads; t++ {
		lo, hi := t*per, min((t+1)*per, ci.Groups)
		if lo >= hi {
			break
		}
		wg.Add(1)
		go func(t, lo, hi int) {
			defer wg.Done()
			h := make(groupHeap, 0, c+1)
			for g := lo; g < hi; g++ {
				row := ci.C[g*ci.Dim : (g+1)*ci.Dim]
				var dot float32
				for j, v := range q {
					dot += v * row[j]
				}
				sg := scoredGroup{g, dot}
				if len(h) < c {
					heap.Push(&h, sg)
				} else if dot > h[0].score || (dot == h[0].score && g < h[0].g) {
					h[0] = sg
					heap.Fix(&h, 0)
				}
			}
			parts[t] = h
		}(t, lo, hi)
	}
	wg.Wait()
	var all []scoredGroup
	for _, h := range parts {
		all = append(all, h...)
	}
	sort.Slice(all, func(i, j int) bool {
		if all[i].score == all[j].score {
			return all[i].g < all[j].g
		}
		return all[i].score > all[j].score
	})
	if len(all) > c {
		all = all[:c]
	}
	hits := make([]HitSubBlock, len(all))
	for i, sg := range all {
		hits[i] = HitSubBlock{Start: sg.g * ci.G, End: min((sg.g+1)*ci.G, ci.N), ScoreUB: float64(sg.score)}
	}
	return hits
}

// ------------------------------------------------------------------------------------------------ BM25

// QTermBM25 scores docs by BM25 for terms whose postings tree/build_bm25_qterms.py wrote to dir:
//
//	meta.json   {"N": docs, "avgdl": mean doc length, "terms": {term: [offset, df]}, ...}
//	doclen.u32  N little-endian uint32: each doc's length as Lucene's BM25 sees it (its norm, decoded)
//	docs.i32    every listed term's postings, concatenated: internal doc IDs, ascending within a term
//	tfs.u16     the matching term frequencies (capped at 65535)
//
// Doc IDs are internal IDs of the doc order the files were built for (the tree run's index).
type QTermBM25 struct {
	N      int
	AvgDL  float64
	K1, B  float64
	terms  map[string][2]int // term -> offset, df
	docLen []uint32
	docs   []int32
	tfs    []uint16
	maps   [][]byte
}

type qtermMeta struct {
	N     int               `json:"N"`
	AvgDL float64           `json:"avgdl"`
	Terms map[string][2]int `json:"terms"`
}

// LoadQTermBM25 mmaps the files in dir (k1 / b are the run's -k1 / -b).
func LoadQTermBM25(dir string, k1, b float64) (*QTermBM25, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "meta.json"))
	if err != nil {
		return nil, err
	}
	var m qtermMeta
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("%s/meta.json: %v", dir, err)
	}
	if m.N < 1 || m.AvgDL <= 0 {
		return nil, fmt.Errorf("%s/meta.json: N=%d avgdl=%g", dir, m.N, m.AvgDL)
	}
	q := &QTermBM25{N: m.N, AvgDL: m.AvgDL, K1: k1, B: b, terms: m.Terms}
	load := func(name string, elem int) ([]byte, int, error) {
		f, err := os.Open(filepath.Join(dir, name))
		if err != nil {
			return nil, 0, err
		}
		defer f.Close()
		st, err := f.Stat()
		if err != nil {
			return nil, 0, err
		}
		if st.Size() == 0 {
			return nil, 0, nil
		}
		if st.Size()%int64(elem) != 0 {
			return nil, 0, fmt.Errorf("%s/%s: %d bytes is not a multiple of %d", dir, name, st.Size(), elem)
		}
		b, err := mmap(f, st.Size())
		if err != nil {
			return nil, 0, err
		}
		q.maps = append(q.maps, b)
		return b, int(st.Size()) / elem, nil
	}
	bl, nl, err := load("doclen.u32", 4)
	if err != nil {
		return nil, err
	}
	if nl != m.N {
		return nil, fmt.Errorf("%s: doclen.u32 has %d docs, meta.json says %d", dir, nl, m.N)
	}
	bd, nd, err := load("docs.i32", 4)
	if err != nil {
		return nil, err
	}
	bt, nt, err := load("tfs.u16", 2)
	if err != nil {
		return nil, err
	}
	if nd != nt {
		return nil, fmt.Errorf("%s: %d postings in docs.i32, %d in tfs.u16", dir, nd, nt)
	}
	// mmap'd regions are page aligned, so these views are aligned
	q.docLen = unsafe.Slice((*uint32)(unsafe.Pointer(&bl[0])), nl)
	if nd > 0 {
		q.docs = unsafe.Slice((*int32)(unsafe.Pointer(&bd[0])), nd)
		q.tfs = unsafe.Slice((*uint16)(unsafe.Pointer(&bt[0])), nt)
	}
	for t, ofs := range q.terms {
		if ofs[0] < 0 || ofs[1] < 0 || ofs[0]+ofs[1] > nd {
			return nil, fmt.Errorf("%s: postings of %q (offset %d, df %d) run past the %d postings", dir, t, ofs[0], ofs[1], nd)
		}
	}
	return q, nil
}

// Terms is how many terms have postings.
func (q *QTermBM25) Terms() int { return len(q.terms) }

// Has reports whether the term has postings in the files (a query term missing from them is not in the index).
func (q *QTermBM25) Has(term string) bool { _, ok := q.terms[term]; return ok }

// Score is the BM25 of doc for terms (each occurrence counts, like Anserini's bag-of-words query):
// sum of idf * tf (k1 + 1) / (tf + k1 (1 - b + b dl / avgdl)), idf = ln(1 + (N - df + 0.5) / (df + 0.5)).
func (q *QTermBM25) Score(doc int, terms []string) float64 {
	if doc < 0 || doc >= q.N {
		return 0
	}
	dl := float64(q.docLen[doc])
	norm := q.K1 * (1 - q.B + q.B*dl/q.AvgDL)
	var s float64
	for _, t := range terms {
		ofs, ok := q.terms[t]
		if !ok || ofs[1] == 0 {
			continue
		}
		docs := q.docs[ofs[0] : ofs[0]+ofs[1]]
		i := sort.Search(len(docs), func(i int) bool { return int(docs[i]) >= doc })
		if i == len(docs) || int(docs[i]) != doc {
			continue
		}
		tf := float64(q.tfs[ofs[0]+i])
		df := float64(ofs[1])
		idf := math.Log(1 + (float64(q.N)-df+0.5)/(df+0.5))
		s += idf * tf * (q.K1 + 1) / (tf + norm)
	}
	return s
}

// Close unmaps the files.
func (q *QTermBM25) Close() {
	for _, b := range q.maps {
		_ = unmmap(b)
	}
	q.maps = nil
}
