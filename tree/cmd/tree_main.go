package run_tree

// PILLAR-Tree wrapper implementing the PIRImplement interface used by main.go.
// Runs Stage 1/2 physical Cuckoo tables and Stage 3 dense embeddings on pillar/pianopir.

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	"pillar/bins"
	"pillar/globals"
	"pillar/pianopir"
	"pillar/tree/internal/bm25"
)

type PIRTree struct {
	config globals.Args

	stage1DB  *bm25.Stage1PIRDB
	stage2DB  *bm25.Stage2Precomputed
	layout    *bm25.LayoutWithStats
	luceneIdx *bm25.LuceneIndex
	stage3    *bm25.Stage3Reranker

	analyzedQueries []AnalyzedQuery
	queryMap        map[string]AnalyzedQuery
	queryEmbIdx     map[string]int

	enablePIR bool
	batchSize uint64

	queryCount     int
	round1Total    time.Duration
	round2Total    time.Duration
	round3Total    time.Duration
	retrievalTotal time.Duration

	// Tree ablation (-treeVariant)
	variant       string
	mode          string
	centroids     *bm25.CentroidIndex
	qtermBM25     *bm25.QTermBM25
	relevant      map[string]map[string]int
	pools         map[string][]string
	poolDocs      int64
	poolQueries   int
	centroidTotal time.Duration
}

const (
	modeTree      = "tree"
	modeBM25Final = "bm25final"
	modeCentroid  = "centroid"
)

func treeMode(variant string) (string, error) {
	if variant == "" {
		return modeTree, nil
	}
	order, mode := "", modeTree
	parts := strings.Split(variant, "-")
	if len(parts) > 2 {
		return "", fmt.Errorf("-treeVariant %q: want [clustered|random|kmeans][-bm25final|-centroid]", variant)
	}
	for _, p := range parts {
		switch p {
		case "clustered", "random", "kmeans":
			if order != "" || mode != modeTree {
				return "", fmt.Errorf("-treeVariant %q: the order goes first, once", variant)
			}
			order = p
		case modeBM25Final, modeCentroid:
			if mode != modeTree {
				return "", fmt.Errorf("-treeVariant %q: one mode only", variant)
			}
			mode = p
		default:
			return "", fmt.Errorf("-treeVariant %q: unknown part %q (orders clustered|random|kmeans, modes bm25final|centroid)", variant, p)
		}
	}
	return mode, nil
}

type AnalyzedQuery struct {
	ID             string   `json:"id"`
	Text           string   `json:"text"`
	Terms          []string `json:"terms"`
	OriginalLength int
}

// pianopir refreshes itself inside Query() (recorded in MaintainenceTime).
func (P *PIRTree) GetBatchNums() (uint64, uint64, uint64) { return 0, 0, 1 }

func (P *PIRTree) stage3BatchSize() uint64 {
	if P.config.Tree.Stage3BatchSize > 0 {
		return uint64(P.config.Tree.Stage3BatchSize)
	}
	return 32
}

func (P *PIRTree) PIRPreprocess() time.Duration { return 0 }

func (P *PIRTree) Close() {
	if P.stage1DB != nil {
		_ = P.stage1DB.Close()
		P.stage1DB = nil
	}
	if P.stage2DB != nil {
		_ = P.stage2DB.Close()
		P.stage2DB = nil
	}
	if P.stage3 != nil {
		_ = P.stage3.Close()
		P.stage3 = nil
	}
}

func (P *PIRTree) Preprocess() {
	tc := P.config.Tree
	cuckooConfig := bm25.CuckooBuildConfig{
		LoadFactor:    tc.CuckooLoadFactor,
		Hashes:        tc.CuckooHashes,
		KeyBytes:      tc.CuckooKeyBytes,
		ValueBits:     tc.CuckooUBBits,
		MaxKicks:      tc.CuckooMaxKicks,
		BuildAttempts: tc.CuckooBuildAttempts,
		CacheDir:      tc.CuckooCacheDir,
	}

	var err error
	if P.mode != modeCentroid {
		P.stage1DB, err = bm25.NewStage1PIRDBWithCuckoo(tc.Stage1DataBin, tc.Stage1IdmapBin, tc.Vocab, tc.R, P.enablePIR, P.batchSize, cuckooConfig)
		if err != nil {
			logrus.Fatalf("Error loading Stage1 database: %v", err)
		}
		P.stage2DB, err = bm25.NewStage2PrecomputedWithCuckoo(tc.Stage2DataBin, tc.Stage2IdmapBin, tc.Vocab, tc.B, tc.S, tc.Scale, P.enablePIR, P.batchSize, cuckooConfig)
		if err != nil {
			logrus.Fatalf("Error loading Stage2 database: %v", err)
		}
	}

	if tc.DocEmbed != "" && tc.DocIDMap != "" && tc.QueryEmbed != "" {
		sr, err := bm25.NewStage3Reranker(tc.DocEmbed, tc.DocIDMap, tc.QueryEmbed, tc.BlockPerm, int(P.config.Dimensions), P.enablePIR, P.stage3BatchSize())
		if err != nil {
			logrus.Warnf("failed to initialize Stage3 reranker: %v", err)
		} else {
			subDocs := tc.S
			if P.mode == modeCentroid {
				subDocs = tc.B
			}
			maxBlocks := max(tc.KCandidates, 1) * max((subDocs+7)/8, 1)
			if totalBlocks := (len(sr.DocIDMap) + 7) / 8; totalBlocks > 0 && maxBlocks > totalBlocks {
				maxBlocks = totalBlocks
			}
			sr.QueryBlocks = maxBlocks
			P.stage3 = sr
			P.buildQueryEmbIdx()
		}
	} else {
		logrus.Warnf("Stage3 disabled (need doc-embed, doc-id-map and query-embed); returning raw Stage2 sub-blocks")
	}

	if P.mode == modeCentroid {
		if P.stage3 == nil {
			logrus.Fatalf("-treeVariant %s needs Stage 3 (doc-embed, doc-id-map, query-embed)", P.variant)
		}
		n := len(P.stage3.DocIDMap)
		if P.luceneIdx != nil {
			n = P.luceneIdx.GetStats().NumDocs
		}
		start := time.Now()
		P.centroids, err = bm25.BuildCentroids(P.stage3, P.luceneIdx, n, tc.B, bm25.PIRThreads)
		if err != nil {
			logrus.Fatalf("centroids: %v", err)
		}
		logrus.Infof("centroid ablation: %d centroids of %d consecutive docs (%d docs, %d without an embedding), %.1f MB on the client, built in %s",
			P.centroids.Groups, tc.B, n, P.centroids.Missing, P.centroids.StorageMB(), time.Since(start))
	}
}

func (P *PIRTree) buildQueryEmbIdx() {
	P.queryEmbIdx = make(map[string]int)
	if len(P.stage3.QueryEmbeddings) == len(P.analyzedQueries) {
		for i, q := range P.analyzedQueries {
			P.queryEmbIdx[q.ID] = i
		}
		return
	}
	qs, err := bins.LoadQueries(P.config.DatasetMeta.Queries)
	if err != nil {
		logrus.Fatalf("Stage3: %d query embeddings vs %d analyzed queries and could not load %s: %v",
			len(P.stage3.QueryEmbeddings), len(P.analyzedQueries), P.config.DatasetMeta.Queries, err)
	}
	logrus.Infof("Stage3: %d query embeddings != %d analyzed queries, indexing embeddings by %s order",
		len(P.stage3.QueryEmbeddings), len(P.analyzedQueries), P.config.DatasetMeta.Queries)
	for i, q := range qs {
		P.queryEmbIdx[q.ID] = i
	}
}

func (P *PIRTree) FilterQIDs(qids []string) []string {
	want := make(map[string]bool, len(qids))
	for _, q := range qids {
		want[q] = true
	}
	maxQ := P.config.MaxQueries
	out := make([]string, 0)
	for _, q := range P.analyzedQueries {
		if maxQ > 0 && len(out) >= maxQ {
			break
		}
		if want[q.ID] {
			out = append(out, q.ID)
		}
	}
	return out
}

func (P *PIRTree) GetMetaData() map[string]string {
	meta := make(map[string]string)
	if P.stage1DB == nil && P.stage3 == nil {
		return meta
	}

	var stages []struct {
		name    string
		metrics map[string]float64
	}
	var reqLookups, dropLookups uint64
	if P.stage1DB != nil {
		stages = append(stages, struct {
			name    string
			metrics map[string]float64
		}{"Stage1", P.stage1DB.GetMetrics()})
		r, d := P.stage1DB.LookupStats()
		reqLookups += r
		dropLookups += d
	}
	if P.stage2DB != nil {
		stages = append(stages, struct {
			name    string
			metrics map[string]float64
		}{"Stage2", P.stage2DB.GetMetrics()})
		r, d := P.stage2DB.LookupStats()
		reqLookups += r
		dropLookups += d
	}
	if P.stage3 != nil {
		stages = append(stages, struct {
			name    string
			metrics map[string]float64
		}{"Stage3", P.stage3.GetMetrics()})
		r, d := P.stage3.LookupStats()
		reqLookups += r
		dropLookups += d
	}

	totals := make(map[string]float64)
	for _, st := range stages {
		for k, v := range st.metrics {
			meta[st.name+k] = ff(v)
			totals[k] += v
		}
	}
	for _, k := range []string{"TotalByteSent", "TotalWANTime", "TotalLANTime", "ClientStorageMB", "DBSizeInBytesMB", "CommCostPerBatchKB", "Rounds", "TotalPreProc",
		"PreprocCount", "PreprocPartitionCount", "PreprocBytes", "PreprocWANTime", "PreprocLANTime"} {
		if v, ok := totals[k]; ok {
			meta[k] = ff(v)
		}
	}
	meta["PIRPreprocessingTime"] = ff(totals["PreprocessingTime"])
	meta["PreprocessingTime"] = ff(totals["PreprocessingTime"])
	meta["PIRMaintainenceTime"] = ff(totals["MaintainenceTime"])
	meta["MaintainenceTime"] = ff(totals["MaintainenceTime"])

	tc := P.config.Tree
	meta["FailureProbLog2"] = "20"
	meta["B"] = strconv.Itoa(tc.B)
	meta["R"] = strconv.Itoa(tc.R)
	meta["L"] = strconv.Itoa(tc.L)
	meta["S"] = strconv.Itoa(tc.S)
	meta["K"] = strconv.Itoa(int(P.config.K))
	meta["KCandidates"] = strconv.Itoa(tc.KCandidates)
	meta["PIRBatchSize"] = strconv.FormatUint(P.batchSize, 10)
	meta["PIREnabled"] = strconv.FormatBool(P.enablePIR)
	meta["query_words"] = strconv.Itoa(tc.QueryWords)
	meta["strict_pir"] = strconv.FormatBool(bm25.StrictPIR)
	meta["pir_requested_lookups"] = strconv.FormatUint(reqLookups, 10)
	meta["pir_dropped_lookups"] = strconv.FormatUint(dropLookups, 10)
	meta["pir_row_shuffle"] = strconv.FormatBool(pianopir.ShuffleRows)
	meta["pir_threads"] = strconv.Itoa(bm25.PIRThreads)
	meta["pir_download_small"] = strconv.FormatBool(pianopir.DownloadIfCheaper)
	meta["pir_chunk_factor"] = ff(pianopir.ChunkSizeFactor)
	meta["pir_query_budget"] = ff(pianopir.QueryBudgetScale)
	meta["Stage3BatchSize"] = strconv.FormatUint(P.stage3BatchSize(), 10)
	meta["Stage3SplitQueries"] = strconv.FormatInt(bm25.Stage3SplitQueries(), 10)
	if P.variant != "" {
		meta["TreeVariant"] = P.variant
		meta["TreeMode"] = P.mode
	}
	meta["FinalRanker"] = "cosine"
	if P.mode == modeBM25Final {
		meta["FinalRanker"] = "bm25"
		meta["BM25QueryTerms"] = strconv.Itoa(P.qtermBM25.Terms())
	}
	if P.poolQueries > 0 {
		meta["CandidatePoolSize"] = ff(float64(P.poolDocs) / float64(P.poolQueries))
	}
	if P.centroids != nil {
		meta["CentroidGroups"] = strconv.Itoa(P.centroids.Groups)
		meta["CentroidGroupSize"] = strconv.Itoa(P.centroids.G)
		meta["CentroidMissingDocs"] = strconv.Itoa(P.centroids.Missing)
		meta["CentroidStorageMB"] = ff(P.centroids.StorageMB())
		meta["PIRClientStorageMB"] = ff(totals["ClientStorageMB"])
		meta["ClientStorageMB"] = ff(totals["ClientStorageMB"] + P.centroids.StorageMB())
		if P.queryCount > 0 {
			meta["centroid_search_avg_seconds"] = ff(P.centroidTotal.Seconds() / float64(P.queryCount))
		}
	}
	if P.stage1DB == nil {
		meta["stage1_level_databases"] = "0"
	} else {
		meta["stage1_level_databases"] = strconv.Itoa(len(P.stage1DB.Levels))
		meta["physical_cuckoo"] = strconv.FormatBool(len(P.stage1DB.Levels) > 0)
		meta["cuckoo_hash_functions"] = "2"
	}
	if P.stage1DB != nil && len(P.stage1DB.Levels) > 0 && P.stage1DB.Levels[0] != nil {
		t := P.stage1DB.Levels[0].Table
		meta["cuckoo_hash_functions"] = strconv.Itoa(max(t.Hashes, 2))
		meta["cuckoo_key_bytes"] = strconv.Itoa(t.KeyBytes)
		meta["ub_bits"] = strconv.Itoa(t.ValueBits)
		meta["stage1_entry_bytes"] = strconv.FormatUint(t.EntryWords*8, 10)
		meta["cuckoo_load_factor"] = ff(float64(t.ItemCount) / float64(t.SlotCount))
	}

	if P.queryCount > 0 {
		n := float64(P.queryCount)
		meta["round1_total_seconds"] = ff(P.round1Total.Seconds())
		meta["round2_total_seconds"] = ff(P.round2Total.Seconds())
		meta["round3_total_seconds"] = ff(P.round3Total.Seconds())
		meta["retrieval_total_seconds"] = ff(P.retrievalTotal.Seconds())
		meta["round1_avg_seconds"] = ff(P.round1Total.Seconds() / n)
		meta["round2_avg_seconds"] = ff(P.round2Total.Seconds() / n)
		meta["round3_avg_seconds"] = ff(P.round3Total.Seconds() / n)
		meta["retrieval_avg_seconds"] = ff(P.retrievalTotal.Seconds() / n)
	}
	return meta
}

func ff(v float64) string { return strconv.FormatFloat(v, 'f', -1, 64) }

type results struct {
	docIDs []string
}

func (r results) Decode(_ *globals.Args) []string { return r.docIDs }

func (P *PIRTree) DoSearch(QID string, k int) (globals.Decodable, error) {
	query, ok := P.queryMap[QID]
	if !ok {
		return nil, fmt.Errorf("query %s not in analyzed queries file", QID)
	}
	tc := P.config.Tree

	fullTerms := query.Terms
	query.Terms, query.OriginalLength = normalizeQueryTerms(query.Terms, tc.QueryWords)
	logrus.Debugf("Query %s terms (%d real): %v", QID, query.OriginalLength, query.Terms)

	qIdx := -1
	if P.stage3 != nil {
		if i, ok := P.queryEmbIdx[query.ID]; ok {
			qIdx = i
		}
	}

	retrievalStarted := time.Now()
	var start time.Time
	var hitSubs []bm25.HitSubBlock
	if P.mode == modeCentroid {
		start = time.Now()
		if qIdx >= 0 {
			hitSubs = P.centroids.TopGroups(P.stage3.QueryEmbeddings[qIdx], tc.KCandidates, bm25.PIRThreads)
		}
		P.centroidTotal += time.Since(start)
	} else {
		start = time.Now()
		leafNodes := bm25.Round1BeamPrecomputed(P.layout, query.Terms, tc.L, P.stage1DB)
		P.round1Total += time.Since(start)
		if P.stage2DB != nil {
			start = time.Now()
			hitSubs = bm25.Round2BMWPrecomputed(P.layout, leafNodes, query.Terms, tc.S, tc.KCandidates, P.stage2DB)
			P.round2Total += time.Since(start)
		}
	}

	var ranked []string
	if P.stage3 != nil {
		var scorer func(int) float64
		if P.mode == modeBM25Final {
			scorer = func(doc int) float64 { return P.qtermBM25.Score(doc, fullTerms) }
		}
		start = time.Now()
		docIDs, _, mrr, pool := P.stage3.RerankWith(hitSubs, qIdx, nil, P.luceneIdx, scorer)
		P.round3Total += time.Since(start)
		P.recordPool(query.ID, pool)
		logrus.Debugf("Stage3 Rerank: Query %s MRR@10=%.4f, candidates=%d", query.ID, mrr, len(docIDs))
		ranked = docIDs[:min(k, len(docIDs))]
	} else {
		var pool []string
		for _, hit := range hitSubs {
			for docID := hit.Start; docID < hit.End; docID++ {
				pool = append(pool, bm25.InternalToExternal(P.luceneIdx, docID))
			}
		}
		P.recordPool(query.ID, pool)
		for _, hit := range hitSubs {
			for docID := hit.Start; docID < hit.End; docID++ {
				if P.luceneIdx != nil {
					if extID, err := P.luceneIdx.ConvertInternalToExternalID(docID); err == nil && extID != 0 {
						ranked = append(ranked, fmt.Sprintf("%d", extID))
					}
				} else {
					ranked = append(ranked, fmt.Sprintf("%d", docID))
				}
			}
		}
	}

	P.retrievalTotal += time.Since(retrievalStarted)
	P.queryCount++
	return results{docIDs: ranked}, nil
}

func (P *PIRTree) recordPool(qid string, pool []string) {
	P.poolDocs += int64(len(pool))
	P.poolQueries++
	if P.relevant == nil {
		return
	}
	rel := P.relevant[qid]
	hits := []string{}
	seen := map[string]bool{}
	for _, d := range pool {
		if _, ok := rel[d]; ok && !seen[d] {
			seen[d] = true
			hits = append(hits, d)
		}
	}
	P.pools[qid] = hits
}

func (P *PIRTree) CandidatePools() map[string][]string {
	if P.relevant == nil {
		return nil
	}
	return P.pools
}

func (P *PIRTree) KeepOwnRanking() bool { return P.mode == modeBM25Final }

func Runtree(config *globals.Args) *PIRTree {
	tc := config.Tree
	bm25.Debug = config.DebugLevel >= 1
	bm25.StrictPIR = tc.StrictPIR
	bm25.PIRThreads = max(pianopir.DefaultThreadNum, 1)

	if tc.Index == "" || tc.Queries == "" {
		logrus.Fatalf("tree needs -index and -queries")
	}

	P := &PIRTree{
		config:    *config,
		enablePIR: tc.Precompute && !tc.DisablePIR,
		batchSize: uint64(tc.PIRBatchSize),
		variant:   tc.TreeVariant,
		pools:     make(map[string][]string),
	}

	var err error
	if P.mode, err = treeMode(tc.TreeVariant); err != nil {
		logrus.Fatalf("%v", err)
	}
	if P.variant != "" {
		logrus.Infof("tree ablation: variant %s (mode %s)", P.variant, P.mode)
	}
	if tc.Precompute && P.mode != modeCentroid {
		P.layout, err = loadLayout(tc.LayoutPath)
		if err != nil {
			logrus.Fatalf("Error loading layout: %v", err)
		}
	} else {
		P.layout = &bm25.LayoutWithStats{N: int(config.DBSize), B: tc.B, R: tc.R}
	}

	docmapPath := filepath.Join(tc.Index, "docmap.bin")
	if _, err := os.Stat(docmapPath); err == nil {
		P.luceneIdx, err = bm25.NewLuceneIndex(docmapPath)
		if err != nil {
			logrus.Warnf("failed to open docmap at %s: %v", docmapPath, err)
			P.luceneIdx = nil
		}
	} else {
		logrus.Warnf("No docmap found at %s; output will use internal IDs", docmapPath)
	}

	analyzedQueriesPath := strings.Replace(tc.Queries, ".tsv", ".analyzed.json", 1)
	data, err := os.ReadFile(analyzedQueriesPath)
	if err != nil {
		logrus.Fatalf("Error reading analyzed queries file %s: %v", analyzedQueriesPath, err)
	}
	if err := json.Unmarshal(data, &P.analyzedQueries); err != nil {
		logrus.Fatalf("Error parsing analyzed queries JSON: %v", err)
	}
	P.queryMap = make(map[string]AnalyzedQuery, len(P.analyzedQueries))
	for _, q := range P.analyzedQueries {
		P.queryMap[q.ID] = q
	}

	if rel, err := bins.LoadQrels(config.DatasetMeta.Qrels); err != nil {
		logrus.Warnf("can't load %s (%v): no CandidateRecall", config.DatasetMeta.Qrels, err)
	} else {
		P.relevant = rel
	}

	if P.mode == modeBM25Final {
		if tc.BM25Dir == "" {
			logrus.Fatalf("-treeVariant %s needs -bm25-dir (tree/build_bm25_qterms.py)", P.variant)
		}
		P.qtermBM25, err = bm25.LoadQTermBM25(tc.BM25Dir, tc.K1, tc.BParam)
		if err != nil {
			logrus.Fatalf("bm25final: %v", err)
		}
		if P.luceneIdx != nil && P.luceneIdx.GetStats().NumDocs != P.qtermBM25.N {
			logrus.Fatalf("bm25final: %s has %d docs, the docmap %d: built for another doc order?", tc.BM25Dir,
				P.qtermBM25.N, P.luceneIdx.GetStats().NumDocs)
		}
		missing := 0
		for _, q := range P.analyzedQueries {
			for _, t := range q.Terms {
				if !P.qtermBM25.Has(t) {
					missing++
				}
			}
		}
		logrus.Infof("bm25final: postings of %d query terms from %s (N=%d avgdl=%.2f k1=%g b=%g); %d missing occurrences",
			P.qtermBM25.Terms(), tc.BM25Dir, P.qtermBM25.N, P.qtermBM25.AvgDL, tc.K1, tc.BParam, missing)
	}

	return P
}

func normalizeQueryTerms(terms []string, targetLength int) ([]string, int) {
	originalLen := len(terms)
	if targetLength <= 0 {
		return terms, originalLen
	}
	normalized := make([]string, targetLength)
	if len(terms) >= targetLength {
		copy(normalized, terms[:targetLength])
		return normalized, targetLength
	}
	copy(normalized, terms)
	for i := len(terms); i < targetLength; i++ {
		normalized[i] = fmt.Sprintf("__pir_padding_%d__", i)
	}
	return normalized, originalLen
}

func loadLayout(path string) (*bm25.LayoutWithStats, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("error reading layout file: %v", err)
	}
	var raw struct {
		N        int                `json:"N"`
		B        int                `json:"B"`
		R        int                `json:"r"`
		MinDLMap map[string]float64 `json:"min_dl_map"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("error parsing layout JSON: %v", err)
	}
	l := &bm25.LayoutWithStats{N: raw.N, B: raw.B, R: raw.R, MinDLMap: make(map[int]int)}
	for k, v := range raw.MinDLMap {
		var ik int
		fmt.Sscanf(k, "%d", &ik)
		l.MinDLMap[ik] = int(v)
	}
	return l, nil
}
