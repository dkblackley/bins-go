package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/schollz/progressbar/v3"
	"github.com/sirupsen/logrus"
	"pillar/Pacmann"
	"pillar/bins"
	"pillar/diskstore"
	"pillar/globals"
	"pillar/pianopir"
	"pillar/tiptoe"
	run_tree "pillar/tree/cmd"
)

type PIRImplement interface {
	GetMetaData() map[string]string
	DoSearch(QID string, k int) (globals.Decodable, error)
	Preprocess()
	PIRPreprocess() time.Duration
	GetBatchNums() (uint64, uint64, uint64)
}

var datasetDisplayNames = map[string]string{
	"nq":             "NQ",
	"fever":          "FEVER",
	"msmarco-v2":     "MSMARCO-v2",
	"msmarco-v2-25m": "MSMARCO-v2-25M",
	"msmarco-v2-50m": "MSMARCO-v2-50M",
}

func GetDatasets(root, name string) globals.DatasetMetadata {
	switch name {
	case "msmarco":
		return globals.DatasetMetadata{
			Name:        "Marco",
			IndexDir:    root + "/index_marco",
			OriginalDir: root + "/msmarco/corpus.jsonl",
			Queries:     root + "/msmarco/queries.dev.small.jsonl",
			Qrels:       root + "/msmarco/qrels/qrels.dev.tsv",
			Vectors: globals.Vectors{
				CorpusVec: root + "/msmarco/msmarco_corpus_embed_f32.npy",
				QueryVec:  root + "/msmarco/msmarco_query_embed_f32.npy",
			},
		}
	case "scifact":
		return globals.DatasetMetadata{
			Name:        "SciFact",
			IndexDir:    root + "/index_scifact",
			OriginalDir: root + "/scifact/corpus.jsonl",
			Queries:     root + "/scifact/queries.jsonl",
			Qrels:       root + "/scifact/qrels/test.tsv",
			Vectors: globals.Vectors{
				CorpusVec: root + "/scifact/scifact_corpus_embed_f32.npy",
				QueryVec:  root + "/scifact/scifact_query_embed_f32.npy",
			},
		}
	}

	pretty, ok := datasetDisplayNames[name]
	if !ok {
		pretty = name
	}
	if _, err := os.Stat(root + "/" + name + "/corpus.jsonl"); err != nil {
		logrus.Warnf("Dataset %q: %s/%s/corpus.jsonl not found (%v)", name, root, name, err)
	}
	return globals.DatasetMetadata{
		Name:        pretty,
		IndexDir:    root + "/index_" + name,
		OriginalDir: root + "/" + name + "/corpus.jsonl",
		Queries:     root + "/" + name + "/queries.jsonl",
		Qrels:       root + "/" + name + "/qrels/test.tsv",
		Vectors: globals.Vectors{
			CorpusVec: root + "/" + name + "/" + name + "_corpus_embed_f32.npy",
			QueryVec:  root + "/" + name + "/" + name + "_query_embed_f32.npy",
		},
	}
}

func fatal(format string, args ...any) {
	diskstore.Cleanup()
	logrus.Fatalf(format, args...)
}

func main() {
	// Shared flags
	DBSize := flag.Uint("n", 8841823, "Number of documents/vectors in DB")
	searchType := flag.String("t", "bins", "Method: 'bins', 'tree', 'pacmann', 'tiptoe', or 'index' (build bins Bluge index and exit)")
	dbFileName := flag.String("name", "msmarco", "Dataset name")
	datasetsDirectory := flag.String("dataset", "../datasets", "Root directory containing datasets and indexes")
	topK := flag.Uint("k", 10, "Number of results to return")
	dimensions := flag.Uint("dim", 192, "Embedding dimensionality")
	maxQueries := flag.Int("max-queries", 0, "Maximum number of queries to run (0 = all; tree, tiptoe)")
	debugLevel := flag.Int("debug", 0, "Debug level: -1 errors only, 0 info, 1 debug, 2 trace")
	outFile := flag.String("outFile", "results", "Output filename stem (writes <outFile>.json and <outFile>_reRank.json)")
	outDir := flag.String("outDir", ".", "Directory to write output JSON files and metadata.json")

	// Shared PIR flags (apply to bins, tree, pacmann)
	pirThreads := flag.Int("pir-threads", 30, "[pir] Worker goroutines for BatchPIR partitions")
	pirDownloadSmall := flag.Bool("pir-download-small", false, "[pir] Download a DB in the clear when Piano hints are >= DB size")
	pirChunkFactor := flag.Float64("pir-chunk-factor", 2.0, "[pir] ChunkSize = next pow2 >= factor*sqrt(partition rows)")
	pirQueryBudget := flag.Float64("pir-query-budget", 1.0, "[pir] Scale on sqrt(n)ln(n) queries between hint refreshes")
	simulate := flag.Bool("simulate", false, "[pir] Simulate PIR (skip hints and XOR; server timings written as -1)")
	noram := flag.Bool("noram", false, "[pir] Low-RAM mode: mmap PIR DBs, hint tables (bins), and embeddings on disk")
	noramDir := flag.String("noram-dir", "temp_storage", "[pir] Scratch directory for -noram mmap files")
	noramBlockMB := flag.Uint64("noram-hint-block-mb", 512, "[pir] MB of hint table filled per pass in -noram mode")

	// PILLAR-Bin flags
	vectors := flag.Bool("vectors", true, "[bins] true = single DB storing embeddings (vec1), false = ID DB + embedding DB (vec0)")
	dChoice := flag.Uint("d", 1, "[bins] Extra hash choices per term (0..d)")
	binSize := flag.Uint("binSize", 1000000, "[bins] Number of hash bins")
	docsPerBin := flag.Uint("docsPerBin", 100, "[bins] Maximum documents stored per bin")
	idBatch := flag.Uint("idBatch", 0, "[bins] vec0 ID-DB batch size (0 = 24)")
	vecBatch := flag.Uint("vecBatch", 0, "[bins] vec0 embedding-DB batch size per round (0 = automatic)")
	vecRounds := flag.Uint("vecRounds", 0, "[bins] vec0 embedding-DB rounds per query (0 = automatic)")
	vecOrder := flag.String("vecOrder", "rr", "[bins] vec0 candidate order: 'rr' (round-robin) or 'bin' (term-by-term)")
	vecPrune := flag.Bool("vecPrune", true, "[bins] vec0: omit docs that appear in no bin from the embedding DB")
	maxTerms := flag.Uint("maxTerms", 0, "[bins] Keep only the first N analysed query terms (0 = all)")
	save := flag.Bool("save", false, "[bins] Save constructed bins to <name>_unigram_DB.csv")
	load := flag.Bool("load", false, "[bins] Load pre-built bins from <name>_unigram_DB.csv")

	// PACMANN flags
	stepN := flag.Uint("steps", 15, "[pacmann] Number of graph traversal steps")
	neighborNum := flag.Uint("neighb", 32, "[pacmann] Number of neighbors retrieved per step")

	// PILLAR-Tree flags
	index := flag.String("index", "", "[tree] Path to Lucene index directory containing docmap.bin")
	queries := flag.String("queries", "", "[tree] Path to queries.tsv (loads sibling .analyzed.json)")
	B := flag.Int("B", 32, "[tree] Leaf block size")
	r := flag.Int("r", 32, "[tree] Tree fan-out for Round 1")
	L := flag.Int("L", 100, "[tree] Beam width for Round 1")
	s := flag.Int("s", 8, "[tree] Sub-block size for Round 2")
	kCandidates := flag.Int("k_candidates", 128, "[tree] Candidate sub-blocks selected in Round 2")
	k1 := flag.Float64("k1", 0.9, "[tree] BM25 k1 parameter (for -treeVariant *bm25final)")
	bParam := flag.Float64("b", 0.4, "[tree] BM25 b parameter (for -treeVariant *bm25final)")
	precompute := flag.Bool("precompute", false, "[tree] Load precomputed Stage 1/2 artifacts")
	stage1DataBin := flag.String("stage1-data-bin", "", "[tree] Path to Stage-1 data.bin")
	stage1IdmapBin := flag.String("stage1-idmap-bin", "", "[tree] Path to Stage-1 idmap.bin")
	stage2DataBin := flag.String("stage2-data-bin", "", "[tree] Path to Stage-2 data.bin")
	stage2IdmapBin := flag.String("stage2-idmap-bin", "", "[tree] Path to Stage-2 idmap.bin")
	layoutPath := flag.String("layout-path", "", "[tree] Path to layout.json")
	vocab := flag.String("vocab", "", "[tree] Path to stage1_vocab.json")
	scale := flag.Float64("scale", 10.0, "[tree] Quantization scale factor")
	pirBatchSize := flag.Int64("pir-batch-size", 1024, "[tree] Stage 1/2 BatchPIR batch size")
	stage3BatchSize := flag.Int64("stage3-batch-size", 32, "[tree] Stage 3 embedding BatchPIR batch size")
	docEmbedFlag := flag.String("doc-embed", "", "[tree] Path to Stage 3 document embeddings (.npy)")
	docIDMap := flag.String("doc-id-map", "", "[tree] Path to Stage 3 document ID map (.ids)")
	queryEmbedFlag := flag.String("query-embed", "", "[tree] Path to Stage 3 query embeddings (.npy)")
	queryWords := flag.Int("query-words", 8, "[tree] Fixed query term count q* (pad/truncate)")
	blockPerm := flag.String("block-permutation", "", "[tree] Path to optional block permutation JSON")
	disablePIR := flag.Bool("disable-pir", false, "[tree] Diagnostic: use direct plaintext reads instead of PIR")
	strictPIR := flag.Bool("strict-pir", true, "[tree] Verify PIR responses against local plaintext DB")
	cuckooLoadFactor := flag.Float64("cuckoo-load-factor", 0.4, "[tree] Cuckoo table load factor")
	cuckooHashes := flag.Int("cuckoo-hashes", 2, "[tree] Hash functions per Cuckoo key (2 or 3)")
	cuckooKeyBytes := flag.Int("cuckoo-key-bytes", 8, "[tree] Key bytes stored per Cuckoo slot (1..8)")
	cuckooUBBits := flag.Int("ub-bits", 8, "[tree] Bits per Stage 1/2 upper bound (1..8)")
	cuckooMaxKicks := flag.Int("cuckoo-max-kicks", 1000, "[tree] Max displacement kicks per Cuckoo insertion")
	cuckooBuildAttempts := flag.Int("cuckoo-build-attempts", 8, "[tree] Max full-table Cuckoo rehash attempts")
	cuckooCacheDir := flag.String("cuckoo-cache-dir", "", "[tree] Persistent cache directory for Cuckoo tables")
	treeVariant := flag.String("treeVariant", "", "[tree] Ablation variant: [clustered|random|kmeans][-bm25final|-centroid]")
	bm25Dir := flag.String("bm25-dir", "", "[tree] Directory of postings from tree/build_bm25_qterms.py (-treeVariant *bm25final)")

	// Tiptoe baseline flags (requires build with -tags tiptoe)
	tiptoeDir := flag.String("tiptoe-dir", "", "[tiptoe] Preprocessed Tiptoe directory")
	tiptoeEmbHint := flag.Int("tiptoe-emb-hint-mb", 500, "[tiptoe] Ranking-service hint size target in MB")
	tiptoeURLHint := flag.Int("tiptoe-url-hint-mb", 100, "[tiptoe] URL-service hint size target in MB")

	flag.Parse()

	switch *debugLevel {
	case 0:
		logrus.SetLevel(logrus.InfoLevel)
	case 1:
		logrus.SetLevel(logrus.DebugLevel)
	case 2:
		logrus.SetLevel(logrus.TraceLevel)
	default:
		logrus.SetLevel(logrus.ErrorLevel)
	}
	logrus.SetReportCaller(true)
	logrus.SetFormatter(&logrus.TextFormatter{FullTimestamp: true})

	diskstore.StartPeakSampler(os.Getenv("PIR_PEAK_FILE"))
	if *noram {
		if _, err := diskstore.Init(*noramDir, *dbFileName+"_"+*searchType); err != nil {
			logrus.Fatalf("%v", err)
		}
		defer diskstore.Cleanup()
		pianopir.HintStore = diskstore.ZeroTable
		pianopir.HintBlockBytes = *noramBlockMB << 20
		if *searchType != "bins" {
			logrus.Warnf("-noram: only bins keep their PIR DB on disk; for -t %s only .npy embeddings are mmap'd", *searchType)
		}
	}

	if *pirThreads < 1 {
		fatal("-pir-threads must be at least 1")
	}
	pianopir.DefaultThreadNum = *pirThreads
	pianopir.DownloadIfCheaper = *pirDownloadSmall
	if *pirChunkFactor > 0 {
		pianopir.ChunkSizeFactor = *pirChunkFactor
	}
	if *pirQueryBudget > 0 {
		pianopir.QueryBudgetScale = *pirQueryBudget
	}
	if *simulate {
		switch *searchType {
		case "bins", "pacmann", "tree":
		default:
			fatal("-simulate only applies to Piano PIR methods (bins, pacmann, tree), not %q", *searchType)
		}
		pianopir.Simulate = true
		logrus.Warnf("SIMULATED PIR: no hints built and no XOR done; server timings in metadata.json are -1")
	}

	meta := GetDatasets(*datasetsDirectory, *dbFileName)

	docEmbed := meta.Vectors.CorpusVec
	queryEmbed := meta.Vectors.QueryVec
	if *docEmbedFlag != "" {
		docEmbed = *docEmbedFlag
	}
	if *queryEmbedFlag != "" {
		queryEmbed = *queryEmbedFlag
	}
	if *stage2DataBin == "" {
		*stage2DataBin = *datasetsDirectory + "/tree/stage2/data.bin"
	}
	if *stage2IdmapBin == "" {
		*stage2IdmapBin = *datasetsDirectory + "/tree/stage2/idmap.bin"
	}
	if *layoutPath == "" {
		*layoutPath = *datasetsDirectory + "/tree/layout_with_stats.json"
	}

	config := globals.Args{
		DatasetsDirectory: *datasetsDirectory,
		K:                 *topK,
		SearchType:        *searchType,
		DataName:          *dbFileName,
		DBSize:            *DBSize,
		Dimensions:        *dimensions,
		MaxQueries:        *maxQueries,
		DebugLevel:        *debugLevel,
		OutFile:           *outFile,
		OutDir:            *outDir,
		DatasetMeta:       meta,
		Metadata:          make(map[string]string),
		Bins: globals.BinsConf{
			Vectors:    *vectors,
			DChoice:    *dChoice,
			BinSize:    *binSize,
			DocsPerBin: *docsPerBin,
			IDBatch:    *idBatch,
			VecBatch:   *vecBatch,
			VecRounds:  *vecRounds,
			VecOrder:   *vecOrder,
			VecPrune:   *vecPrune,
			MaxTerms:   *maxTerms,
			Save:       *save,
			Load:       *load,
		},
		Pacmann: globals.PacmannConf{
			Steps:     *stepN,
			Neighbors: *neighborNum,
		},
		Tree: globals.TreeConf{
			Index:               *index,
			Queries:             *queries,
			B:                   *B,
			R:                   *r,
			L:                   *L,
			S:                   *s,
			KCandidates:         *kCandidates,
			K1:                  *k1,
			BParam:              *bParam,
			Precompute:          *precompute,
			Stage1DataBin:       *stage1DataBin,
			Stage1IdmapBin:      *stage1IdmapBin,
			Stage2DataBin:       *stage2DataBin,
			Stage2IdmapBin:      *stage2IdmapBin,
			LayoutPath:          *layoutPath,
			Vocab:               *vocab,
			Scale:               *scale,
			PIRBatchSize:        *pirBatchSize,
			Stage3BatchSize:     *stage3BatchSize,
			DocEmbed:            docEmbed,
			DocIDMap:            *docIDMap,
			QueryEmbed:          queryEmbed,
			QueryWords:          *queryWords,
			BlockPerm:           *blockPerm,
			DisablePIR:          *disablePIR,
			StrictPIR:           *strictPIR,
			CuckooLoadFactor:    *cuckooLoadFactor,
			CuckooHashes:        *cuckooHashes,
			CuckooKeyBytes:      *cuckooKeyBytes,
			CuckooUBBits:        *cuckooUBBits,
			CuckooMaxKicks:      *cuckooMaxKicks,
			CuckooBuildAttempts: *cuckooBuildAttempts,
			CuckooCacheDir:      *cuckooCacheDir,
			TreeVariant:         *treeVariant,
			BM25Dir:             *bm25Dir,
		},
		Tiptoe: globals.TiptoeConf{
			Dir:       *tiptoeDir,
			EmbHintMB: *tiptoeEmbHint,
			URLHintMB: *tiptoeURLHint,
		},
	}

	if *searchType == "index" {
		logrus.Infof("Building bins index %s from %s", meta.IndexDir, meta.OriginalDir)
		start := time.Now()
		bins.Must(bins.BuildBinsIndex(meta))
		logrus.Infof("Index built in %s", time.Since(start))
		return
	}

	if qr, err := bins.LoadQrels(meta.Qrels); err != nil {
		fatal("qrels: can't load %s: %v", meta.Qrels, err)
	} else if len(qr) == 0 {
		fatal("qrels: %s holds no relevance judgements", meta.Qrels)
	}

	type npyNeed struct {
		path      string
		rows, dim int
	}
	need := []npyNeed{
		{meta.Vectors.CorpusVec, int(*DBSize), int(*dimensions)},
		{meta.Vectors.QueryVec, 0, int(*dimensions)},
	}
	if *searchType == "tree" {
		need = append(need, npyNeed{docEmbed, 0, int(*dimensions)}, npyNeed{queryEmbed, 0, int(*dimensions)})
	}
	for _, e := range need {
		if err := diskstore.CheckNpyFloat32(e.path, e.rows, e.dim); err != nil {
			fatal("embeddings: %v", err)
		}
	}

	qids := getQIDS(config)
	config.QueryNum = uint(len(qids))
	if config.QueryNum <= 19 {
		logrus.Errorf("Only %d queries loaded from %s; exiting", config.QueryNum, config.DatasetMeta.Queries)
		diskstore.Cleanup()
		os.Exit(3)
	}

	var impl PIRImplement
	switch *searchType {
	case "bins":
		if config.Bins.Vectors {
			impl = bins.MakeVecBinsSingle(&config)
		} else {
			impl = bins.MakeVecDb(&config)
		}
	case "pacmann":
		impl = Pacmann.PacmannMain(&config)
	case "tree":
		impl = run_tree.Runtree(&config)
	case "tiptoe":
		impl = tiptoe.MakeTiptoe(&config)
	default:
		fatal("Invalid search type %q: want bins, tree, pacmann, tiptoe, or index", *searchType)
	}
	if closer, ok := impl.(interface{ Close() }); ok {
		defer closer.Close()
	}

	config.DocIDMap, _ = bins.MakeDocIDAndQueryIDMap(config.DatasetMeta)
	if f, ok := impl.(interface{ FilterQIDs([]string) []string }); ok {
		qids = f.FilterQIDs(qids)
		logrus.Infof("%s answers %d of %d queries", *searchType, len(qids), config.QueryNum)
	}

	startPre := time.Now()
	impl.Preprocess()
	endPre := time.Now()
	logrus.Infof("Preprocessing finished in %s", endPre.Sub(startPre))

	for k, v := range impl.GetMetaData() {
		config.Metadata[k] = v
	}
	keys := make([]string, 0, len(config.Metadata))
	for k := range config.Metadata {
		keys = append(keys, k)
	}
	for _, k := range keys {
		config.Metadata["Pre"+k] = config.Metadata[k]
	}

	start := time.Now()
	encodedAnswers := doPIRSearch(impl, qids, int(config.K))
	end := time.Now()

	for k, v := range impl.GetMetaData() {
		config.Metadata[k] = v
	}
	config.Metadata["PreprocessingTime"] = endPre.Sub(startPre).String()
	config.Metadata["NumQueries"] = strconv.Itoa(len(qids))
	if *noram {
		config.Metadata["noram"] = "true"
	}
	config.Metadata["TotalAnswerTime"] = end.Sub(start).String()
	logrus.Infof("Answers finished in %s", end.Sub(start))

	// Only single-DB bins (vec1) decodes raw embeddings back to doc IDs via SHA-256 hash lookup.
	if *searchType == "bins" && config.Bins.Vectors {
		config.IDLookup = bins.MakeLookup(meta, int(*DBSize), int(*dimensions))
	}

	answers := make(map[string][]string, len(encodedAnswers))
	bar := progressbar.NewOptions64(
		int64(len(encodedAnswers)),
		progressbar.OptionSetDescription("Decoding answers"),
		progressbar.OptionShowElapsedTimeOnFinish(),
	)
	decodeQIDs := make([]string, 0, len(encodedAnswers))
	for qid := range encodedAnswers {
		decodeQIDs = append(decodeQIDs, qid)
	}
	var (
		decodeMu   sync.Mutex
		decodeWG   sync.WaitGroup
		nextDecode atomic.Int64
	)
	for w := 0; w < runtime.GOMAXPROCS(0); w++ {
		decodeWG.Add(1)
		go func() {
			defer decodeWG.Done()
			for {
				i := int(nextDecode.Add(1) - 1)
				if i >= len(decodeQIDs) {
					return
				}
				qid := decodeQIDs[i]
				ids := encodedAnswers[qid].Decode(&config)
				decodeMu.Lock()
				answers[qid] = ids
				decodeMu.Unlock()
				_ = bar.Add(1)
			}
		}()
	}
	decodeWG.Wait()
	encodedAnswers = nil
	_ = bar.Finish()

	start = time.Now()
	reRanked := CosineReRank(answers, &config)
	if o, ok := impl.(interface{ KeepOwnRanking() bool }); ok && o.KeepOwnRanking() {
		config.Metadata["MRRCosineTopK"] = config.Metadata["MRR"]
		config.Metadata["RecallCosineTopK"] = config.Metadata["Recall"]
		config.Metadata["MRR"] = config.Metadata["MRRPreReRank"]
		config.Metadata["Recall"] = config.Metadata["RecallPreReRank"]
		reRanked = answers
	}
	if p, ok := impl.(interface{ CandidatePools() map[string][]string }); ok {
		candidateRecall(p.CandidatePools(), &config)
	}
	config.Metadata["ReRankTime"] = time.Since(start).String()

	markSimulated(config.Metadata, *simulate)
	config.Metadata["PeakAnonMB"] = fmt.Sprintf("%.0f", diskstore.PeakAnonMB())
	if *noram {
		config.Metadata["NoRAMPeakAnonMB"] = config.Metadata["PeakAnonMB"]
	}

	if err := os.MkdirAll(config.OutDir, 0o755); err != nil {
		fatal("mkdir %s: %v", config.OutDir, err)
	}
	writeJSON(fmt.Sprintf("%s/%s.json", config.OutDir, config.OutFile), answers)
	writeJSON(fmt.Sprintf("%s/%s_reRank.json", config.OutDir, config.OutFile), reRanked)
	writeJSON(fmt.Sprintf("%s/metadata.json", config.OutDir), config.Metadata)
}

func markSimulated(meta map[string]string, simulated bool) {
	meta["Simulated"] = strconv.FormatBool(simulated)
	if !simulated {
		return
	}
	for k := range meta {
		if !strings.Contains(k, "Time") && !strings.Contains(k, "_seconds") {
			continue
		}
		if strings.Contains(k, "LAN") || strings.Contains(k, "WAN") ||
			strings.Contains(k, "ReRank") || strings.Contains(k, "GraphGeneration") {
			continue
		}
		meta[k] = "-1"
	}
}

func writeJSON(path string, v any) {
	f, err := os.Create(path)
	if err != nil {
		fatal("create %s: %v", path, err)
	}
	defer func() {
		if err := f.Close(); err != nil {
			fatal("close %s: %v", path, err)
		}
	}()
	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		fatal("encode %s: %v", path, err)
	}
	logrus.Infof("Wrote %s", path)
}

func getQIDS(config globals.Args) []string {
	queries, err := bins.LoadQueries(config.DatasetMeta.Queries)
	if err != nil {
		fatal("load queries %s: %v", config.DatasetMeta.Queries, err)
	}
	ids := make([]string, len(queries))
	for i, q := range queries {
		ids[i] = q.ID
	}
	return ids
}

func doPIRSearch(impl PIRImplement, qids []string, k int) map[string]globals.Decodable {
	logrus.Infof("Starting PIR search on %d queries", len(qids))
	decodables := make(map[string]globals.Decodable, len(qids))
	bar := progressbar.NewOptions64(
		int64(len(qids)),
		progressbar.OptionSetDescription("Answering queries"),
		progressbar.OptionShowElapsedTimeOnFinish(),
	)
	for _, q := range qids {
		if err := bar.Add(1); err != nil {
			fatal("progress bar: %v", err)
		}
		finished, needed, support := impl.GetBatchNums()
		if finished+needed >= support {
			_ = impl.PIRPreprocess()
		}
		results, err := impl.DoSearch(q, k)
		if err != nil {
			logrus.Errorf("Error querying PIR for %s: %v", q, err)
			continue
		}
		decodables[q] = results
	}
	_ = bar.Finish()
	return decodables
}

type ScoredDoc struct {
	ID    string
	Score float32
}

func CosineReRank(results map[string][]string, config *globals.Args) map[string][]string {
	queries, err := bins.LoadQueries(config.DatasetMeta.Queries)
	if err != nil {
		fatal("Error loading queries from %s: %v", config.DatasetMeta.Queries, err)
	}
	qrels, err := bins.LoadQrels(config.DatasetMeta.Qrels)
	if err != nil {
		fatal("Error loading qrels from %s: %v", config.DatasetMeta.Qrels, err)
	}

	config.Metadata["MRRPreReRank"] = fmt.Sprintf("%.4f", calcMRR(results, qrels))
	config.Metadata["RecallPreReRank"] = fmt.Sprintf("%.4f", calcRecall(results, qrels))

	docEmbed, err := globals.LoadFloat32MatrixFromNpy(config.DatasetMeta.Vectors.CorpusVec, int(config.DBSize), int(config.Dimensions))
	if err != nil {
		fatal("Error loading doc embeddings from %s: %v", config.DatasetMeta.Vectors.CorpusVec, err)
	}
	queryEmbed, err := globals.LoadFloat32MatrixFromNpy(config.DatasetMeta.Vectors.QueryVec, int(config.QueryNum), int(config.Dimensions))
	if err != nil {
		fatal("Error loading query embeddings from %s: %v", config.DatasetMeta.Vectors.QueryVec, err)
	}

	qidEmbedMap := make(map[string][]float32, len(queries))
	for i, q := range queries {
		qidEmbedMap[q.ID] = queryEmbed[i]
	}
	docEmbedMap := make(map[string][]float32, len(docEmbed))
	for i := range docEmbed {
		if docID, ok := config.DocIDMap[i]; ok {
			docEmbedMap[docID] = docEmbed[i]
		}
	}

	newResults := make(map[string][]string, len(results))
	missed := 0
	for qid, docIds := range results {
		queryEmb := qidEmbedMap[qid]
		scoredDocs := make([]ScoredDoc, 0, len(docIds))
		seen := make(map[string]bool, len(docIds))
		for _, docId := range docIds {
			if docId == "-1" || seen[docId] {
				continue
			}
			seen[docId] = true
			if docEmb, ok := docEmbedMap[docId]; ok {
				scoredDocs = append(scoredDocs, ScoredDoc{ID: docId, Score: globals.CosineSimilarity(queryEmb, docEmb)})
			} else {
				logrus.Errorf("Doc %s has no embedding", docId)
				missed++
			}
		}
		sort.Slice(scoredDocs, func(i, j int) bool {
			return scoredDocs[i].Score > scoredDocs[j].Score
		})
		limit := min(int(config.K), len(scoredDocs))
		finalDocs := make([]string, limit)
		for i := 0; i < limit; i++ {
			finalDocs[i] = scoredDocs[i].ID
		}
		newResults[qid] = finalDocs
	}
	logrus.Infof("Missed %d docs", missed)

	config.Metadata["MRR"] = fmt.Sprintf("%.4f", calcMRR(newResults, qrels))
	config.Metadata["Recall"] = fmt.Sprintf("%.4f", calcRecall(newResults, qrels))
	logrus.Infof("MRR Pre re-rank: %s, Post re-rank: %s", config.Metadata["MRRPreReRank"], config.Metadata["MRR"])
	logrus.Infof("Recall Pre re-rank: %s, Post re-rank: %s", config.Metadata["RecallPreReRank"], config.Metadata["Recall"])
	return newResults
}

func candidateRecall(pools map[string][]string, config *globals.Args) {
	if pools == nil {
		return
	}
	qrels, err := bins.LoadQrels(config.DatasetMeta.Qrels)
	if err != nil {
		fatal("CandidateRecall: can't load qrels %s: %v", config.DatasetMeta.Qrels, err)
	}
	config.Metadata["CandidateRecall"] = fmt.Sprintf("%.4f", calcRecall(pools, qrels))
	logrus.Infof("CandidateRecall: %s", config.Metadata["CandidateRecall"])
}

func calcMRR(results map[string][]string, qrels map[string]map[string]int) float64 {
	sumMRR := 0.0
	queryCount := 0
	for qid, rankedDocs := range results {
		relDocs, exists := qrels[qid]
		if !exists || len(relDocs) == 0 {
			continue
		}
		for i, docID := range rankedDocs {
			if _, isRel := relDocs[docID]; isRel {
				sumMRR += 1.0 / float64(i+1)
				break
			}
		}
		queryCount++
	}
	if queryCount == 0 {
		return 0.0
	}
	return sumMRR / float64(queryCount)
}

func calcRecall(results map[string][]string, qrels map[string]map[string]int) float64 {
	sumRecall := 0.0
	queryCount := 0
	for qid, rankedDocs := range results {
		relDocs, exists := qrels[qid]
		if !exists || len(relDocs) == 0 {
			continue
		}
		hits := 0
		seen := make(map[string]bool, len(rankedDocs))
		for _, docID := range rankedDocs {
			if seen[docID] {
				continue
			}
			seen[docID] = true
			if _, isRel := relDocs[docID]; isRel {
				hits++
			}
		}
		sumRecall += float64(hits) / float64(len(relDocs))
		queryCount++
	}
	if queryCount == 0 {
		return 0.0
	}
	return sumRecall / float64(queryCount)
}
