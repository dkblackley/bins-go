package bm25

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"sync"
	"sync/atomic"
	"unsafe"

	pianopir "github.com/dkblackley/bins-go/pir-old"
)

var (
	stage3SplitOnce    sync.Once
	stage3SplitQueries atomic.Int64 // queries whose Stage3 request was split (Stage3SplitQueries in metadata)
)

// Stage3SplitQueries is how many queries' Stage3 requests went out as more than one sub-batch.
func Stage3SplitQueries() int64 { return stage3SplitQueries.Load() }

// Stage3Reranker performs dense reranking using query/document embeddings
// Similar to step4.py: loads embeddings, computes cosine similarity, reranks
type Stage3Reranker struct {
	// Query embeddings: one embedding per query
	QueryEmbeddings [][]float32    // indexed by query index in order
	QueryIDMap      map[string]int // query_id -> index in QueryEmbeddings

	// Document embeddings: mmap of dimension D (typically 192 for PCA'd 768)
	DocEmbeddings [][]float32 // mmap'd to avoid memory overhead
	docFile       *os.File
	docEmbedMmap  []byte
	EmbedDim      int // e.g., 192
	BytesPerElem  int // 1 int8, 2 float16, 4 float32, 8 float64

	// Document ID map: maps internal doc index to external doc ID
	DocIDMap []string
	// Reverse map: external doc ID -> embedding array index
	DocIDReverseMap map[string]int
	PermBlockDocs   int

	// PIR support: optional PIR-backed embedding access
	pir       *pianopir.SimpleBatchPianoPIR
	pirUsable bool // true if PIR is initialized and can be used

	QueryBlocks int // public number of block lookups per query (0 = no padding)

	// Blocking & Permutation Support
	BlockPermutation []int // Maps LogicalBlockID -> PhysicalBlockID

	mu sync.RWMutex
}

// NewStage3Reranker initializes the reranker with embeddings
// docEmbedPath: path to document embeddings (mmap npy format)
// docIDMapPath: path to document ID mapping file (one doc ID per line)
// queryEmbedPath: path to query embeddings (npy format, loaded fully in memory)
// permutationPath: path to block permutation JSON map (optional)
// enablePIR: if true, initialize PIR for private embedding access
// batchSize: PIR batch size
func NewStage3Reranker(
	docEmbedPath, docIDMapPath, queryEmbedPath string,
	permutationPath string, // <--- New parameter
	embedDim int,
	enablePIR bool,
	batchSize uint64,
) (*Stage3Reranker, error) {
	sr := &Stage3Reranker{
		EmbedDim:     embedDim,
		BytesPerElem: 0, // will be set from NPY header
		QueryIDMap:   make(map[string]int),
		pir:          nil,
		pirUsable:    false,
	}

	// Load document embeddings (mmap)
	docFile, err := os.OpenFile(docEmbedPath, os.O_RDONLY, 0)
	if err != nil {
		return nil, fmt.Errorf("error opening doc embeddings file: %v", err)
	}
	sr.docFile = docFile

	docStat, err := docFile.Stat()
	if err != nil {
		sr.Close()
		return nil, fmt.Errorf("error getting doc embeddings file stats: %v", err)
	}

	// Memory-map the entire file (including header)
	fullMmap, err := mmap(docFile, docStat.Size())
	if err != nil {
		sr.Close()
		return nil, fmt.Errorf("error mmapping doc embeddings: %v", err)
	}

	// Parse NPY header to get actual shape and dtype
	numDocs, npyEmbedDim, bytesPerElem, dataStart, err := ParseNPYHeader(fullMmap)
	if err != nil {
		sr.Close()
		return nil, fmt.Errorf("error parsing NPY header: %v", err)
	}

	// Verify embedding dimension matches what we expect
	if npyEmbedDim != embedDim {
		fmt.Printf("WARNING: NPY file has embedding dim=%d, but embedDim parameter=%d. Using NPY value.\n", npyEmbedDim, embedDim)
	}

	// Point docEmbedMmap to the data portion only (skip header)
	sr.docEmbedMmap = fullMmap[dataStart:]
	sr.EmbedDim = npyEmbedDim
	sr.BytesPerElem = bytesPerElem

	// Verify the data size matches expectations
	expectedDataSize := numDocs * npyEmbedDim * bytesPerElem
	if len(sr.docEmbedMmap) < expectedDataSize {
		sr.Close()
		return nil, fmt.Errorf("data size mismatch: file has %d bytes, expected at least %d bytes for %d docs x %d dim x %d bytes/elem",
			len(sr.docEmbedMmap), expectedDataSize, numDocs, npyEmbedDim, bytesPerElem)
	}

	fmt.Printf("Stage3 Reranker: loaded %d document embeddings (dim=%d, bytes/elem=%d)\n", numDocs, npyEmbedDim, bytesPerElem)

	// Load document ID map
	docIDFile, err := os.OpenFile(docIDMapPath, os.O_RDONLY, 0)
	if err != nil {
		sr.Close()
		return nil, fmt.Errorf("error opening doc ID map file: %v", err)
	}
	defer docIDFile.Close()

	idmapStat, err := docIDFile.Stat()
	if err != nil {
		sr.Close()
		return nil, fmt.Errorf("error getting doc ID map file stats: %v", err)
	}

	idmapData := make([]byte, idmapStat.Size())
	_, err = docIDFile.Read(idmapData)
	if err != nil {
		sr.Close()
		return nil, fmt.Errorf("error reading doc ID map: %v", err)
	}

	// Parse line-by-line (one doc ID per line)
	sr.DocIDMap = parseDocIDs(string(idmapData))
	fmt.Printf("Stage3 Reranker: loaded %d document IDs\n", len(sr.DocIDMap))

	// Build reverse map: external doc ID -> embedding array index
	sr.DocIDReverseMap = make(map[string]int, len(sr.DocIDMap))
	for idx, extID := range sr.DocIDMap {
		sr.DocIDReverseMap[extID] = idx
	}
	fmt.Printf("Stage3 Reranker: built reverse map with %d entries\n", len(sr.DocIDReverseMap))

	// Load query embeddings (fully in memory)
	queryEmbedData, err := os.ReadFile(queryEmbedPath)
	if err != nil {
		sr.Close()
		return nil, fmt.Errorf("error reading query embeddings: %v", err)
	}

	// Parse NPY header for query embeddings
	numQueries, queryEmbedDim, queryBytesPerElem, queryDataStart, err := ParseNPYHeader(queryEmbedData)
	if err != nil {
		sr.Close()
		return nil, fmt.Errorf("error parsing query embeddings NPY header: %v", err)
	}

	// Verify query embedding dimension matches document embedding dimension
	if queryEmbedDim != sr.EmbedDim {
		fmt.Printf("WARNING: Query embeddings have dim=%d, but document embeddings have dim=%d. Using query dim.\n", queryEmbedDim, sr.EmbedDim)
		sr.EmbedDim = queryEmbedDim
	}

	// Extract query embeddings data (skip header)
	queryData := queryEmbedData[queryDataStart:]
	sr.QueryEmbeddings = parseQueryEmbeddings(queryData, numQueries, queryEmbedDim, queryBytesPerElem)
	fmt.Printf("Stage3 Reranker: loaded %d query embeddings (dim=%d, bytes/elem=%d)\n", len(sr.QueryEmbeddings), queryEmbedDim, queryBytesPerElem)

	// --- NEW: Load Block Permutation Map ---
	if permutationPath != "" {
		permData, err := os.ReadFile(permutationPath)
		if err != nil {
			return nil, fmt.Errorf("error reading permutation map: %v", err)
		}
		if err := json.Unmarshal(permData, &sr.BlockPermutation); err != nil {
			return nil, fmt.Errorf("error parsing permutation map: %v", err)
		}
		fmt.Printf("Stage3 Reranker: loaded block permutation map with %d entries\n", len(sr.BlockPermutation))
		sr.PermBlockDocs = (numDocs + len(sr.BlockPermutation) - 1) / len(sr.BlockPermutation)
		if sr.PermBlockDocs%8 != 0 {
			return nil, fmt.Errorf("permutation block size %d is not a multiple of the Stage3 PIR block size 8", sr.PermBlockDocs)
		}
	}

	// Initialize PIR for document embeddings if enabled
	if enablePIR {
		// --- BLOCKING & PADDING LOGIC ---
		blockSize := 8 // Treat 8 documents as 1 block

		// Calculate DB dimensions in terms of BLOCKS
		dbSize := uint64((numDocs + blockSize - 1) / blockSize)
		entrySizeBytes := uint64(sr.EmbedDim * bytesPerElem * blockSize)

		// The PIR DB is the embedding file itself: a read-only view of the mmap when it is 8-byte aligned and a
		// whole number of words (always, for float32/float16 rows of an even dim after a standard .npy header), so
		// nothing is copied to the heap. It used to be copied (convertBytesToUint64) and then padded with append,
		// which reallocates: up to 2x N x 768 B of heap, ~210 GB for msmarco-v2's 138M docs. A partial last block is
		// fine: the batch PIR zero-pads its short last partition (pir-old NewSimpleBatchPianoPIR).
		dbEntrySizeUint64 := entrySizeBytes / 8
		expectedLen := int(dbSize * dbEntrySizeUint64)
		var embedUint64 []uint64
		if b := sr.docEmbedMmap; len(b) > 0 && len(b)%8 == 0 && uintptr(unsafe.Pointer(&b[0]))%8 == 0 {
			embedUint64 = unsafe.Slice((*uint64)(unsafe.Pointer(&b[0])), len(b)/8)
			fmt.Printf("Stage3 PIR: DB is the mmap'd embedding file (%d words, %d short of %d blocks), not copied\n",
				len(embedUint64), expectedLen-len(embedUint64), dbSize)
		} else {
			embedUint64 = convertBytesToUint64(sr.docEmbedMmap)
			if len(embedUint64) < expectedLen {
				fmt.Printf("Stage3 PIR: Padding embedding data with %d zeros to match block alignment\n", expectedLen-len(embedUint64))
				embedUint64 = append(embedUint64, make([]uint64, expectedLen-len(embedUint64))...)
			}
		}

		sr.pir = pianopir.NewSimpleBatchPianoPIR(
			dbSize,
			entrySizeBytes,
			batchSize,
			embedUint64,
			20, // FailureProbLog2
		)
		sr.pir.SetThreadNum(PIRThreads)
		sr.pir.SetConstantWork(PIRConstantWork)
		fmt.Printf("Stage3 PIR (Blocking Mode): initialized with DBSize=%d blocks, EntrySize=%d bytes (8 docs/block), BatchSize=%d\n", dbSize, entrySizeBytes, batchSize)
		sr.pir.Preprocessing()
		fmt.Printf("Stage3 PIR: preprocessing complete\n")
		if StrictPIR {
			if err := verifyPackedPIR("Stage3", sr.pir, embedUint64, dbEntrySizeUint64); err != nil {
				return nil, err
			}
			fmt.Printf("Stage3 PIR: verified 32 sampled packed rows\n")
		}
		sr.pirUsable = true
	}

	return sr, nil
}

func (sr *Stage3Reranker) physicalDocIndex(docIdx int) int {
	if len(sr.BlockPermutation) == 0 {
		return docIdx
	}
	return sr.BlockPermutation[docIdx/sr.PermBlockDocs]*sr.PermBlockDocs + docIdx%sr.PermBlockDocs
}

// parseDocIDs parses line-separated doc IDs
func parseDocIDs(data string) []string {
	var ids []string
	var current []byte
	for i := 0; i < len(data); i++ {
		if data[i] == '\n' {
			if len(current) > 0 {
				ids = append(ids, string(current))
				current = nil
			}
		} else {
			current = append(current, data[i])
		}
	}
	if len(current) > 0 {
		ids = append(ids, string(current))
	}
	return ids
}

// decodeEmbedValue reads one embedding value of the .npy dtype width: 1 byte is
// int8 (per-vector absmax quantized by tree/tools/quantize_embeddings.py), 2 is
// float16, 4 float32, 8 float64. Cosine similarity ignores a per-vector scale,
// so int8 values are used as they are, without the scale.
func decodeEmbedValue(b []byte, bytesPerElem int) float32 {
	switch bytesPerElem {
	case 1:
		return float32(int8(b[0]))
	case 2:
		return float16ToFloat32(binary.LittleEndian.Uint16(b))
	case 4:
		return math.Float32frombits(binary.LittleEndian.Uint32(b))
	case 8:
		return float32(math.Float64frombits(binary.LittleEndian.Uint64(b)))
	}
	return 0
}

// float16ToFloat32 converts an IEEE 754 half-precision value.
func float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1f
	frac := uint32(h) & 0x3ff
	switch {
	case exp == 0 && frac == 0:
		return math.Float32frombits(sign)
	case exp == 0: // subnormal: renormalise
		e := uint32(127 - 15 + 1)
		for frac&0x400 == 0 {
			frac <<= 1
			e--
		}
		return math.Float32frombits(sign | e<<23 | (frac&0x3ff)<<13)
	case exp == 0x1f:
		return math.Float32frombits(sign | 0xff<<23 | frac<<13)
	}
	return math.Float32frombits(sign | (exp+127-15)<<23 | frac<<13)
}

// parseQueryEmbeddings parses embeddings from raw bytes (int8, float16, float32 or float64)
func parseQueryEmbeddings(data []byte, numQueries, embedDim, bytesPerElem int) [][]float32 {
	embeddings := make([][]float32, numQueries)
	for i := 0; i < numQueries; i++ {
		emb := make([]float32, embedDim)
		for j := 0; j < embedDim; j++ {
			offset := (i*embedDim + j) * bytesPerElem
			if offset+bytesPerElem <= len(data) {
				emb[j] = decodeEmbedValue(data[offset:offset+bytesPerElem], bytesPerElem)
			}
		}
		embeddings[i] = emb
	}
	return embeddings
}

// GetDocEmbedding retrieves a document embedding by internal doc index
// Returns float32 slice of length EmbedDim
func (sr *Stage3Reranker) GetDocEmbedding(docIdx int) []float32 {
	sr.mu.RLock()
	defer sr.mu.RUnlock()

	emb := make([]float32, sr.EmbedDim)
	for j := 0; j < sr.EmbedDim; j++ {
		offset := (docIdx*sr.EmbedDim + j) * sr.BytesPerElem
		if offset+sr.BytesPerElem <= len(sr.docEmbedMmap) {
			emb[j] = decodeEmbedValue(sr.docEmbedMmap[offset:offset+sr.BytesPerElem], sr.BytesPerElem)
		}
	}
	return emb
}

// GetDocEmbeddingBatch retrieves a batch of document embeddings using PIR if available
// docIndices: list of internal document indices
// Returns map of index -> embedding
func (sr *Stage3Reranker) GetDocEmbeddingBatch(docIndices []int) map[int][]float32 {
	sr.mu.RLock()
	defer sr.mu.RUnlock()

	result := make(map[int][]float32)

	// If PIR is not available or disabled, use direct reads
	if !sr.pirUsable || sr.pir == nil {
		if len(docIndices) > 0 && docIndices[0] == 7542593 {
			Debugf("DEBUG: GetDocEmbeddingBatch using DIRECT READ path (pirUsable=%v, pir==nil=%v)\n", sr.pirUsable, sr.pir == nil)
		}
		for _, idx := range docIndices {
			result[idx] = sr.getDocEmbeddingDirect(idx)
		}
		return result
	}

	// --- BLOCKING & SHUFFLING LOGIC START ---
	blockSize := 8
	seenBlocks := make(map[uint64]bool, len(docIndices))
	queryBlocks := make([]uint64, 0, len(docIndices))

	// 1. Identify which PHYSICAL blocks we need, preserving descending BM25 score order (so FCFS dropping in
	// constant-work drop mode only drops the lowest-ranked candidate blocks, never top candidates).
	for _, idx := range docIndices {
		bid := uint64(sr.physicalDocIndex(idx) / blockSize)
		if !seenBlocks[bid] {
			seenBlocks[bid] = true
			queryBlocks = append(queryBlocks, bid)
		}
	}

	// 2. In constant-work modes, enforce a public batch length QueryBlocks so Stage3 never leaks how many
	// unique 8-doc blocks matched (or whether 0 sub-blocks matched). Padding uses DummyRow so it never steals
	// partition slots from real candidate blocks.
	truncated := false
	if PIRConstantWork && sr.QueryBlocks > 0 {
		if len(queryBlocks) > sr.QueryBlocks {
			queryBlocks = queryBlocks[:sr.QueryBlocks]
			truncated = true
		}
		for len(queryBlocks) < sr.QueryBlocks {
			queryBlocks = append(queryBlocks, pianopir.DummyRow)
		}
	}

	// 3. Execute Batch Query. On a small corpus a query's blocks can be a large share of the DB (scifact: 648
	// blocks, c=256 candidates), more than one partition's query budget allows in one request; it then goes out
	// as several sub-batches (all real PIR queries, all their bytes counted, independent of each other).
	var responses [][]uint64
	var err error
	subBatches := sr.pir.SplitByPartitionLimit(queryBlocks)
	if len(subBatches) > 1 {
		stage3SplitOnce.Do(func() {
			fmt.Printf("Stage3 PIR: %d blocks need more than one partition's budget; sent as %d sub-batches "+
				"(and likewise for later queries)\n", len(queryBlocks), len(subBatches))
		})
		stage3SplitQueries.Add(1)
	}
	for _, sb := range subBatches {
		var part [][]uint64
		part, err = sr.pir.Query(sb)
		if err != nil {
			break
		}
		responses = append(responses, part...)
	}
	if err != nil {
		if StrictPIR {
			panic(fmt.Sprintf("Stage3 PIR batch query failed: %v", err))
		}
		fmt.Printf("Stage3 PIR batch query error: %v, falling back to direct read\n", err)
		for _, idx := range docIndices {
			result[idx] = sr.getDocEmbeddingDirect(idx)
		}
		return result
	}

	if len(responses) != len(queryBlocks) {
		panic(fmt.Sprintf("Stage3 PIR returned %d blocks; want %d", len(responses), len(queryBlocks)))
	}

	// 4. Unpack responses into map: PhysicalBlockID -> Data
	blockData := make(map[uint64][]byte)
	for i, bid := range queryBlocks {
		if bid == pianopir.DummyRow {
			continue
		}
		data := convertUint64ToBytes(responses[i])
		if StrictPIR && !droppedRow(responses[i]) {
			entryBytes := sr.EmbedDim * sr.BytesPerElem * blockSize
			start := int(bid) * entryBytes
			end := min(start+entryBytes, len(sr.docEmbedMmap))
			if start >= end || len(data) < end-start {
				panic(fmt.Sprintf("Stage3 PIR block %d has invalid response bounds", bid))
			}
			for offset := 0; offset < end-start; offset++ {
				if data[offset] != sr.docEmbedMmap[start+offset] {
					panic(fmt.Sprintf("Stage3 PIR block %d byte %d mismatch: got %#x, want %#x", bid, offset, data[offset], sr.docEmbedMmap[start+offset]))
				}
			}
		}
		blockData[bid] = data
	}

	pirMisses := 0
	// 5. Extract specific embeddings from retrieved blocks
	for _, docIdx := range docIndices {
		physicalDoc := sr.physicalDocIndex(docIdx)
		offsetInBlock := physicalDoc % blockSize
		physicalBlockID := physicalDoc / blockSize

		if rawBlock, ok := blockData[uint64(physicalBlockID)]; ok {
			// Calculate byte offsets for this specific embedding within the block
			embSize := sr.EmbedDim * sr.BytesPerElem
			start := offsetInBlock * embSize
			end := start + embSize

			if end <= len(rawBlock) {
				embBytes := rawBlock[start:end]
				// Convert bytes to float32
				emb := make([]float32, sr.EmbedDim)
				for j := 0; j < sr.EmbedDim; j++ {
					bOffset := j * sr.BytesPerElem
					emb[j] = decodeEmbedValue(embBytes[bOffset:bOffset+sr.BytesPerElem], sr.BytesPerElem)
				}
				result[docIdx] = emb
			} else {
				pirMisses++
			}
		} else if !truncated {
			pirMisses++
		}
		if pirMisses > 0 {
			if StrictPIR {
				panic(fmt.Sprintf("Stage3 PIR: %d/%d candidate embeddings missing from responses", pirMisses, len(docIndices)))
			}
			fmt.Printf("Stage3 PIR: %d/%d candidate embeddings missing from responses\n", pirMisses, len(docIndices))
		}
	}
	// --- BLOCKING & SHUFFLING LOGIC END ---

	return result
}

// getDocEmbeddingDirect reads embedding directly without PIR
func (sr *Stage3Reranker) getDocEmbeddingDirect(docIdx int) []float32 {
	emb := make([]float32, sr.EmbedDim)
	docIdx = sr.physicalDocIndex(docIdx)
	for j := 0; j < sr.EmbedDim; j++ {
		offset := (docIdx*sr.EmbedDim + j) * sr.BytesPerElem
		if offset+sr.BytesPerElem <= len(sr.docEmbedMmap) {
			emb[j] = decodeEmbedValue(sr.docEmbedMmap[offset:offset+sr.BytesPerElem], sr.BytesPerElem)
		}
	}
	// Debug: Check for specific NaN-producing index
	if docIdx == 7542593 {
		Debugf("DEBUG: getDocEmbeddingDirect(idx=%d): first 5 values = [%.6f %.6f %.6f %.6f %.6f]\n",
			docIdx, emb[0], emb[1], emb[2], emb[3], emb[4])
		hasNaN := false
		for _, v := range emb {
			if math.IsNaN(float64(v)) {
				hasNaN = true
				break
			}
		}
		if hasNaN {
			Debugf("  WARNING: Embedding contains NaN!\n")
		}
	}
	return emb
}

// CosineSimilarity computes cosine similarity between two embeddings
func CosineSimilarity(a, b []float32) float32 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}

	var dotProd, normA, normB float32
	for i := 0; i < len(a); i++ {
		dotProd += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}

	if normA == 0 || normB == 0 {
		return 0
	}

	return dotProd / (float32(math.Sqrt(float64(normA))) * float32(math.Sqrt(float64(normB))))
}

// RerankerResults represents reranking output
type RerankerResults struct {
	QueryID string
	DocIDs  []string  // reranked doc IDs
	Scores  []float32 // cosine similarity scores
	MRRAt10 float32   // MRR@10 (if gold set provided)
}

// RerankedResult represents one query's reranking result
// Rerank sorts hitSubBlocks by dense similarity scores
// hitSubBlocks: from Round2 (doc ranges with BM25 internal doc IDs)
// queryIdx: index into QueryEmbeddings
// goldDocIDs: set of relevant doc IDs for evaluation (optional)
// luceneIdx: for converting BM25 internal IDs to external IDs
// Returns: reranked doc IDs with scores
func (sr *Stage3Reranker) Rerank(
	hitSubBlocks []HitSubBlock,
	queryIdx int,
	goldDocIDs map[string]bool,
	luceneIdx *LuceneIndex,
) ([]string, []float32, float32) {
	docIDs, scores, mrr, _ := sr.RerankWith(hitSubBlocks, queryIdx, goldDocIDs, luceneIdx, nil)
	return docIDs, scores, mrr
}

// RerankWith is Rerank with two additions for the tree ablation (-treeVariant):
//   - scorer: if not nil, a candidate's final score is scorer(its internal doc ID) instead of the cosine similarity
//     (bm25final). The embeddings are still fetched through the Stage 3 PIR, so the cost is the same as a cosine
//     re-rank, and a candidate is scored only if its embedding came back, exactly as before.
//   - pool: the external IDs of every candidate handed to the final ranking (the docs of hitSubBlocks that have an
//     embedding), for the candidate-pool recall (metadata CandidateRecall).
func (sr *Stage3Reranker) RerankWith(
	hitSubBlocks []HitSubBlock,
	queryIdx int,
	goldDocIDs map[string]bool,
	luceneIdx *LuceneIndex,
	scorer func(internalID int) float64,
) ([]string, []float32, float32, []string) {
	if queryIdx < 0 || queryIdx >= len(sr.QueryEmbeddings) {
		return nil, nil, 0, nil
	}

	queryEmb := sr.QueryEmbeddings[queryIdx]

	// Collect all candidate doc indices from hitSubBlocks
	// Note: hitSubBlocks contain BM25 internal doc IDs, NOT embedding indices!
	// We need to convert: BM25 internal ID -> external ID -> embedding index
	type docCandidate struct {
		bm25InternalID int
		externalID     string
		embeddingIdx   int
	}
	var candidates []docCandidate

	for _, hit := range hitSubBlocks {
		for bm25InternalID := hit.Start; bm25InternalID < hit.End; bm25InternalID++ {
			// Convert BM25 internal ID to external ID (falls back to the internal ID, see InternalToExternal)
			externalID := InternalToExternal(luceneIdx, bm25InternalID)

			// Look up embedding index for this external ID
			if embIdx, ok := sr.DocIDReverseMap[externalID]; ok {
				candidates = append(candidates, docCandidate{
					bm25InternalID: bm25InternalID,
					externalID:     externalID,
					embeddingIdx:   embIdx,
				})
			} else {
				// No embedding found for this doc - skip it
				// fmt.Printf("WARNING: No embedding found for external ID %s (BM25 internal %d)\n", externalID, bm25InternalID)
			}
		}
	}

	if len(candidates) == 0 {
		if PIRConstantWork && sr.pirUsable && sr.pir != nil && sr.QueryBlocks > 0 {
			sr.GetDocEmbeddingBatch(nil) // send public-size dummy Stage3 batch so 0-hit queries are invisible
		}
		return nil, nil, 0, nil
	}
	pool := make([]string, len(candidates))
	for i, cand := range candidates {
		pool[i] = cand.externalID
	}

	// Debug: check if gold doc is in candidate pool
	if Debug && len(goldDocIDs) > 0 {
		goldFoundInPool := false
		for _, cand := range candidates {
			if goldDocIDs[cand.externalID] {
				Debugf("DEBUG Stage3: Gold doc %s (BM25 internal=%d, emb idx=%d) FOUND in candidate pool\n",
					cand.externalID, cand.bm25InternalID, cand.embeddingIdx)
				goldFoundInPool = true
				break
			}
		}
		if !goldFoundInPool {
			Debugf("DEBUG Stage3: Gold doc NOT FOUND in candidate pool of %d docs\n", len(candidates))
		}
	}

	// Fetch embeddings using embedding indices
	embeddingIndices := make([]int, len(candidates))
	for i, cand := range candidates {
		embeddingIndices[i] = cand.embeddingIdx
	}
	embeddings := sr.GetDocEmbeddingBatch(embeddingIndices)

	// Debug: check embeddings for gold doc
	if Debug && len(goldDocIDs) > 0 {
		for _, cand := range candidates {
			if goldDocIDs[cand.externalID] {
				if emb, ok := embeddings[cand.embeddingIdx]; ok && len(emb) >= 5 {
					Debugf("DEBUG Stage3: Gold doc embedding (first 5): %.4f %.4f %.4f %.4f %.4f\n",
						emb[0], emb[1], emb[2], emb[3], emb[4])
				}
				break
			}
		}
		// Also print query embedding sample
		if len(queryEmb) >= 5 {
			Debugf("DEBUG Stage3: Query embedding (first 5): %.4f %.4f %.4f %.4f %.4f\n",
				queryEmb[0], queryEmb[1], queryEmb[2], queryEmb[3], queryEmb[4])
		}
	}

	// Score and rerank
	type scoredDoc struct {
		externalID string
		score      float32
	}

	scored := make([]scoredDoc, 0, len(candidates))
	for _, cand := range candidates {
		embIdx := cand.embeddingIdx
		if emb, ok := embeddings[embIdx]; ok {
			var score float32
			if scorer != nil {
				score = float32(scorer(cand.bm25InternalID))
			} else {
				score = CosineSimilarity(queryEmb, emb)
			}
			// Check for NaN
			if math.IsNaN(float64(score)) {
				fmt.Printf("WARNING: NaN score for external ID %s (emb idx %d)\n", cand.externalID, embIdx)
				// Check if embedding contains NaN
				hasNaN := false
				for _, v := range emb {
					if math.IsNaN(float64(v)) {
						hasNaN = true
						break
					}
				}
				if hasNaN {
					fmt.Printf("  Embedding contains NaN values!\n")
				}
			}
			scored = append(scored, scoredDoc{cand.externalID, score})
		}
	}

	// Sort by score descending. Up to exchangeSortMax candidates this is the original O(n^2) exchange sort, kept so
	// every tree grid run (pools of at most c*s = 3200 docs) ranks ties exactly as before; bigger pools (the centroid
	// ablation fetches up to 32768 docs per query) would take hours with it and use a stable sort instead.
	if len(scored) <= exchangeSortMax {
		for i := 0; i < len(scored); i++ {
			for j := i + 1; j < len(scored); j++ {
				if scored[j].score > scored[i].score {
					scored[i], scored[j] = scored[j], scored[i]
				}
			}
		}
	} else {
		sort.SliceStable(scored, func(i, j int) bool { return scored[i].score > scored[j].score })
	}

	// Extract results
	docIDs := make([]string, len(scored))
	scores := make([]float32, len(scored))
	for i, s := range scored {
		docIDs[i] = s.externalID
		scores[i] = s.score
	}

	// Compute MRR@10 if gold set provided
	// Debug: print gold-set sample keys and top returned docIDs to diagnose mismatches
	if Debug && len(goldDocIDs) > 0 { // only debug when gold docs exist
		Debugf("DEBUG Stage3: gold size=%d\n", len(goldDocIDs))
		// print up to 5 sample gold keys
		i := 0
		for k := range goldDocIDs {
			if i < 5 {
				Debugf("  gold[%d]=%s\n", i+1, k)
				i++
			} else {
				break
			}
		}
		// Find where gold docs rank
		for goldID := range goldDocIDs {
			for rank, docID := range docIDs {
				if docID == goldID {
					Debugf("DEBUG Stage3: Gold doc %s found at rank %d (score=%.4f)\n", goldID, rank+1, scores[rank])
					break
				}
			}
		}
		// print top returned docIDs
		Debugf("DEBUG Stage3: top returned docIDs (top 10):\n")
		for t := 0; t < 10 && t < len(docIDs); t++ {
			Debugf("  %d -> %s (score=%.4f)\n", t+1, docIDs[t], scores[t])
		}
	}

	var mrr float32 = 0
	if len(goldDocIDs) > 0 {
		for rank := 0; rank < 10 && rank < len(docIDs); rank++ {
			if _, ok := goldDocIDs[docIDs[rank]]; ok {
				mrr = 1.0 / float32(rank+1)
				break
			}
		}
	}

	return docIDs, scores, mrr, pool
}

// exchangeSortMax: see the sort in RerankWith.
const exchangeSortMax = 4096

// Close releases resources
func (sr *Stage3Reranker) Close() error {
	sr.mu.Lock()
	defer sr.mu.Unlock()

	if sr.docEmbedMmap != nil {
		if err := unmmap(sr.docEmbedMmap); err != nil {
			return fmt.Errorf("error unmapping doc embeddings: %v", err)
		}
		sr.docEmbedMmap = nil
	}

	if sr.docFile != nil {
		if err := sr.docFile.Close(); err != nil {
			return fmt.Errorf("error closing doc embeddings file: %v", err)
		}
		sr.docFile = nil
	}

	return nil
}

func (pre *Stage3Reranker) GetMetrics() map[string]float64 {
	if pre.pir == nil {
		return nil
	}
	return pre.pir.GetMetrics()
}
