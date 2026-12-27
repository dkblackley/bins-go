package pianopir

import (
	"fmt"
	"log"
	"math"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sirupsen/logrus"
)

const (
	RealQueryPerPartition = 2
	QueryPerPartition     = 2
	DefaultValue          = 0xdeadbeef
	// DummyRow is a sentinel logical row ID for padding a public-size batch.
	// It counts toward len(idx) so the per-partition query cap stays public,
	// without consuming a real partition slot.
	DummyRow = uint64(math.MaxUint64)
)

var (
	// DefaultThreadNum sets the worker goroutine count used by SimpleBatchPianoPIR.
	DefaultThreadNum = 30
	// DownloadIfCheaper returns the plain DB to the client when Piano hints would
	// take at least as much client storage as the DB itself (decided from public sizes only).
	DownloadIfCheaper = false
	// ShuffleRows places rows across partitions using ShufflePermutation (ShuffleSeed).
	ShuffleRows = true
)

type SimpleBatchPianoPIRConfig struct {
	DBEntryByteNum  uint64
	MaxDBEntrySize  uint64
	DBSize          uint64
	BatchSize       uint64
	PartitionNum    uint64
	PartitionSize   uint64
	ThreadNum       uint64
	FailureProbLog2 uint64
	BatchNumNeeded  uint64
	FixedWidth      bool // true = flat zero-copy DB (exact accounting, full-width zero drops)
	NoDrop          bool // internal: serve all lookups in a batch (used by startup verification)
}

// SimpleBatchPianoPIR implements constant-work partial batch retrieval ("drop" mode):
// each partition receives a public cap of max(max(len(idx), BatchSize)/PartitionNum, 1)
// queries per batch; rows beyond the cap are not sent and return a zero entry.
type SimpleBatchPianoPIR struct {
	config *SimpleBatchPianoPIRConfig
	subPIR []*PianoPIR

	FinishedBatchNum         uint64
	QueriesMadeInPartition   uint64
	SupportBatchNum          uint64
	localStorage             uint64
	commCostPerBatchOnline   uint64
	commCostPerBatchOffline  uint64
	permutation              []uint32 // logical -> physical position (nil when ShuffleRows == false)
	roundsMade               uint64
	InitialPreprocessingTime float64
	MaintainenceTime         float64
	TotalPreProcs            uint

	batches            uint64
	requestedLookups   uint64
	droppedLookups     uint64
	observedMaxLoadSum uint64
	queryNumToMakeSum  uint64

	download bool
	rawDB    [][]uint64
	flatDB   []uint64
}

func partitionConfig(partitionSize, maxDBEntrySize, dbEntryByteNum, failureProbLog2, hintRound uint64, fixedWidth bool) PianoPIRConfig {
	chunkSize, setSize := pianoChunkLayout(partitionSize)
	return PianoPIRConfig{
		DBEntryByteNum:  dbEntryByteNum,
		MaxDBEntrySize:  maxDBEntrySize,
		DBSize:          partitionSize,
		ChunkSize:       chunkSize,
		SetSize:         setSize,
		ThreadNum:       hintRound,
		HintRound:       hintRound,
		FailureProbLog2: failureProbLog2,
		FixedWidth:      fixedWidth,
	}
}

// BatchHintStorageBytes returns the client hint storage NewFlatBatchPianoPIR would
// allocate for the given parameters without constructing the PIR instances.
func BatchHintStorageBytes(dbSize, dbEntryByteNum, batchSize, failureProbLog2 uint64) float64 {
	partNum := batchSize / RealQueryPerPartition
	partSize := (dbSize + partNum - 1) / partNum
	sub := partitionConfig(partSize, dbEntryByteNum/8, dbEntryByteNum, failureProbLog2, 8, true)
	return float64(partNum) * hintStorageBytes(&sub)
}

// NewSimpleBatchPianoPIR builds a BatchPIR over a variable-length jagged DB (used by bins, PACMANN, docfetch).
func NewSimpleBatchPianoPIR(dbSize, maxDBEntrySize, dbEntryByteNum, batchSize uint64,
	rawDB [][]uint64, failureProbLog2, batchNumNeeded uint64) *SimpleBatchPianoPIR {
	if uint64(len(rawDB)) != dbSize {
		log.Fatalf("BatchPIR len(rawDB) = %d; want %d", len(rawDB), dbSize)
	}
	partNum := batchSize / RealQueryPerPartition
	partSize := (dbSize + partNum - 1) / partNum
	partNum = (dbSize + partSize - 1) / partSize

	threads := max(uint64(DefaultThreadNum), 1)
	config := &SimpleBatchPianoPIRConfig{
		DBEntryByteNum:  dbEntryByteNum,
		MaxDBEntrySize:  maxDBEntrySize,
		DBSize:          dbSize,
		BatchSize:       batchSize,
		PartitionNum:    partNum,
		PartitionSize:   partSize,
		ThreadNum:       threads,
		FailureProbLog2: failureProbLog2,
		BatchNumNeeded:  batchNumNeeded,
		FixedWidth:      false,
	}

	if DownloadIfCheaper {
		sub := partitionConfig(partSize, maxDBEntrySize, dbEntryByteNum, failureProbLog2, 30, false)
		hintBytes := float64(partNum) * hintStorageBytes(&sub)
		dbBytes := float64(rawDBBytes(rawDB))
		if hintBytes >= dbBytes {
			logrus.Infof("BatchPIR: hints (%.2f MB) >= DB (%.2f MB); downloading DB directly",
				hintBytes/1024/1024, dbBytes/1024/1024)
			return &SimpleBatchPianoPIR{
				config:          config,
				download:        true,
				rawDB:           rawDB,
				SupportBatchNum: math.MaxUint64 / 2,
			}
		}
	}

	if maxQ := uint64(math.Sqrt(float64(partSize)) * math.Log(float64(partSize))); maxQ < 4*QueryPerPartition {
		log.Fatalf("BatchSize %d too large for DBSize %d: %d-row partitions allow only %d lookups between preprocessings",
			batchSize, dbSize, partSize, maxQ)
	}

	var perm []uint32
	viewDB := rawDB
	if ShuffleRows {
		if dbSize >= uint64(noRow) {
			log.Fatalf("BatchPIR: %d rows do not fit 32-bit permutation", dbSize)
		}
		inv := ShufflePermutation(dbSize)
		perm = make([]uint32, dbSize)
		viewDB = make([][]uint64, dbSize)
		for physIdx, logicalID := range inv {
			perm[logicalID] = uint32(physIdx)
			viewDB[physIdx] = rawDB[logicalID]
		}
	}

	subPIR := make([]*PianoPIR, partNum)
	for i := uint64(0); i < partNum; i++ {
		start := i * partSize
		end := min((i+1)*partSize, dbSize)
		subCfg := partitionConfig(partSize, maxDBEntrySize, dbEntryByteNum, failureProbLog2, 30, false)
		subPIR[i] = NewPianoPIR(&subCfg, viewDB[start:end:end])
	}

	return &SimpleBatchPianoPIR{
		config:      config,
		subPIR:      subPIR,
		permutation: perm,
	}
}

// NewFlatBatchPianoPIR builds a zero-copy BatchPIR over a flat fixed-width DB (used by PILLAR-Tree).
// flatDB may stop less than one entry short of dbSize*entryWords; missing trailing words read as zero.
func NewFlatBatchPianoPIR(dbSize, dbEntryByteNum, batchSize uint64,
	flatDB []uint64, failureProbLog2 uint64) *SimpleBatchPianoPIR {
	entryWords := dbEntryByteNum / 8
	if want := int(dbSize * entryWords); len(flatDB) > want || (dbSize > 0 && len(flatDB) <= want-int(entryWords)) {
		log.Fatalf("BatchPIR: len(flatDB) = %d; want %d (or less than one entry short)", len(flatDB), want)
	}

	partNum := batchSize / RealQueryPerPartition
	partSize := (dbSize + partNum - 1) / partNum

	config := &SimpleBatchPianoPIRConfig{
		DBEntryByteNum:  dbEntryByteNum,
		MaxDBEntrySize:  entryWords,
		DBSize:          dbSize,
		BatchSize:       batchSize,
		PartitionNum:    partNum,
		PartitionSize:   partSize,
		ThreadNum:       max(min(uint64(DefaultThreadNum), partNum), 1),
		FailureProbLog2: failureProbLog2,
		FixedWidth:      true,
	}

	if DownloadIfCheaper {
		hintBytes := BatchHintStorageBytes(dbSize, dbEntryByteNum, batchSize, failureProbLog2)
		dbBytes := float64(dbSize) * float64(dbEntryByteNum)
		if hintBytes >= dbBytes {
			logrus.Infof("BatchPIR: hints (%.2f MB) >= DB (%.2f MB); downloading DB directly",
				hintBytes/1024/1024, dbBytes/1024/1024)
			if len(flatDB) < int(dbSize*entryWords) {
				padded := make([]uint64, dbSize*entryWords)
				copy(padded, flatDB)
				flatDB = padded
			}
			return &SimpleBatchPianoPIR{
				config:          config,
				download:        true,
				flatDB:          flatDB,
				SupportBatchNum: math.MaxUint64 / 2,
			}
		}
	}

	subPIR := make([]*PianoPIR, partNum)
	if ShuffleRows {
		if dbSize >= uint64(noRow) {
			log.Fatalf("BatchPIR: %d rows do not fit 32-bit permutation", dbSize)
		}
		invInts := ShufflePermutation(dbSize)
		perm := make([]uint32, dbSize)
		inv := make([]uint32, dbSize)
		for physIdx, logicalID := range invInts {
			perm[logicalID] = uint32(physIdx)
			inv[physIdx] = uint32(logicalID)
		}
		for i := uint64(0); i < partNum; i++ {
			start, end := min(i*partSize, dbSize), min((i+1)*partSize, dbSize)
			subCfg := partitionConfig(partSize, entryWords, dbEntryByteNum, failureProbLog2, 8, true)
			subPIR[i] = newFlatPianoPIRView(&subCfg, flatDB, inv[start:end:end])
		}
		return &SimpleBatchPianoPIR{config: config, subPIR: subPIR, permutation: perm}
	}

	for i := uint64(0); i < partNum; i++ {
		start, end := min(i*partSize, dbSize), min((i+1)*partSize, dbSize)
		partDB := make([]uint64, partSize*entryWords)
		if start < end {
			srcEnd := min(end*entryWords, uint64(len(flatDB)))
			if start*entryWords < srcEnd {
				copy(partDB, flatDB[start*entryWords:srcEnd])
			}
		}
		subCfg := partitionConfig(partSize, entryWords, dbEntryByteNum, failureProbLog2, 8, true)
		subPIR[i] = newFlatPianoPIRView(&subCfg, partDB, nil)
	}
	return &SimpleBatchPianoPIR{config: config, subPIR: subPIR}
}

func (p *SimpleBatchPianoPIR) SetThreadNum(threads int) {
	if threads < 1 {
		threads = 1
	}
	if p.config.PartitionNum > 0 && uint64(threads) > p.config.PartitionNum {
		threads = int(p.config.PartitionNum)
	}
	p.config.ThreadNum = uint64(threads)
}

func (p *SimpleBatchPianoPIR) SetNoDrop(enabled bool) {
	p.config.NoDrop = enabled
}

func (p *SimpleBatchPianoPIR) RequestedLookups() uint64 { return p.requestedLookups }
func (p *SimpleBatchPianoPIR) DroppedLookups() uint64   { return p.droppedLookups }
func (p *SimpleBatchPianoPIR) Downloaded() bool         { return p.download }

func (p *SimpleBatchPianoPIR) physical(idx uint64) uint64 {
	if p.permutation == nil || idx >= uint64(len(p.permutation)) {
		return idx
	}
	return uint64(p.permutation[idx])
}

func (p *SimpleBatchPianoPIR) PartitionOf(logicalID uint64) uint64 {
	if p.download || p.config.PartitionNum <= 1 {
		return 0
	}
	return p.physical(logicalID) / p.config.PartitionSize
}

func (p *SimpleBatchPianoPIR) PartitionCap(queryCount int) int {
	if p.download || p.config.PartitionNum == 0 {
		return 0
	}
	publicN := max(queryCount, int(p.config.BatchSize))
	return max(publicN/int(p.config.PartitionNum), 1)
}

func (p *SimpleBatchPianoPIR) dropEntry() []uint64 {
	if p.config.FixedWidth {
		return make([]uint64, p.config.MaxDBEntrySize)
	}
	return make([]uint64, 1)
}

func (p *SimpleBatchPianoPIR) RecordStats() {
	p.localStorage = uint64(p.LocalStorageSize())
	if p.download {
		return
	}
	p.commCostPerBatchOnline = p.CommCostPerBatchOnline()
	p.SupportBatchNum = p.subPIR[0].client.MaxQueryNum / QueryPerPartition
	dbBytes := float64(p.config.DBSize) * float64(p.config.DBEntryByteNum)
	p.commCostPerBatchOffline = uint64(dbBytes / float64(p.SupportBatchNum))
}

func (p *SimpleBatchPianoPIR) Preprocessing() time.Duration {
	p.FinishedBatchNum = 0
	p.QueriesMadeInPartition = 0
	if p.download {
		p.TotalPreProcs = max(p.TotalPreProcs, 1)
		p.RecordStats()
		return 0
	}
	startTime := time.Now()
	threads := max(p.config.ThreadNum, 1)
	if threads > p.config.PartitionNum {
		threads = p.config.PartitionNum
	}
	var wg sync.WaitGroup
	wg.Add(int(threads))
	var nextPartition atomic.Uint64

	for tid := uint64(0); tid < threads; tid++ {
		go func() {
			defer wg.Done()
			for {
				i := nextPartition.Add(1) - 1
				if i >= p.config.PartitionNum {
					return
				}
				p.subPIR[i].Preprocessing()
			}
		}()
	}
	wg.Wait()

	elapsed := time.Since(startTime)
	if p.TotalPreProcs >= 1 {
		p.MaintainenceTime += elapsed.Seconds()
		p.TotalPreProcs++
	} else {
		p.InitialPreprocessingTime = elapsed.Seconds()
		p.TotalPreProcs = 1
	}
	logrus.Debugf("Preprocessing time = %v", elapsed)
	p.RecordStats()
	return elapsed
}

func (p *SimpleBatchPianoPIR) DummyPreprocessing() {
	if p.download {
		return
	}
	for i := uint64(0); i < p.config.PartitionNum; i++ {
		p.subPIR[i].DummyPreprocessing()
	}
	p.RecordStats()
}

func (p *SimpleBatchPianoPIR) localQuery(idx []uint64) ([][]uint64, error) {
	ret := make([][]uint64, len(idx))
	w := p.config.MaxDBEntrySize
	for i, row := range idx {
		if row == DummyRow {
			ret[i] = p.dropEntry()
			continue
		}
		if row >= p.config.DBSize {
			return nil, fmt.Errorf("BatchPIR index %d is outside database of size %d", row, p.config.DBSize)
		}
		ret[i] = make([]uint64, w)
		if p.config.FixedWidth {
			copy(ret[i], p.flatDB[row*w:(row+1)*w])
		} else {
			copy(ret[i], p.rawDB[row])
		}
	}
	return ret, nil
}

func (p *SimpleBatchPianoPIR) Query(idx []uint64) ([][]uint64, error) {
	if len(idx) == 0 {
		return [][]uint64{}, nil
	}
	if p.download {
		return p.localQuery(idx)
	}

	partitionQueries := make([][]uint64, p.config.PartitionNum)
	phys := make([]uint64, len(idx))
	seen := make(map[uint64]bool, len(idx))
	for i, logicalID := range idx {
		if logicalID == DummyRow {
			phys[i] = DummyRow
			continue
		}
		if logicalID >= p.config.DBSize {
			return nil, fmt.Errorf("BatchPIR index %d is outside database of size %d", logicalID, p.config.DBSize)
		}
		pos := p.physical(logicalID)
		phys[i] = pos
		if seen[pos] {
			continue
		}
		seen[pos] = true
		partIdx := pos / p.config.PartitionSize
		partitionQueries[partIdx] = append(partitionQueries[partIdx], pos)
	}

	maxLen := 0
	for i := range partitionQueries {
		if len(partitionQueries[i]) > maxLen {
			maxLen = len(partitionQueries[i])
		}
	}

	publicN := max(len(idx), int(p.config.BatchSize))
	queryNumToMake := max(publicN/int(p.config.PartitionNum), 1)
	if p.config.NoDrop {
		queryNumToMake = maxLen
	}

	p.requestedLookups += uint64(len(idx))
	if !p.config.NoDrop {
		for i := range partitionQueries {
			if over := len(partitionQueries[i]) - queryNumToMake; over > 0 {
				p.droppedLookups += uint64(over)
			}
		}
	}
	p.observedMaxLoadSum += uint64(maxLen)
	p.queryNumToMakeSum += uint64(queryNumToMake)
	p.batches++

	if uint64(queryNumToMake) >= p.subPIR[0].client.MaxQueryNum-2 {
		return nil, fmt.Errorf("BatchPIR request needs %d queries in one partition; maximum is %d",
			queryNumToMake, p.subPIR[0].client.MaxQueryNum-2)
	}
	if p.QueriesMadeInPartition+uint64(queryNumToMake) >= p.subPIR[0].client.MaxQueryNum-2 {
		logrus.Infof("Refreshing hints before batch (%d used, %d requested)", p.QueriesMadeInPartition, queryNumToMake)
		p.Preprocessing()
	}

	p.roundsMade++

	partResponses := make([]map[uint64][]uint64, p.config.PartitionNum)
	threads := max(p.config.ThreadNum, 1)
	if threads > p.config.PartitionNum {
		threads = p.config.PartitionNum
	}
	var wg sync.WaitGroup
	wg.Add(int(threads))
	var nextPart atomic.Uint64
	var firstErr error
	var errOnce sync.Once

	for tid := uint64(0); tid < threads; tid++ {
		go func() {
			defer wg.Done()
			for {
				i := nextPart.Add(1) - 1
				if i >= p.config.PartitionNum {
					return
				}
				queries := partitionQueries[i]
				for len(queries) < queryNumToMake {
					queries = append(queries, DefaultValue)
				}
				local := make(map[uint64][]uint64, queryNumToMake)
				for j := 0; j < queryNumToMake; j++ {
					row := queries[j]
					if row == DefaultValue {
						if _, err := p.subPIR[i].Query(0, false); err != nil {
							errOnce.Do(func() {
								firstErr = fmt.Errorf("partition %d dummy query %d failed: %w", i, j, err)
							})
							break
						}
						continue
					}
					localIdx := row - i*p.config.PartitionSize
					resp, err := p.subPIR[i].Query(localIdx, true)
					if err != nil {
						// Refresh only this partition and retry once.
						p.subPIR[i].Preprocessing()
						resp, err = p.subPIR[i].Query(localIdx, true)
					}
					if err != nil {
						errOnce.Do(func() {
							firstErr = fmt.Errorf("partition %d query %d failed: %w", i, j, err)
						})
						break
					}
					local[row] = resp
				}
				partResponses[i] = local
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}

	responses := make(map[uint64][]uint64, len(idx))
	for _, local := range partResponses {
		for row, resp := range local {
			responses[row] = resp
		}
	}

	ret := make([][]uint64, len(idx))
	for i := range idx {
		if idx[i] == DummyRow {
			ret[i] = p.dropEntry()
		} else if resp, ok := responses[phys[i]]; ok {
			ret[i] = resp
		} else if !p.config.NoDrop {
			ret[i] = p.dropEntry()
		} else {
			return nil, fmt.Errorf("BatchPIR produced no response for database row %d", idx[i])
		}
	}

	p.FinishedBatchNum += (uint64(queryNumToMake) + QueryPerPartition - 1) / QueryPerPartition
	p.QueriesMadeInPartition += uint64(queryNumToMake)
	return ret, nil
}

// SplitByPartitionLimit splits idx into sub-batches that fit within MaxQueryNum-3
// queries per partition. In drop mode, splitting depends only on the public batch size.
func (p *SimpleBatchPianoPIR) SplitByPartitionLimit(idx []uint64) [][]uint64 {
	if p.download || len(p.subPIR) == 0 || len(idx) == 0 {
		return [][]uint64{idx}
	}
	limit := max(int(p.subPIR[0].client.MaxQueryNum)-3, 1)
	if !p.config.NoDrop {
		maxChunk := max(limit*int(p.config.PartitionNum), 1)
		if len(idx) <= maxChunk {
			return [][]uint64{idx}
		}
		var out [][]uint64
		for start := 0; start < len(idx); start += maxChunk {
			out = append(out, idx[start:min(start+maxChunk, len(idx))])
		}
		return out
	}
	fits := func(b []uint64) bool {
		occ := make(map[uint64]int)
		for _, id := range b {
			if id == DummyRow {
				continue
			}
			part := p.physical(id) / p.config.PartitionSize
			occ[part]++
			if occ[part] > limit {
				return false
			}
		}
		return true
	}
	if fits(idx) {
		return [][]uint64{idx}
	}
	var out [][]uint64
	cur := make([]uint64, 0, len(idx))
	for _, id := range idx {
		if len(cur) > 0 && !fits(append(cur, id)) {
			out = append(out, cur)
			cur = make([]uint64, 0, len(idx))
		}
		cur = append(cur, id)
	}
	return append(out, cur)
}

func (p *SimpleBatchPianoPIR) LocalStorageSize() float64 {
	if p.download {
		return float64(p.config.DBSize) * float64(p.config.DBEntryByteNum)
	}
	var total float64
	for i := uint64(0); i < p.config.PartitionNum; i++ {
		total += p.subPIR[i].LocalStorageSize()
	}
	return total
}

func (p *SimpleBatchPianoPIR) LocalStorageSizeTrimmed() float64 {
	if p.config.FixedWidth {
		return p.LocalStorageSize()
	}
	if p.download {
		return float64(rawDBBytes(p.rawDB))
	}
	var total float64
	for i := uint64(0); i < p.config.PartitionNum; i++ {
		total += p.subPIR[i].LocalStorageSizeTrimmed()
	}
	return total
}

func (p *SimpleBatchPianoPIR) CommCostPerBatchOnline() uint64 {
	var total float64
	for i := range p.subPIR {
		total += p.subPIR[i].CommCostPerQuery() * float64(QueryPerPartition)
	}
	return uint64(total)
}

func (p *SimpleBatchPianoPIR) Config() *SimpleBatchPianoPIRConfig {
	return p.config
}

func (p *SimpleBatchPianoPIR) dbBytes() uint64 {
	if p.config.FixedWidth {
		return p.config.DBSize * p.config.DBEntryByteNum
	}
	if p.download {
		return rawDBBytes(p.rawDB)
	}
	var total uint64
	for i := range p.subPIR {
		total += rawDBBytes(p.subPIR[i].server.rawDB)
	}
	return total
}

// PreprocMetrics reports offline-phase (hint refresh) traffic across the whole run.
func (p *SimpleBatchPianoPIR) PreprocMetrics() map[string]float64 {
	if p.download {
		b := p.dbBytes()
		return map[string]float64{
			"PreprocCount":          1,
			"TotalPreProc":          1,
			"PreprocPartitionCount": 0,
			"PreprocBytes":          float64(b),
			"PreprocWANTime":        netTime(b, 1, 400, 0.05),
			"PreprocLANTime":        netTime(b, 1, 1000, 0.005),
		}
	}
	var parts, bytes uint64
	for _, sub := range p.subPIR {
		parts += sub.client.PreprocCount
		bytes += sub.client.PreprocBytes
	}
	full := uint64(p.TotalPreProcs)
	rounds := full
	if extra := int64(parts) - int64(full*p.config.PartitionNum); extra > 0 {
		rounds += uint64(extra)
	}
	return map[string]float64{
		"PreprocCount":          float64(full),
		"TotalPreProc":          float64(full),
		"PreprocPartitionCount": float64(parts),
		"PreprocBytes":          float64(bytes),
		"PreprocWANTime":        netTime(bytes, rounds, 400, 0.05),
		"PreprocLANTime":        netTime(bytes, rounds, 1000, 0.005),
	}
}

// GetMetrics returns this batch PIR's metrics as float64 values.
func (p *SimpleBatchPianoPIR) GetMetrics() map[string]float64 {
	if p.download {
		dbBytes := float64(p.dbBytes())
		m := map[string]float64{
			"TotalByteSent":      0,
			"TotalWANTime":       0,
			"TotalLANTime":       0,
			"Rounds":             0,
			"PreprocessingTime":  0,
			"MaintainenceTime":   0,
			"ClientStorageMB":    dbBytes / 1024 / 1024,
			"DBSizeInBytesMB":    dbBytes / 1024 / 1024,
			"CommCostPerBatchKB": 0,
			"DownloadedDBs":      1,
		}
		for k, v := range p.PreprocMetrics() {
			m[k] = v
		}
		return m
	}

	var totalByte, totalBytePadded uint64
	for i := uint64(0); i < p.config.PartitionNum; i++ {
		totalByte += p.subPIR[i].server.RetrievalCount
		totalBytePadded += p.subPIR[i].server.RetrievalCountPadded
	}
	dbBytes := float64(p.dbBytes())
	m := map[string]float64{
		"TotalByteSent":       float64(totalByte),
		"TotalByteSentPadded": float64(totalBytePadded),
		"TotalWANTime":        netTime(totalByte, p.roundsMade, 400, 0.05),
		"TotalLANTime":        netTime(totalByte, p.roundsMade, 1000, 0.005),
		"TotalWANTimePadded":  netTime(totalBytePadded, p.roundsMade, 400, 0.05),
		"TotalLANTimePadded":  netTime(totalBytePadded, p.roundsMade, 1000, 0.005),
		"Rounds":              float64(p.roundsMade),
		"PreprocessingTime":   p.InitialPreprocessingTime,
		"MaintainenceTime":    p.MaintainenceTime,
		"ClientStorageMB":     p.LocalStorageSizeTrimmed() / 1024 / 1024,
		"DBSizeInBytesMB":     dbBytes / 1024 / 1024,
		"CommCostPerBatchKB":  float64(p.CommCostPerBatchOnline()) / 1024,
		"DownloadedDBs":       0,
	}
	for k, v := range p.PreprocMetrics() {
		m[k] = v
	}
	return m
}

// PrintInfo formats the batch PIR metrics as a string metadata map for main.go.
func (p *SimpleBatchPianoPIR) PrintInfo() map[string]string {
	m := p.GetMetrics()
	metadata := make(map[string]string, len(m)+12)
	for k, v := range m {
		metadata[k] = fmt.Sprintf("%v", v)
	}
	metadata["FailureProbLog2"] = fmt.Sprintf("%d", p.config.FailureProbLog2)
	metadata["ClientStoragePaddedMB"] = fmt.Sprintf("%v", p.LocalStorageSize()/1024/1024)
	if p.download {
		metadata["DownloadedDB"] = "true"
		return metadata
	}
	metadata["TotalByteSent"] = fmt.Sprintf("%d", uint64(m["TotalByteSent"]))
	metadata["TotalByteSentPadded"] = fmt.Sprintf("%d", uint64(m["TotalByteSentPadded"]))
	metadata["BatchRequestedLookups"] = fmt.Sprintf("%d", p.requestedLookups)
	metadata["BatchDroppedLookups"] = fmt.Sprintf("%d", p.droppedLookups)
	metadata["BatchCount"] = fmt.Sprintf("%d", p.batches)
	metadata["BatchObservedMaxLoadSum"] = fmt.Sprintf("%d", p.observedMaxLoadSum)
	metadata["BatchQueriesPerPartitionSum"] = fmt.Sprintf("%d", p.queryNumToMakeSum)
	return metadata
}

func rawDBBytes(rawDB [][]uint64) uint64 {
	var n uint64
	for _, e := range rawDB {
		n += uint64(len(e)) * 8
	}
	return n
}

func netTime(bytes, rounds uint64, mbps, rttSec float64) float64 {
	return float64(bytes)*8/(mbps*1e6) + float64(rounds)*rttSec
}
