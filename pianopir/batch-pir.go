package pianopir

import (
	"fmt"
	"log"
	"math"
	"math/rand"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sirupsen/logrus"
)

//"encoding/binary"

const (
	RealQueryPerPartition = 2
	QueryPerPartition     = 2
	DefaultValue          = 0xdeadbeef
	ThreadNum             = 30
)

type SimpleBatchPianoPIRConfig struct {
	DBEntryByteNum  uint64 // the number of bytes in a DB entry
	MaxDBEntrySize  uint64 // the number of uint64 in a DB entry
	DBSize          uint64
	BatchSize       uint64
	PartitionNum    uint64
	PartitionSize   uint64
	ThreadNum       uint64
	FailureProbLog2 uint64
	BatchNumNeeded  uint64
}

// it's a simple batch PIR client
// it does not guarantee to output all the queries
// the strategy is simple
// 1. divide the DB into BatchSize / K partitions
// 2. for each partition, create a sub PIR class
// 3a. For each batch of queries, it will first arrange the queries into the partitions.
//     Each partition will have at most K queries (first come first serve).
// 3b. For each partition, it makes at most K queries to the sub PIR class
// 4. It will output the queries in the order of the partitions

type SimpleBatchPianoPIR struct {
	config *SimpleBatchPianoPIRConfig
	subPIR []*PianoPIR

	// the following are stats

	FinishedBatchNum        uint64
	QueriesMadeInPartition  uint64
	SupportBatchNum         uint64
	localStorage            uint64 // bytes
	commCostPerBatchOnline  uint64 // bytes
	commCostPerBatchOffline uint64 // bytes

	permutation              []uint64
	roundsMade               uint64
	InitialPreprocessingTime float64
	MaintainenceTime         float64
	TotalPreProcs            uint

	// Partition padding stats (constant_work.go): summed over Query calls.
	batches            uint64 // Query calls that reached the partitions
	requestedLookups   uint64 // rows asked for, duplicates included
	droppedLookups     uint64 // rows never sent (BatchModeDrop only)
	observedMaxLoadSum uint64 // the batch's largest real-row count in one partition
	queryNumToMakeSum  uint64 // queries actually sent to each partition

	// download is set when the whole DB is smaller than its Piano hints would be
	// (DownloadIfCheaper): the client keeps rawDB and answers lookups locally.
	download bool
	rawDB    [][]uint64
}

// DownloadIfCheaper makes NewSimpleBatchPianoPIR hand the client the plain DB
// whenever the Piano hints for it would take at least as much client storage as
// the DB itself. Decided from public sizes only, and a local lookup sends
// nothing, so it is trivially private. Off by default.
var DownloadIfCheaper = false

// partitionConfig is the PianoPIRConfig every partition of the batch gets.
func partitionConfig(PartitionSize, MaxDBEntrySize, DBEntryByteNum, FailureProbLog2 uint64) PianoPIRConfig {
	targetChunkSize := uint64(2 * math.Sqrt(float64(PartitionSize)))
	ChunkSize := uint64(1)
	for ChunkSize < targetChunkSize {
		ChunkSize *= 2
	}
	SetSize := uint64(math.Ceil(float64(PartitionSize) / float64(ChunkSize)))
	// round up to the next mulitple of 4
	SetSize = (SetSize + 3) / 4 * 4
	return PianoPIRConfig{
		DBEntryByteNum:  DBEntryByteNum,
		MaxDBEntrySize:  MaxDBEntrySize,
		DBSize:          PartitionSize,
		ChunkSize:       ChunkSize,
		SetSize:         SetSize,
		ThreadNum:       ThreadNum,
		FailureProbLog2: FailureProbLog2,
	}
}

func NewSimpleBatchPianoPIR(DBSize uint64, MaxDBEntrySize uint64, DBEntryByteNum uint64, BatchSize uint64,
	rawDB [][]uint64, FailureProbLog2 uint64, BatchNumNeeded uint64) *SimpleBatchPianoPIR {
	//DBEntrySize := DBEntryByteNum / 8
	//if len(rawDB) != int(DBSize*DBEntrySize) {
	//	log.Fatalf("BatchPIR: len(rawDB) = %v; want %v", len(rawDB), DBSize*DBEntrySize)
	//}

	// create the sub PIR classes
	PartitionNum := BatchSize / RealQueryPerPartition
	//PartitionSize := DBSize / PartitionNum and round up
	PartitionSize := (DBSize + PartitionNum - 1) / PartitionNum
	PartitionNum = (DBSize + PartitionSize - 1) / PartitionSize // drop partitions that would start past DBSize
	if maxQ := uint64(math.Sqrt(float64(PartitionSize)) * math.Log(float64(PartitionSize))); maxQ < 4*QueryPerPartition {
		log.Fatalf("BatchSize %d too large for DBSize %d: %d-row partitions allow only %d lookups between preprocessings",
			BatchSize, DBSize, PartitionSize, maxQ)
	}

	config := &SimpleBatchPianoPIRConfig{
		DBEntryByteNum:  DBEntryByteNum,
		MaxDBEntrySize:  MaxDBEntrySize,
		DBSize:          DBSize,
		BatchSize:       BatchSize,
		PartitionNum:    PartitionNum,
		PartitionSize:   PartitionSize,
		ThreadNum:       ThreadNum,
		FailureProbLog2: FailureProbLog2,
		BatchNumNeeded:  BatchNumNeeded,
	}

	if DownloadIfCheaper {
		sub := partitionConfig(PartitionSize, MaxDBEntrySize, DBEntryByteNum, FailureProbLog2)
		hintBytes := float64(PartitionNum) * hintStorageBytes(&sub)
		dbBytes := float64(rawDBBytes(rawDB)) // real (unpadded) size: variable-size entries are stored as they are
		if hintBytes >= dbBytes {
			logrus.Infof("BatchPIR: hints would take %.2f MB but the DB is only %.2f MB, the client downloads the DB instead",
				hintBytes/1024/1024, dbBytes/1024/1024)
			return &SimpleBatchPianoPIR{config: config, download: true, rawDB: rawDB,
				SupportBatchNum: math.MaxUint64 / 2} // never needs a refresh
		}
	}

	// --- START INSERTION: Zero-Copy Shuffle Logic ---
	logrus.Infof("Shuffling DB pointers to break spatial locality (Zero-Copy)...")
	seed := int64(12345)
	rng := rand.New(rand.NewSource(seed))

	// 1. Create permutation map
	permInts := rng.Perm(int(DBSize))
	permutation := make([]uint64, DBSize)

	// 2. Create shuffled VIEW of the DB (copies slice headers only, not data)
	shuffledDB := make([][]uint64, DBSize)

	for physicalIdx, logicalIdxInt := range permInts {
		logicalID := uint64(logicalIdxInt)

		// Store map for Query() function
		permutation[logicalID] = uint64(physicalIdx)

		// Point shuffled row to the EXISTING data row (no memory copy)
		shuffledDB[physicalIdx] = rawDB[logicalID]
	}
	// --- END INSERTION ---

	subPIR := make([]*PianoPIR, PartitionNum)

	for i := uint64(0); i < PartitionNum; i++ {
		start := i * PartitionSize
		end := min((i+1)*PartitionSize, DBSize)
		// print start and end
		//fmt.Printf("start: %v, end: %v\n", start, end)

		// assert that the rawDB is of the correct size
		if uint64(len(rawDB)) != DBSize {
			log.Fatalf("Piano PIR len(rawDB) = %v; want %v", len(rawDB), DBSize)
		}

		subConfig := partitionConfig(PartitionSize, MaxDBEntrySize, DBEntryByteNum, FailureProbLog2)

		// subPIR[i] = NewPianoPIR(&subConfig, rawDB[start:end])
		// subPIR[i] = NewPianoPIR(&subConfig, shuffledDB[start:end])
		subPIR[i] = NewPianoPIR(&subConfig, shuffledDB[start:end:end])
	}

	return &SimpleBatchPianoPIR{
		config:                 config,
		subPIR:                 subPIR,
		FinishedBatchNum:       0,
		QueriesMadeInPartition: 0,
		permutation:            permutation,
		roundsMade:             0,
	}
}

func netTime(bytes, rounds uint64, mbps, rttSec float64) float64 {
	return float64(bytes)*8/(mbps*1e6) + float64(rounds)*rttSec
}

func (p *SimpleBatchPianoPIR) PrintInfo() map[string]string {

	metadata := make(map[string]string)
	if p.download {
		dbBytes := float64(rawDBBytes(p.rawDB))
		fmt.Printf("BatchPIR (downloaded): DBSize: %v, DBEntryByteNum: %v, client storage = %v MB\n",
			p.config.DBSize, p.config.DBEntryByteNum, dbBytes/1024/1024)
		metadata["TotalByteSent"] = "0"
		metadata["TotalLANTime"] = "0"
		metadata["TotalWANTime"] = "0"
		metadata["DBSizeInBytesMB"] = fmt.Sprintf("%v", dbBytes/1024/1024)
		metadata["FailureProbLog2"] = fmt.Sprintf("%v", p.config.FailureProbLog2)
		metadata["ClientStorageMB"] = fmt.Sprintf("%v", dbBytes/1024/1024)
		metadata["ClientStoragePaddedMB"] = fmt.Sprintf("%v", float64(p.config.DBSize)*float64(p.config.DBEntryByteNum)/1024/1024)
		metadata["TotalByteSentPadded"] = "0"
		metadata["CommCostPerBatchKB"] = "0"
		metadata["PreprocessingTime"] = "0"
		metadata["MaintainenceTime"] = "0"
		metadata["DownloadedDB"] = "true"
		// the download is the one offline phase: the whole DB, once
		metadata["PreprocCount"] = "1"
		metadata["TotalPreProc"] = "1"
		metadata["PreprocPartitionCount"] = "0"
		metadata["PreprocBytes"] = fmt.Sprintf("%v", uint64(dbBytes))
		metadata["PreprocWANTime"] = fmt.Sprintf("%v", netTime(uint64(dbBytes), 1, 400, 0.05))
		metadata["PreprocLANTime"] = fmt.Sprintf("%v", netTime(uint64(dbBytes), 1, 1000, 0.005))
		return metadata
	}

	fmt.Printf("-----------BatchPIR config --------\n")

	DBSizeInBytes := 0
	totalByte := uint64(0)
	totalBytePadded := uint64(0)
	totalLANTime := float64(0)
	totalWANTime := float64(0)

	for i := uint64(0); i < p.config.PartitionNum; i++ {

		rawDB := p.subPIR[i].server.rawDB
		for _, v := range rawDB {
			DBSizeInBytes += len(v) * 8
		}
		totalByte += p.subPIR[i].server.RetrievalCount
		totalBytePadded += p.subPIR[i].server.RetrievalCountPadded

	}
	totalWANTime += netTime(totalByte, p.roundsMade, 400, 0.05)
	totalLANTime += netTime(totalByte, p.roundsMade, 1000, 0.005)
	paddedWANTime := netTime(totalBytePadded, p.roundsMade, 400, 0.05)
	paddedLANTime := netTime(totalBytePadded, p.roundsMade, 1000, 0.005)

	fmt.Printf("DB size in MB = %v\n", DBSizeInBytes/1024/1024)
	fmt.Printf("DBSize: %v, DBEntryByteNum: %v, BatchSize: %v, PartitionNum: %v, PartitionSize: %v, ThreadNum: %v,"+
		" FailureProbLog2: %v\n", DBSizeInBytes/8, p.config.DBEntryByteNum, p.config.BatchSize, p.config.PartitionNum,
		p.config.PartitionSize, p.config.ThreadNum, p.config.FailureProbLog2)
	maxQuery := p.subPIR[0].client.MaxQueryNum / QueryPerPartition
	fmt.Printf("max query num = %v\n", maxQuery)
	fmt.Printf("max query per chunk = %v\n", p.subPIR[0].client.maxQueryPerChunk)
	fmt.Printf("total storage = %v MB (padded to the largest entry: %v MB)\n", p.LocalStorageSizeTrimmed()/1024/1024, p.LocalStorageSize()/1024/1024)
	fmt.Printf("comm cost per batch = %v KB\n", p.CommCostPerBatchOnline()/1024)
	fmt.Printf("amortized preprocessing comm cost = %v KB\n", float64(DBSizeInBytes)/float64(maxQuery)/1024)
	fmt.Printf("total amortized comm cost = %v KB\n", float64(DBSizeInBytes)/float64(maxQuery)/1024+float64(p.CommCostPerBatchOnline())/1024)
	fmt.Printf("total bytes sent = %v (padded to the largest entry: %v)\n", totalByte, totalBytePadded)
	fmt.Printf("total LAN and WAN time = %v   %v\n", totalLANTime, totalWANTime)
	fmt.Printf("-----------------------------\n")

	PIR := p.subPIR[0]
	fmt.Printf("-----------PIR config --------\n")
	fmt.Printf("DBSize: %v, DBEntryByteNum: %v, DBEntrySize: %v, ChunkSize: %v, SetSize: %v, ThreadNum: %v, FailureProbLog2: %v\n", PIR.config.DBSize, PIR.config.DBEntryByteNum, PIR.config.MaxDBEntrySize, PIR.config.ChunkSize, PIR.config.SetSize, PIR.config.ThreadNum, PIR.config.FailureProbLog2)
	fmt.Printf("-----------------------------\n")

	metadata["TotalByteSent"] = fmt.Sprintf("%d", totalByte)
	metadata["TotalLANTime"] = fmt.Sprintf("%v", totalLANTime)
	metadata["TotalWANTime"] = fmt.Sprintf("%v", totalWANTime)
	metadata["DBSizeInBytesMB"] = fmt.Sprintf("%v", DBSizeInBytes/1024/1024)
	metadata["FailureProbLog2"] = fmt.Sprintf("%v", PIR.config.FailureProbLog2)
	// ClientStorageMB / TotalByteSent / Total*Time drop the zero padding of entries shorter than the largest one
	// (see LocalStorageSizeTrimmed and PrivateQuery). The *Padded keys are the old numbers, which charged every
	// hint and every response the size of the largest entry.
	metadata["ClientStorageMB"] = fmt.Sprintf("%v", p.LocalStorageSizeTrimmed()/1024/1024)
	metadata["ClientStoragePaddedMB"] = fmt.Sprintf("%v", p.LocalStorageSize()/1024/1024)
	metadata["TotalByteSentPadded"] = fmt.Sprintf("%d", totalBytePadded)
	metadata["TotalLANTimePadded"] = fmt.Sprintf("%v", paddedLANTime)
	metadata["TotalWANTimePadded"] = fmt.Sprintf("%v", paddedWANTime)
	metadata["CommCostPerBatchKB"] = fmt.Sprintf("%v", p.CommCostPerBatchOnline()/1024)
	metadata["PIRBatchMode"] = BatchMode
	metadata["BatchRequestedLookups"] = fmt.Sprintf("%d", p.requestedLookups)
	metadata["BatchDroppedLookups"] = fmt.Sprintf("%d", p.droppedLookups)
	metadata["BatchCount"] = fmt.Sprintf("%d", p.batches)
	metadata["BatchObservedMaxLoadSum"] = fmt.Sprintf("%d", p.observedMaxLoadSum)
	metadata["BatchQueriesPerPartitionSum"] = fmt.Sprintf("%d", p.queryNumToMakeSum)
	metadata["PreprocessingTime"] = fmt.Sprintf("%v", p.InitialPreprocessingTime)
	metadata["MaintainenceTime"] = fmt.Sprintf("%v", p.MaintainenceTime)
	for k, v := range p.PreprocMetrics() {
		metadata[k] = fmt.Sprintf("%v", v)
	}

	return metadata
}

// PreprocMetrics is the offline-phase (hint refresh) traffic of the whole run, every refresh counted:
//
//	PreprocCount           full preprocessings of the batch PIR, the first one included (= TotalPreProc)
//	PreprocPartitionCount  partition offline phases, summed over partitions (PartitionNum per full preprocessing,
//	                       plus any single partition PianoPIR.Query refreshed on its own)
//	PreprocBytes           bytes the client streamed in all of them (Piano's offline phase downloads the partition)
//	PreprocWANTime / PreprocLANTime   that traffic on the same network model as TotalWANTime / TotalLANTime, one
//	                       round trip per offline phase (full preprocessings + extra single-partition refreshes)
//
// None of this is in TotalByteSent / TotalWANTime / TotalLANTime, which are the online phase only.
func (p *SimpleBatchPianoPIR) PreprocMetrics() map[string]float64 {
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

func (p *SimpleBatchPianoPIR) RecordStats() {
	if p.download {
		p.localStorage = uint64(p.LocalStorageSize())
		return
	}
	p.localStorage = uint64(p.LocalStorageSize())                 // bytes
	p.commCostPerBatchOnline = uint64(p.CommCostPerBatchOnline()) // bytes
	p.SupportBatchNum = p.subPIR[0].client.MaxQueryNum / QueryPerPartition
	DBSizeInBytes := float64(p.config.DBSize) * float64(p.config.DBEntryByteNum)
	p.commCostPerBatchOffline = uint64(float64(DBSizeInBytes) / float64(p.SupportBatchNum)) // bytes
}

func (p *SimpleBatchPianoPIR) Preprocessing() time.Duration {
	// p.PrintInfo()

	// now we do the preprocessing
	// we need to clock the time

	// we now use p.config.ThreadNum threads to do the preprocessing
	p.FinishedBatchNum = 0
	p.QueriesMadeInPartition = 0
	if p.download { // the download is the offline phase; nothing to compute
		p.TotalPreProcs = max(p.TotalPreProcs, 1)
		return 0
	}
	startTime := time.Now()

	var wg sync.WaitGroup
	wg.Add(int(p.config.ThreadNum))

	// Threads claim partitions off a shared counter rather than taking a fixed
	// block each. Stops the last thread carrying a short block on its own, and
	// stops PartitionNum < ThreadNum (idPIR: 12 vs 16) leaving workers idle.
	var nextPartition atomic.Uint64

	for tid := uint64(0); tid < p.config.ThreadNum; tid++ {
		go func(tid uint64) {
			defer wg.Done()
			for {
				i := nextPartition.Add(1) - 1
				if i >= p.config.PartitionNum {
					return
				}
				//log.Printf("Thread %v preprocessing partition %v\n", tid, i)
				p.subPIR[i].Preprocessing()
			}
		}(tid)
	}

	wg.Wait()

	endTime := time.Now()
	prepTime := endTime.Sub(startTime).Seconds()
	if p.TotalPreProcs >= 1 {
		p.MaintainenceTime += prepTime
		p.TotalPreProcs += 1
	} else {
		p.InitialPreprocessingTime = prepTime
		p.TotalPreProcs = 1
	}
	logrus.Debugf("Preprocessing time = %v\n", endTime.Sub(startTime))

	p.RecordStats()

	return endTime.Sub(startTime)
}

func (p *SimpleBatchPianoPIR) DummyPreprocessing() {
	p.PrintInfo()
	if p.download {
		return
	}
	// directly initialize all subPIR
	for i := uint64(0); i < p.config.PartitionNum; i++ {
		p.subPIR[i].DummyPreprocessing()
	}

	log.Printf("Skipping Prep")
	p.RecordStats()
}

/// TODO: optimize for multiple batch

func (p *SimpleBatchPianoPIR) Query(idx []uint64) ([][]uint64, error) {
	if p.download {
		ret := make([][]uint64, len(idx))
		for i, row := range idx {
			if row == DummyRow {
				ret[i] = make([]uint64, 1)
				continue
			}
			if row >= p.config.DBSize {
				return nil, fmt.Errorf("BatchPIR index %d is outside database of size %d", row, p.config.DBSize)
			}
			ret[i] = make([]uint64, p.config.MaxDBEntrySize) // padded like a PIR answer
			copy(ret[i], p.rawDB[row])
		}
		return ret, nil
	}

	// For tracking WAN/LAN times
	p.roundsMade++

	// --- START INSERTION: Translate Logical -> Physical IDs ---
	shuffledIdx := make([]uint64, len(idx))
	for i, logicalID := range idx {
		if logicalID == DummyRow {
			shuffledIdx[i] = DummyRow
		} else if logicalID < uint64(len(p.permutation)) {
			shuffledIdx[i] = p.permutation[logicalID]
		} else {
			shuffledIdx[i] = 0
			logrus.Warnf("Failed to find shuffled index for logical ID %d.", logicalID)
		}
	}
	idx = shuffledIdx // Replace input with shuffled indices
	// --- END INSERTION ---

	// first identify in average how many queries in each partition we need to make

	// Get average num ber partition and ALWAYS ROUND UP!
	// queryNumToMake := (len(idx) + int(p.config.PartitionNum) - 1) / int(p.config.PartitionNum)

	// first arrange the queries into the partitions. In the constant-work modes a row asked for twice is
	// queried once (the client knows its own duplicates; the per-partition count stays public), and DummyRow
	// padding slots count toward len(idx)/publicN without stealing real partition slots.
	partitionQueries := make([][]uint64, p.config.PartitionNum)
	var seen map[uint64]bool
	if ConstantWork() {
		seen = make(map[uint64]bool, len(idx))
	}
	for i := 0; i < len(idx); i++ {
		if idx[i] == DummyRow {
			continue
		}
		if seen != nil {
			if seen[idx[i]] {
				continue
			}
			seen[idx[i]] = true
		}
		partitionIdx := idx[i] / p.config.PartitionSize
		partitionQueries[partitionIdx] = append(partitionQueries[partitionIdx], idx[i])
	}

	maxLen := 0
	for i := range partitionQueries {
		if len(partitionQueries[i]) > maxLen {
			maxLen = len(partitionQueries[i])
		}
	}
	// How many queries each partition gets (constant_work.go):
	//   max    the observed maximum load: nothing is dropped, but the count depends on the rows
	//   bound  a public bound on the maximum load (overflow probability <= 2^-ConstantWorkFailureBits): any rare
	//          tail row past the bound is dropped (1-word zero response) rather than aborting
	//   drop   PACMANN's partial batch retrieval: a public cap of n/P; rows past it are never sent and come back
	//          as a 1-word zero response (callers treat that as a dropped lookup)
	queryNumToMake := maxLen
	publicN := max(len(idx), int(p.config.BatchSize))
	switch BatchMode {
	case BatchModeBound:
		queryNumToMake = constantWorkPartitionQueries(publicN, p.config.PartitionNum, ConstantWorkFailureBits)
	case BatchModeDrop:
		queryNumToMake = max(publicN/int(p.config.PartitionNum), 1)
	}
	for i := range partitionQueries {
		if over := len(partitionQueries[i]) - queryNumToMake; over > 0 {
			p.droppedLookups += uint64(over)
		}
	}
	p.requestedLookups += uint64(len(idx))
	p.observedMaxLoadSum += uint64(maxLen)
	p.queryNumToMakeSum += uint64(queryNumToMake)
	p.batches++

	//fmt.Println("partitionQueries: ", partitionQueries)

	// --- DEBUG START: Analyze Batch Distribution ---
	for i := uint64(0); i < p.config.PartitionNum; i++ {
		if len(partitionQueries[i]) == 0 {
			continue
		}

		// Access the subPIR's config to get ChunkSize
		chunkSize := p.subPIR[i].Config().ChunkSize
		limit := p.subPIR[i].client.maxQueryPerChunk

		// Count how many queries in THIS BATCH map to specific chunks
		chunkCounts := make(map[uint64]int)
		for _, globIdx := range partitionQueries[i] {
			if globIdx == DefaultValue {
				continue
			}

			// Convert global index to partition-local index
			localIdx := globIdx - i*p.config.PartitionSize
			chunkID := localIdx / chunkSize
			chunkCounts[chunkID]++
		}

		// Report any hot chunks
		for cID, count := range chunkCounts {
			// Warning if a SINGLE batch uses more than 50% of the total lifetime budget for a chunk
			if uint64(count) > limit/2 {
				logrus.Warnf("⚠️ BIG QUERY all in the same Batch! Partition %d, Chunk %d", i, cID)
				logrus.Warnf("   Requests in this batch: %d", count)
				logrus.Warnf("   Max allowed per chunk (lifetime): %d", limit)
				logrus.Warnf("   You probably need to a bigger DB/smaller batch size...")

				if uint64(count) >= limit {
					logrus.Errorf("🚨 CRITICAL: Batch request count (%d) exceeds lifetime limit (%d)! This query will strictly fail.", count, limit)
				}
			}
		}
	}
	// --- DEBUG END ---

	// totalDataSent := uint64(0)

	// totalDataSent := uint64(0)

	// One slot per partition. A partition is claimed by exactly one thread, so
	// subPIR[i]'s client (hint table, QueryHistogram, localCache) and server
	// (rawDB, RetrievalCount) stay effectively single-threaded. Nothing here may
	// touch index != i.
	partResponses := make([][][]uint64, p.config.PartitionNum)
	failed := make([][]uint64, p.config.PartitionNum)

	var queryWg sync.WaitGroup
	queryWg.Add(int(p.config.ThreadNum))

	var nextQueryPartition atomic.Uint64

	for tid := uint64(0); tid < p.config.ThreadNum; tid++ {
		go func() {
			defer queryWg.Done()
			for {
				i := nextQueryPartition.Add(1) - 1
				if i >= p.config.PartitionNum {
					return
				}

				//start := i * p.config.PartitionSize
				//end := min((i+1)*p.config.PartitionSize, p.config.DBSize)

				// case 1: if there are not enough queries, just pad with random indices in the partition
				if len(partitionQueries[i]) < queryNumToMake {
					for j := len(partitionQueries[i]); j < queryNumToMake; j++ {
						partitionQueries[i] = append(partitionQueries[i], DefaultValue)
					}
				}

				partResponses[i] = make([][]uint64, queryNumToMake)

				// now we make queryNumToMake queries to the sub PIR
				for j := uint64(0); j < uint64(queryNumToMake); j++ {
					// The size of the individual indexes for this one.
					// totalDataSent += p.subPIR[i].config.SetSize
					if partitionQueries[i][j] == DefaultValue {
						_, _ = p.subPIR[i].Query(0, false) // just make a dummy query for the padded queries
					} else {
						query, err := p.subPIR[i].Query(partitionQueries[i][j]-i*p.config.PartitionSize, true)
						if err != nil {
							logrus.Errorf("Not enough hints? SupportBatchnum %d, finBatchNum, %d, ", p.SupportBatchNum, p.FinishedBatchNum)

							logrus.Errorf("the queries to this sub pir is: %v, the offset is %v\n", partitionQueries[i], partitionQueries[i][j]-i*p.config.PartitionSize)
							logrus.Tracef("All the queries are %v\n", partitionQueries)
							logrus.Errorf("SimpleBatchPianoPIR.Query: subPIR[%v].Query(%v) failed: %v\n", i, partitionQueries[i][j], err)

							// Can NOT call p.Preprocessing() here: it resets every
							// partition's hints while other threads are mid-query.
							// Defer to the serial retry pass below.
							failed[i] = append(failed[i], j)
							continue
						}
						partResponses[i][j] = query
					}
				}
			}
		}()
	}

	queryWg.Wait()

	// If any partition ran short of hints, redo the preprocessing once with
	// nothing else running, then retry only the queries that failed.
	needPreprocessing := false
	for i := range failed {
		if len(failed[i]) > 0 {
			needPreprocessing = true
			break
		}
	}
	if needPreprocessing {
		fmt.Printf("Redo preprocessing. Made %v batches (%v queries in a partition), redo the preprocessing\n", p.FinishedBatchNum, p.QueriesMadeInPartition)
		p.Preprocessing()

		for i := uint64(0); i < p.config.PartitionNum; i++ {
			for _, j := range failed[i] {
				query, err := p.subPIR[i].Query(partitionQueries[i][j]-i*p.config.PartitionSize, true)
				if err != nil {
					logrus.Errorf("Still did not work.... %v", err)
					return nil, err
				}
				partResponses[i][j] = query
			}
		}
	}

	// we make a map from index to their responses
	responses := make(map[uint64][]uint64)
	for i := uint64(0); i < p.config.PartitionNum; i++ {
		for j := uint64(0); j < uint64(queryNumToMake); j++ {
			if partitionQueries[i][j] != DefaultValue {
				responses[partitionQueries[i][j]] = partResponses[i][j]
			}
		}
	}

	// print all the indices in responses
	//for k, v := range responses {
	//	fmt.Printf("responses[%v] = %v\n", k, v[0])
	//	}

	// now we output the responses in the order of the queries
	ret := make([][]uint64, len(idx))
	for i := 0; i < len(idx); i++ {
		if response, ok := responses[idx[i]]; ok {
			ret[i] = response
		} else {
			// otherwise just make a zero response
			ret[i] = make([]uint64, 1)
			for j := uint64(0); j < 1; j++ {
				ret[i][j] = 0
			}
		}
	}

	// now test if the subPIR has reached the max query num, redo the preprocessing
	// -2 means we want to do the preprocessing before the last query
	if p.QueriesMadeInPartition >= p.subPIR[0].client.MaxQueryNum-2 { //TODO: We need this for the tree method.... but I shouldn't need it?
		logrus.Errorf("Max query was hit while running? MaxQueryNum %d, QueriesMade %d, SupportBatchnum %d, finBatchNum, %d, QueryHistogram: %v", p.subPIR[0].client.MaxQueryNum-2, p.QueriesMadeInPartition, p.SupportBatchNum, p.FinishedBatchNum, p.subPIR[0].client.QueryHistogram)
		fmt.Printf("Redo preprocessing. Made %v batches (%v queries in a partition), redo the preprocessing\n", p.FinishedBatchNum, p.QueriesMadeInPartition)
		p.Preprocessing()
	} else {
		if ConstantWork() {
			p.FinishedBatchNum += uint64(publicN / int(p.config.BatchSize))
		} else {
			p.FinishedBatchNum += uint64(len(idx) / int(p.config.BatchSize))
		}
		p.QueriesMadeInPartition += uint64(queryNumToMake)
	}

	//p.FinishedBatchNum += uint64(len(idx) / int(p.config.BatchSize))
	//p.QueriesMadeInPartition += uint64(queryNumToMake)

	return ret, nil
}

// Downloaded reports whether the client holds the plain DB instead of hints.
func (p *SimpleBatchPianoPIR) Downloaded() bool { return p.download }

// PartitionOf returns the partition index that holds logicalID under this PIR's public permutation.
// Purely local to the client (leaks nothing to the server).
func (p *SimpleBatchPianoPIR) PartitionOf(logicalID uint64) uint64 {
	if p.download || p.config.PartitionNum <= 1 {
		return 0
	}
	phys := logicalID
	if logicalID < uint64(len(p.permutation)) {
		phys = p.permutation[logicalID]
	}
	return phys / p.config.PartitionSize
}

// PartitionCap returns the public per-partition query cap for a batch of queryCount rows in the current
// BatchMode, or 0 in BatchModeMax (no fixed cap).
func (p *SimpleBatchPianoPIR) PartitionCap(queryCount int) int {
	if p.download || p.config.PartitionNum == 0 {
		return 0
	}
	publicN := max(queryCount, int(p.config.BatchSize))
	switch BatchMode {
	case BatchModeBound:
		return constantWorkPartitionQueries(publicN, p.config.PartitionNum, ConstantWorkFailureBits)
	case BatchModeDrop:
		return max(publicN/int(p.config.PartitionNum), 1)
	default:
		return 0
	}
}

func (p *SimpleBatchPianoPIR) LocalStorageSize() float64 {
	if p.download {
		return float64(p.config.DBSize) * float64(p.config.DBEntryByteNum)
	}
	ret := float64(0)
	for i := uint64(0); i < p.config.PartitionNum; i++ {
		ret += p.subPIR[i].LocalStorageSize()
	}
	return ret
}

func (p *SimpleBatchPianoPIR) CommCostPerBatchOnline() uint64 {
	ret := float64(0)
	for i := range p.subPIR { // none when the DB was downloaded
		ret += p.subPIR[i].CommCostPerQuery() * float64(QueryPerPartition)
	}
	return uint64(ret)
}

func (p *SimpleBatchPianoPIR) CommCostPerBatchOffline() uint64 {
	return p.commCostPerBatchOffline
}

func (p *SimpleBatchPianoPIR) Config() *SimpleBatchPianoPIRConfig {
	return p.config
}

// LocalStorageSizeTrimmed is the client hint size with each stored entry charged its real (unpadded) length.
func (p *SimpleBatchPianoPIR) LocalStorageSizeTrimmed() float64 {
	if p.download {
		return float64(rawDBBytes(p.rawDB))
	}
	ret := float64(0)
	for i := uint64(0); i < p.config.PartitionNum; i++ {
		ret += p.subPIR[i].LocalStorageSizeTrimmed()
	}
	return ret
}

// rawDBBytes is the stored size of a DB whose entries may have different lengths.
func rawDBBytes(rawDB [][]uint64) uint64 {
	var n uint64
	for _, e := range rawDB {
		n += uint64(len(e)) * 8
	}
	return n
}
