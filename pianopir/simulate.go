package pianopir

import (
	"fmt"
	"math/rand"
	"slices"
	"time"
)

// Simulate turns on simulated PIR. A simulated client never builds its hint tables
// and a simulated server never XORs DB rows: a lookup returns the row itself.
// Batch partitioning, dropping, dummy queries, local cache, per-chunk query budgets
// (so re-preprocessing happens at the same points), rounds, and byte accounting all
// run identically to real PIR. Only server timings are replaced with -1 by main.go.
var Simulate = false

type simClient struct {
	rng            *rand.Rand
	trimmedStorage float64 // cached expectedTrimmedStorage, -1 until computed (jagged DBs)
}

func newSimClient() *simClient {
	return &simClient{rng: rand.New(rand.NewSource(time.Now().UnixNano())), trimmedStorage: -1}
}

func (c *PianoPIRClient) simInitialization() {
	c.FinishedQueryNum = 0
	c.QueryHistogram = resetUint64s(c.QueryHistogram, c.config.SetSize)
	c.localCache = make(map[uint64][]uint64)
}

func (c *PianoPIRClient) simQuery(idx uint64, server *PianoPIRServer, realQuery bool) ([]uint64, error) {
	ret := make([]uint64, c.config.MaxDBEntrySize)
	if !realQuery {
		c.simCharge(server)
		return ret, nil
	}
	if idx >= c.config.DBSize {
		return ret, fmt.Errorf("idx %v is out of range", idx)
	}
	if v, ok := c.localCache[idx]; ok {
		// Always charge a dummy query on cache hits so repeats remain invisible.
		c.simCharge(server)
		return v, nil
	}
	if c.FinishedQueryNum >= c.MaxQueryNum {
		return ret, fmt.Errorf("exceed the maximum number of queries")
	}
	chunkId := idx / c.config.ChunkSize
	if c.QueryHistogram[chunkId] >= c.maxQueryPerChunk {
		return ret, fmt.Errorf("too many queries in chunk %v (limit %d)", chunkId, c.maxQueryPerChunk)
	}

	c.simCharge(server)
	copy(ret, server.row(idx))

	c.FinishedQueryNum++
	c.QueryHistogram[chunkId]++
	c.localCache[idx] = ret
	return ret, nil
}

func (c *PianoPIRClient) simCharge(server *PianoPIRServer) {
	if server.config.FixedWidth {
		server.chargeQuery(int(server.config.SetSize), int(server.config.MaxDBEntrySize))
		return
	}
	offsets := make([]uint32, c.config.SetSize)
	for i := range offsets {
		offsets[i] = uint32(c.sim.rng.Uint64() & (c.config.ChunkSize - 1))
	}
	server.simPrivateQuery(offsets)
}

// simPrivateQuery charges the bytes PrivateQuery would for a jagged DB, without XORing.
func (s *PianoPIRServer) simPrivateQuery(offsets []uint32) {
	maxLen := 0
	for i := uint64(0); i < s.config.SetSize; i++ {
		idx := uint64(offsets[i]) + i*s.config.ChunkSize
		if idx >= s.config.DBSize || idx >= uint64(len(s.rawDB)) {
			continue
		}
		if n := len(s.rawDB[idx]); n > maxLen {
			maxLen = n
		}
	}
	s.chargeQuery(len(offsets), maxLen)
}

// expectedTrimmedStorage computes the expected LocalStorageSizeTrimmed for a client
// preprocessed over a variable-length DB from the row lengths alone.
func (c *PianoPIRClient) expectedTrimmedStorage(rawDB [][]uint64) float64 {
	setSize := int(c.config.SetSize)
	chunkSize := int(c.config.ChunkSize)

	chunks := make([][]int, setSize)
	distinct := map[int]struct{}{0: {}}
	for ch := 0; ch < setSize; ch++ {
		lens := make([]int, chunkSize)
		for o := 0; o < chunkSize; o++ {
			if r := ch*chunkSize + o; r < len(rawDB) {
				lens[o] = trimmedWords(rawDB[r])
			}
			distinct[lens[o]] = struct{}{}
		}
		slices.Sort(lens)
		chunks[ch] = lens
	}
	u := make([]int, 0, len(distinct))
	for v := range distinct {
		u = append(u, v)
	}
	slices.Sort(u)

	primary := 0.0
	backup := make([]float64, setSize)
	pos := make([]int, setSize)
	F := make([]float64, setSize)
	pre := make([]float64, setSize+1)
	suf := make([]float64, setSize+1)
	for k := 1; k < len(u); k++ {
		prev, width := u[k-1], float64(u[k]-u[k-1])
		for ch := 0; ch < setSize; ch++ {
			for pos[ch] < chunkSize && chunks[ch][pos[ch]] <= prev {
				pos[ch]++
			}
			F[ch] = float64(pos[ch]) / float64(chunkSize)
		}
		pre[0], suf[setSize] = 1, 1
		for ch := 0; ch < setSize; ch++ {
			pre[ch+1] = pre[ch] * F[ch]
		}
		for ch := setSize - 1; ch >= 0; ch-- {
			suf[ch] = suf[ch+1] * F[ch]
		}
		primary += width * (1 - pre[setSize])
		for ch := 0; ch < setSize; ch++ {
			backup[ch] += width * (1 - pre[ch]*suf[ch+1])
		}
	}

	words := float64(c.primaryHintNum) * primary
	for ch := 0; ch < setSize; ch++ {
		sum := 0
		for _, l := range chunks[ch] {
			sum += l
		}
		mean := float64(sum) / float64(chunkSize)
		words += float64(c.maxQueryPerChunk) * (backup[ch] + mean)
	}

	totalBackupHintNum := c.config.SetSize * c.maxQueryPerChunk
	tags := 2*c.primaryHintNum*8 + 2*totalBackupHintNum*8
	stored := c.primaryHintNum + 2*totalBackupHintNum
	return float64(tags) + words*8 + float64(stored*ResponseLengthHeaderBytes)
}
