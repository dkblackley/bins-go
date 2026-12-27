package pianopir

import (
	"math/rand"
	"time"
)

// -noram mode for the client hint tables.
//
// The parity tables (primaryParity, backupParity) are the client's storage and, for bins,
// about as big as the database itself. With HintStore set they live outside the Go heap
// (diskstore puts them in an mmap'd file), and preprocessing fills them one block of rows
// at a time (preprocessBlocked) so the DB is read once per block instead of once per chunk.
//
// Because parities are XORs, build order does not change answers, byte counts, or padded storage.

// HintStore, if set, returns a rows x width table of zeros that is not on the Go heap. Set by main for -noram.
var HintStore func(name string, rows, width uint64) [][]uint64

// HintDiskMinBytes: a client whose parity tables are smaller than this keeps them on the heap
// even with HintStore set (small DBs gain nothing from disk).
var HintDiskMinBytes uint64 = 64 << 20

// HintBlockBytes is how much of a parity table preprocessBlocked works on at once, per partition.
var HintBlockBytes uint64 = 512 << 20

func parityBytes(config *PianoPIRConfig, primaryHintNum, maxQueryPerChunk uint64) uint64 {
	return (primaryHintNum + config.SetSize*maxQueryPerChunk) * config.MaxDBEntrySize * 8
}

func useDiskHints(config *PianoPIRConfig, primaryHintNum, maxQueryPerChunk uint64) bool {
	return HintStore != nil && !config.FixedWidth && parityBytes(config, primaryHintNum, maxQueryPerChunk) >= HintDiskMinBytes
}

func (c *PianoPIRClient) diskHints() bool {
	return useDiskHints(c.config, c.primaryHintNum, c.maxQueryPerChunk)
}

func allocSlabRows(rows, width uint64) [][]uint64 {
	t := make([][]uint64, rows)
	if rows == 0 || width == 0 {
		return t
	}
	slab := make([]uint64, rows*width)
	for i := uint64(0); i < rows; i++ {
		t[i] = slab[i*width : (i+1)*width : (i+1)*width]
	}
	return t
}

func newParityTable(config *PianoPIRConfig, primaryHintNum, maxQueryPerChunk uint64) [][]uint64 {
	if useDiskHints(config, primaryHintNum, maxQueryPerChunk) {
		return HintStore("hints_primary", primaryHintNum, config.MaxDBEntrySize)
	}
	return allocSlabRows(primaryHintNum, config.MaxDBEntrySize)
}

func (c *PianoPIRClient) resetPrimaryParity() [][]uint64 {
	if !c.diskHints() {
		return resetRows(c.primaryParity, c.primaryHintNum, c.config.MaxDBEntrySize)
	}
	if uint64(len(c.primaryParity)) != c.primaryHintNum {
		return HintStore("hints_primary", c.primaryHintNum, c.config.MaxDBEntrySize)
	}
	return c.primaryParity
}

func (c *PianoPIRClient) resetBackupParity(i uint64) [][]uint64 {
	m, w := c.maxQueryPerChunk, c.config.MaxDBEntrySize
	if !c.diskHints() {
		return resetRows(c.backupParity[i], m, w)
	}
	if uint64(len(c.backupParity[i])) != m {
		all := HintStore("hints_backup", c.config.SetSize*m, w)
		for k := uint64(0); k < c.config.SetSize; k++ {
			c.backupParity[k] = all[k*m : (k+1)*m : (k+1)*m]
		}
	}
	return c.backupParity[i]
}

// preprocessBlocked computes the same hint table as UpdatePreprocessing for every chunk,
// looping over blocks of hint rows on the outside and chunks on the inside.
func (c *PianoPIRClient) preprocessBlocked(rawDB [][]uint64) {
	cs, sets, m := c.config.ChunkSize, c.config.SetSize, c.maxQueryPerChunk
	block := max(HintBlockBytes/(max(c.config.MaxDBEntrySize, 1)*8), 1)

	for lo := uint64(0); lo < c.primaryHintNum; lo += block {
		hi := min(lo+block, c.primaryHintNum)
		for i := lo; i < hi; i++ {
			clear(c.primaryParity[i])
		}
		for chunkId := uint64(0); chunkId < sets; chunkId++ {
			chunk := rawDB[chunkId*cs : (chunkId+1)*cs]
			for i := lo; i < hi; i++ {
				offset := PRFEvalWithLongKeyAndTag(c.longKey, c.primaryShortTag[i], chunkId) & (cs - 1)
				xorWords(c.primaryParity[i], chunk[offset])
			}
		}
	}

	total := sets * m
	for lo := uint64(0); lo < total; lo += block {
		hi := min(lo+block, total)
		for f := lo; f < hi; f++ {
			clear(c.backupParity[f/m][f%m])
		}
		for chunkId := uint64(0); chunkId < sets; chunkId++ {
			chunk := rawDB[chunkId*cs : (chunkId+1)*cs]
			for f := lo; f < hi; f++ {
				g, j := f/m, f%m
				if g == chunkId {
					continue
				}
				offset := PRFEvalWithLongKeyAndTag(c.longKey, c.backupShortTag[g][j], chunkId) & (cs - 1)
				xorWords(c.backupParity[g][j], chunk[offset])
			}
		}
	}

	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	for chunkId := uint64(0); chunkId < sets; chunkId++ {
		for j := uint64(0); j < m; j++ {
			offset := rng.Uint64() & (cs - 1)
			c.replacementIdx[chunkId][j] = offset + chunkId*cs
			c.replacementVal[chunkId][j] = rawDB[chunkId*cs+offset]
		}
	}
}
