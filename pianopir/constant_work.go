package pianopir

import (
	"math"
	"sync"
)

// BatchMode is how SimpleBatchPianoPIR.Query sizes each partition's queries (main.go -pir-batch-mode; slurm PIR_BATCH_MODE,
// which adds _drop / _bound to the result folder names):
//   - BatchModeMax (the default, and every run before 2026-12-12): pad each partition to the batch's observed
//     maximum load. Nothing is lost, but that one number depends on the rows asked for, so the schedule is not
//     public.
//   - BatchModeDrop: PACMANN's partial batch retrieval (github.com/wuwuz/Pacmann
//     pianopir/batch-pir.go): a public cap of max(len(idx), BatchSize)/PartitionNum queries per partition; rows past
//     it are never sent and come back as a 1-word zero response. Public schedule, some lookups lost.
//   - BatchModeBound: pad each partition to constantWorkPartitionQueries(max(len(idx), BatchSize), PartitionNum),
//     a public bound on the maximum load whose overflow probability is at most 2^-ConstantWorkFailureBits. Any
//     rare tail row past the public bound is dropped (1-word zero response, counted in BatchDroppedLookups)
//     rather than aborting, so there is no abort side channel and long runs never crash on a 2^-16 tail draw.
//
// In drop and bound a lookup the client already has cached still sends a dummy query, so repeats are invisible
// too. Set it before the first query. pir-old (the tree) has its own copy of this switch (BatchDrop + ConstantWork).
var BatchMode = BatchModeMax

// DummyRow is a sentinel logical row ID representing a padding slot in a public-size batch. It counts toward
// len(idx) / publicN so the per-partition query count stays public, but is never placed into a partition (the
// partition pads itself with dummy queries instead), so padding never evicts a real lookup.
const DummyRow = uint64(math.MaxUint64)

const (
	BatchModeMax   = "max"
	BatchModeBound = "bound"
	BatchModeDrop  = "drop"
)

// ConstantWork reports whether the per-partition query count is public (bound or drop).
func ConstantWork() bool { return BatchMode == BatchModeBound || BatchMode == BatchModeDrop }

// ConstantWorkFailureBits is the bound's overflow probability, 2^-bits per batch.
const ConstantWorkFailureBits = uint64(16)

type constantWorkCapKey struct {
	queryCount   int
	partitionNum uint64
	failureBits  uint64
}

var constantWorkCapCache sync.Map

// constantWorkPartitionQueries is a public high-probability upper bound on the maximum occupancy when queryCount
// rows land uniformly at random in partitionNum partitions (the rows are shuffled by a public permutation, and
// the bins hash terms uniformly). It depends only on queryCount and partitionNum, never on the rows. The
// union-bound overflow probability is at most 2^-failureBits. Same computation as pir-old.
func constantWorkPartitionQueries(queryCount int, partitionNum, failureBits uint64) int {
	if queryCount <= 0 {
		return 0
	}
	if partitionNum <= 1 {
		return queryCount
	}
	key := constantWorkCapKey{queryCount, partitionNum, failureBits}
	if cached, ok := constantWorkCapCache.Load(key); ok {
		return cached.(int)
	}

	p := 1.0 / float64(partitionNum)
	probabilities := make([]float64, queryCount+1)
	probabilities[0] = math.Pow(1.0-p, float64(queryCount))
	for occupied := 1; occupied <= queryCount; occupied++ {
		probabilities[occupied] = probabilities[occupied-1] *
			float64(queryCount-occupied+1) / float64(occupied) * p / (1.0 - p)
	}
	targetTail := math.Ldexp(1.0, -int(failureBits)) / float64(partitionNum)
	tail := 0.0
	bound := queryCount
	for occupied := queryCount; occupied >= 0; occupied-- {
		tail += probabilities[occupied]
		if tail > targetTail {
			bound = min(occupied+1, queryCount)
			break
		}
	}
	constantWorkCapCache.Store(key, bound)
	return bound
}
