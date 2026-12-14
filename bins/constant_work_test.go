package bins

import (
	"fmt"
	"testing"

	"github.com/dkblackley/bins-go/pianopir"
)

func TestSelectBinIndicesPowerOfTwoChoicesAndCap(t *testing.T) {
	defer func(m string, s bool) { pianopir.BatchMode = m; pianopir.Simulate = s }(pianopir.BatchMode, pianopir.Simulate)
	pianopir.Simulate = true
	pianopir.BatchMode = pianopir.BatchModeDrop

	const nBins, batch = 10000, 14
	rawDB := make([][]uint64, nBins)
	for i := range rawDB {
		rawDB[i] = []uint64{uint64(i + 1), uint64(i + 2)}
	}
	pir := pianopir.NewSimpleBatchPianoPIR(nBins, 2, 16, batch, rawDB, 20, 1)
	pir.Preprocessing()

	// 20 unique terms (> BatchSize=14) plus repeats must be deduplicated and capped at BatchSize=14.
	terms := make([]string, 0, 25)
	for i := 0; i < 20; i++ {
		terms = append(terms, fmt.Sprintf("term_%d", i))
	}
	terms = append(terms, "term_0", "term_1", "term_2")
	got := selectBinIndices(terms, 1, nBins, pir)
	if len(got) != batch {
		t.Fatalf("len(got) = %d; want public cap %d", len(got), batch)
	}

	// Compare 2-choice (dChoice=1) against single-choice (dChoice=0) over 200 synthetic 10-term queries:
	// Power-of-Two-Choices should drop far fewer lookups under cap = 2.
	pNum := int(pir.Config().PartitionNum)
	capPer := pir.PartitionCap(batch)
	drops1, drops2 := 0, 0
	for q := 0; q < 200; q++ {
		qTerms := make([]string, 10)
		for i := range qTerms {
			qTerms[i] = fmt.Sprintf("q%d_w%d", q, i)
		}
		countDrops := func(idxs []uint64) int {
			occ := make([]int, pNum)
			d := 0
			for _, b := range idxs {
				p := int(pir.PartitionOf(b))
				occ[p]++
				if occ[p] > capPer {
					d++
				}
			}
			return d
		}
		drops1 += countDrops(selectBinIndices(qTerms, 0, nBins, pir))
		drops2 += countDrops(selectBinIndices(qTerms, 1, nBins, pir))
	}
	if drops2 >= drops1/2 {
		t.Fatalf("expected 2-choice drops (%d) to be less than half of 1-choice drops (%d)", drops2, drops1)
	}
	t.Logf("Stage1 10-term drops over 200 queries: 1-choice=%d, 2-choice=%d", drops1, drops2)
}

func TestPackStage2RoundEliminatesTopDrops(t *testing.T) {
	defer func(m string, s bool) { pianopir.BatchMode = m; pianopir.Simulate = s }(pianopir.BatchMode, pianopir.Simulate)
	pianopir.Simulate = true
	pianopir.BatchMode = pianopir.BatchModeDrop

	const nDocs, batch, rounds = 10000, 100, 3
	rawDB := make([][]uint64, nDocs)
	for i := range rawDB {
		rawDB[i] = []uint64{uint64(i + 1), uint64(i + 2)}
	}
	pir := pianopir.NewSimpleBatchPianoPIR(nDocs, 2, 16, batch, rawDB, 20, rounds)
	pir.Preprocessing()

	// 400 candidates across 3 rounds of batch=100 (total capacity 300, cap=2 per partition per round).
	candidates := make([]uint64, 400)
	for i := range candidates {
		candidates[i] = uint64(i)
	}
	capPer := pir.PartitionCap(batch)
	remaining := candidates
	got := make(map[uint64]bool)
	for r := 0; r < rounds; r++ {
		roundDocs, nextRem := packStage2Round(remaining, batch, capPer, pir)
		remaining = nextRem
		realCount := len(roundDocs)
		for len(roundDocs) < batch {
			roundDocs = append(roundDocs, pianopir.DummyRow)
		}
		res, err := pir.Query(roundDocs)
		if err != nil {
			t.Fatal(err)
		}
		for k := 0; k < realCount; k++ {
			if len(res[k]) <= 1 {
				t.Fatalf("round %d: packed real doc %d was unexpectedly dropped", r, roundDocs[k])
			}
			got[roundDocs[k]] = true
		}
	}
	// Every single one of the top 100 candidates should be retrieved (vs ~27% lost without packing).
	top100Hits := 0
	for i := uint64(0); i < 100; i++ {
		if got[i] {
			top100Hits++
		}
	}
	if top100Hits < 98 {
		t.Fatalf("top-100 hits = %d/100; expected >= 98 with 3-round greedy packing (total retrieved = %d)", top100Hits, len(got))
	}
	t.Logf("3-round greedy packing: top-100 hits=%d/100, total retrieved=%d/300", top100Hits, len(got))
}
