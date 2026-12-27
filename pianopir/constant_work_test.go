package pianopir

import "testing"

func TestDropModeAndDummyRow(t *testing.T) {
	defer func(s bool) { Simulate = s }(Simulate)
	Simulate = true
	const dbSize, words, batch = uint64(8192), uint64(4), uint64(16)
	rawDB := make([][]uint64, dbSize)
	for i := uint64(0); i < dbSize; i++ {
		rawDB[i] = []uint64{i + 1, i + 2, i + 3, i + 4}
	}
	pir := NewSimpleBatchPianoPIR(dbSize, words, words*8, batch, rawDB, 20, 1)
	pir.Preprocessing()

	// Find 6 rows landing in partition 0 (drop cap is max(16/8, 1) = 2 per partition).
	var part0 []uint64
	for r := uint64(0); r < dbSize && len(part0) < 6; r++ {
		if pir.PartitionOf(r) == 0 {
			part0 = append(part0, r)
		}
	}
	res, err := pir.Query(part0)
	if err != nil {
		t.Fatalf("drop mode should drop overloaded rows, got err: %v", err)
	}
	capPerPart := pir.PartitionCap(len(part0))
	dropped := 0
	for i, r := range part0 {
		if len(res[i]) == 1 && res[i][0] == 0 {
			dropped++
			continue
		}
		if res[i][0] != r+1 {
			t.Fatalf("row %d: got %v, want %d", r, res[i], r+1)
		}
	}
	if wantDrop := len(part0) - capPerPart; dropped != wantDrop {
		t.Fatalf("dropped %d rows, want %d", dropped, wantDrop)
	}

	// DummyRow padding slots must not steal real partition slots.
	dropBatch := append([]uint64{part0[0], part0[1]}, DummyRow, DummyRow)
	res, err = pir.Query(dropBatch)
	if err != nil {
		t.Fatalf("drop mode with DummyRow failed: %v", err)
	}
	if res[0][0] != part0[0]+1 || res[1][0] != part0[1]+1 {
		t.Fatalf("real rows corrupted alongside DummyRow")
	}
	if len(res[2]) != 1 || res[2][0] != 0 || len(res[3]) != 1 || res[3][0] != 0 {
		t.Fatalf("DummyRow should return 1-word zero response")
	}
}
