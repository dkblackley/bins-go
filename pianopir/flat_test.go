package pianopir

import (
	"math/rand"
	"testing"
)

func randomFlatDB(rows, words uint64, seed int64) []uint64 {
	rng := rand.New(rand.NewSource(seed))
	db := make([]uint64, rows*words)
	for i := range db {
		db[i] = rng.Uint64()
	}
	return db
}

func rowAt(p *SimpleBatchPianoPIR, part, j uint64) uint64 {
	target := part*p.Config().PartitionSize + j
	if p.permutation == nil {
		return target
	}
	for logical, phys := range p.permutation {
		if uint64(phys) == target {
			return uint64(logical)
		}
	}
	panic("row not found")
}

func TestFlatBatchHintStorageMatchesClients(t *testing.T) {
	defer func(c, q float64) { ChunkSizeFactor, QueryBudgetScale = c, q }(ChunkSizeFactor, QueryBudgetScale)
	for _, knobs := range [][2]float64{{2, 1}, {1, 1}, {0.5, 1}, {2, 0.25}, {1, 0.5}} {
		ChunkSizeFactor, QueryBudgetScale = knobs[0], knobs[1]
		for _, tc := range []struct{ rows, entry, batch uint64 }{
			{1000, 16, 8}, {5000, 24, 32}, {70000, 8, 128}, {123457, 64, 16},
		} {
			db := make([]uint64, tc.rows*tc.entry/8)
			pir := NewFlatBatchPianoPIR(tc.rows, tc.entry, tc.batch, db, 20)
			got := pir.LocalStorageSize()
			want := BatchHintStorageBytes(tc.rows, tc.entry, tc.batch, 20)
			if got != want {
				t.Fatalf("knobs %v rows %d entry %d batch %d: clients hold %v bytes, formula says %v",
					knobs, tc.rows, tc.entry, tc.batch, got, want)
			}
		}
	}
}

func TestFlatBatchPIRStorageKnobsCorrect(t *testing.T) {
	defer func(c, q float64) { ChunkSizeFactor, QueryBudgetScale = c, q }(ChunkSizeFactor, QueryBudgetScale)
	const rows, words, batch = 20000, 3, 16
	db := randomFlatDB(rows, words, 7)
	for _, knobs := range [][2]float64{{1, 1}, {0.5, 1}, {2, 0.25}, {1, 0.3}} {
		ChunkSizeFactor, QueryBudgetScale = knobs[0], knobs[1]
		pir := NewFlatBatchPianoPIR(rows, words*8, batch, db, 20)
		pir.SetNoDrop(true)
		pir.Preprocessing()
		rng := rand.New(rand.NewSource(1))
		for round := 0; round < 40; round++ {
			idx := make([]uint64, batch)
			for i := range idx {
				idx[i] = uint64(rng.Intn(rows))
			}
			resp, err := pir.Query(idx)
			if err != nil {
				t.Fatalf("knobs %v round %d: %v", knobs, round, err)
			}
			for i, row := range idx {
				for w := uint64(0); w < words; w++ {
					if resp[i][w] != db[row*words+w] {
						t.Fatalf("knobs %v round %d: row %d word %d wrong", knobs, round, row, w)
					}
				}
			}
		}
	}
}

func TestFlatBatchPIRDownloadIfCheaper(t *testing.T) {
	defer func(d bool) { DownloadIfCheaper = d }(DownloadIfCheaper)
	DownloadIfCheaper = true

	small := randomFlatDB(2000, 2, 3)
	pir := NewFlatBatchPianoPIR(2000, 16, 128, small, 20)
	if !pir.Downloaded() {
		t.Fatalf("a 2000-row DB in 64 partitions should be downloaded (hints %v B, DB %v B)",
			BatchHintStorageBytes(2000, 16, 128, 20), 2000*16)
	}
	pir.Preprocessing()
	if got := pir.LocalStorageSize(); got != 2000*16 {
		t.Fatalf("downloaded DB should cost exactly its size, got %v", got)
	}
	resp, err := pir.Query([]uint64{0, 1999, 7, 7})
	if err != nil {
		t.Fatal(err)
	}
	for i, row := range []uint64{0, 1999, 7, 7} {
		if resp[i][0] != small[row*2] || resp[i][1] != small[row*2+1] {
			t.Fatalf("row %d wrong", row)
		}
	}
	if m := pir.GetMetrics(); m["TotalByteSent"] != 0 || m["Rounds"] != 0 || m["DownloadedDBs"] != 1 {
		t.Fatalf("a downloaded DB sends nothing online, got %v", m)
	}
	if pm := pir.PreprocMetrics(); pm["PreprocBytes"] != 2000*16 || pm["PreprocCount"] != 1 {
		t.Fatalf("downloaded PreprocMetrics wrong: %v", pm)
	}

	big := make([]uint64, 400000)
	if NewFlatBatchPianoPIR(400000, 8, 4, big, 20).Downloaded() {
		t.Fatalf("a 400k-row DB in 2 partitions should keep PIR")
	}
}

func TestFlatPreprocMetricsCountsEveryRefresh(t *testing.T) {
	for _, sim := range []bool{false, true} {
		old := Simulate
		Simulate = sim
		const n, entry, batch = 4096, 32, 8
		raw := randomFlatDB(n, entry/8, 11)
		p := NewFlatBatchPianoPIR(n, entry, batch, raw, 20)
		p.Preprocessing()
		m := p.PreprocMetrics()
		if m["PreprocCount"] != 1 || m["PreprocBytes"] != n*entry || m["PreprocPartitionCount"] != float64(p.config.PartitionNum) {
			t.Fatalf("sim=%v after first preprocessing: %v", sim, m)
		}
		rng := rand.New(rand.NewSource(1))
		for q := 0; q < 2000; q++ {
			idx := make([]uint64, batch)
			for i := range idx {
				idx[i] = uint64(rng.Intn(n))
			}
			if _, err := p.Query(idx); err != nil {
				t.Fatalf("sim=%v query %d: %v", sim, q, err)
			}
		}
		m = p.PreprocMetrics()
		full := float64(p.TotalPreProcs)
		if full < 2 {
			t.Fatalf("sim=%v: expected refreshes in 2000 batches, got %v", sim, full)
		}
		if m["PreprocCount"] != full || m["PreprocBytes"] < full*n*entry ||
			m["PreprocPartitionCount"] < full*float64(p.config.PartitionNum) {
			t.Fatalf("sim=%v: metrics %v do not cover %v full refreshes", sim, m, full)
		}
		Simulate = old
	}
}

func TestSplitByPartitionLimit(t *testing.T) {
	defer func(d bool) { DownloadIfCheaper = d }(DownloadIfCheaper)
	DownloadIfCheaper = false
	const rows, words, batch = 648, 4, 32
	db := randomFlatDB(rows, words, 3)
	p := NewFlatBatchPianoPIR(rows, words*8, batch, db, 20)
	p.SetNoDrop(true)
	p.Preprocessing()
	idx := make([]uint64, 0, 256)
	seen := map[uint64]bool{}
	for part := uint64(0); part < 4; part++ {
		for j := uint64(0); j < p.Config().PartitionSize; j++ {
			r := rowAt(p, part, j)
			seen[r] = true
			idx = append(idx, r)
		}
	}
	for _, r := range rand.New(rand.NewSource(5)).Perm(rows) {
		if len(idx) == 256 {
			break
		}
		if !seen[uint64(r)] {
			idx = append(idx, uint64(r))
		}
	}
	if _, err := p.Query(idx); err == nil {
		t.Fatal("expected the unsplit request to be refused in NoDrop mode")
	}
	subs := p.SplitByPartitionLimit(idx)
	if len(subs) < 2 {
		t.Fatalf("got %d sub-batches", len(subs))
	}
	var got [][]uint64
	for _, sb := range subs {
		r, err := p.Query(sb)
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, r...)
	}
	if len(got) != len(idx) {
		t.Fatalf("lost lookups: %d of %d", len(got), len(idx))
	}
	for i, row := range idx {
		for w := uint64(0); w < words; w++ {
			if got[i][w] != db[row*words+w] {
				t.Fatalf("lookup %d (row %d) word %d wrong", i, row, w)
			}
		}
	}
	if s := p.SplitByPartitionLimit(idx[:8]); len(s) != 1 || len(s[0]) != 8 {
		t.Fatalf("a request that fits was split: %v", s)
	}
}

func TestShortFlatDBIsZeroPadded(t *testing.T) {
	defer func(d bool) { DownloadIfCheaper = d }(DownloadIfCheaper)
	for _, download := range []bool{false, true} {
		DownloadIfCheaper = download
		const rows, words, batch = 1000, 6, 32
		full := randomFlatDB(rows, words, 9)
		for k := words*(rows-1) + 1; k < words*rows; k++ {
			full[k] = 0
		}
		short := full[:words*(rows-1)+1]
		p := NewFlatBatchPianoPIR(rows, words*8, batch, short, 20)
		p.SetNoDrop(true)
		p.Preprocessing()
		idx := []uint64{0, 1, rows / 2, rows - 2, rows - 1}
		got, err := p.Query(idx)
		if err != nil {
			t.Fatal(err)
		}
		for i, row := range idx {
			for w := 0; w < words; w++ {
				if got[i][w] != full[int(row)*words+w] {
					t.Fatalf("download=%v row %d word %d: got %d want %d", download, row, w, got[i][w], full[int(row)*words+w])
				}
			}
		}
	}
}
