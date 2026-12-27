package pianopir

import (
	"math"
	"math/rand"
	"testing"
	"time"
)

func TestPIRBasic(t *testing.T) {
	// Arrange
	// Set up any necessary data or arguments

	DBSize := uint64(8000)
	MaxDBEntrySize := uint64(192 * 80) // alternate between 40, 80 and 0 for testing
	seed := time.Now().UnixNano()
	rng := rand.New(rand.NewSource(seed))

	rawDB := make([][]uint64, DBSize)
	for i := uint64(0); i < DBSize; i++ {
		rand_int := rand.Intn(100)
		var entry []uint64
		// 50 chance to put a zero, 40% to put a random 192 * 40 and 10% to put a random 192 * 80
		if rand_int <= 50 {
			entry = make([]uint64, 1)
		} else if rand_int <= 90 {
			entry = make([]uint64, 192*40/8)
		} else {
			entry = make([]uint64, 192*80/8)
		}

		for j := 0; j < len(entry); j++ {
			entry[j] = rng.Uint64()
		}
		rawDB[i] = entry
	}

	targetChunkSize := uint64(2 * math.Sqrt(float64(DBSize)))
	ChunkSize := uint64(1)
	for ChunkSize < targetChunkSize {
		ChunkSize *= 2
	}
	SetSize := uint64(math.Ceil(float64(DBSize) / float64(ChunkSize)))
	// round up to the next mulitple of 4
	SetSize = (SetSize + 3) / 4 * 4

	Config := PianoPIRConfig{
		DBEntryByteNum:  192 * 50, // Roughly - used for debugging/results
		MaxDBEntrySize:  MaxDBEntrySize,
		DBSize:          DBSize,
		ChunkSize:       ChunkSize,
		SetSize:         SetSize,
		ThreadNum:       uint64(DefaultThreadNum),
		FailureProbLog2: 40,
	}

	PIR := NewPianoPIR(&Config, rawDB)

	// print the config of the PIR
	config := PIR.Config()
	t.Logf("PIR config: %v", config)
	t.Logf("hint num: %v", PIR.client.primaryHintNum)
	t.Logf("max query num: %v", PIR.client.MaxQueryNum)

	maxQueryNum := PIR.client.MaxQueryNum

	PIR.Preprocessing()

	// make 1000 random queries
	for i := 0; i < int(maxQueryNum); i++ {
		idx := rand.Uint64() % DBSize
		query, err := PIR.Query(idx, true)
		if err != nil {
			t.Errorf("PIR.Query(%v) failed: %v", idx, err)
		}

		entry := rawDB[idx]
		for j := 0; j < len(entry); j++ {
			if query[j] != entry[j] {
				t.Errorf("query[%v] = %v; want %v", idx, query[j], rawDB[idx][j])
			}
		}

		if i == 0 {
			t.Logf("response = %v", query)
		}

		// just output a message to show the progress
		//t.Logf("PIR.Query(%v) passed", idx)
	}
}

func TestBatchPIRBasic(t *testing.T) {
	// Arrange
	// Set up any necessary data or arguments

	DBSize := uint64(8000)
	DBEntrySize := uint64(192 * 10)
	BatchSize := uint64(16)

	// a seed that's depending on the current time
	//seed := time.Now().UnixNano()
	//rng := rand.New(rand.NewSource(seed))

	MaxDBEntrySize := uint64(192 * 30) // alternate between 10, 30 and 0 for testing
	seed := time.Now().UnixNano()
	rng := rand.New(rand.NewSource(seed))

	rawDB := make([][]uint64, DBSize)
	for i := uint64(0); i < DBSize; i++ {
		rand_int := rand.Intn(100)
		var entry []uint64
		// 50 chance to put a zero, 40% to put a random 192 * 40 and 10% to put a random 192 * 80
		if rand_int <= 75 {
			entry = make([]uint64, 1)
		} else if rand_int <= 90 {
			entry = make([]uint64, 192*10/8)
		} else {
			entry = make([]uint64, 192*30/8)
		}

		for j := 0; j < len(entry); j++ {
			entry[j] = rng.Uint64()
		}
		rawDB[i] = entry
	}

	PIR := NewSimpleBatchPianoPIR(DBSize, MaxDBEntrySize, DBEntrySize, BatchSize, rawDB, 40, BatchSize)
	PIR.SetNoDrop(true)

	// print the config of the PIR
	config := PIR.Config()
	t.Logf("Batch PIR config: %v", config)

	PIR.Preprocessing()

	// make a single batch query
	// for each partition, make PartitionQueryNum queries
	batchQuery := make([]uint64, 0, BatchSize)

	for i := uint64(0); i < BatchSize; i++ {
		start := i * BatchSize
		end := min((i+1)*BatchSize, DBSize)

		for j := uint64(0); j < QueryPerPartition-1; j++ {
			offset := rand.Uint64() % (end - start)
			// append the query to the batch query
			batchQuery = append(batchQuery, start+offset)
		}
	}

	// now make a batch query
	// they should be all correct

	start := time.Now()
	responses, err := PIR.Query(batchQuery)
	end := time.Now()
	t.Logf("Batch PIR.Query(%v) took %v", batchQuery, end.Sub(start))

	if err != nil {
		t.Errorf("PIR.Query(%v) failed: %v", batchQuery, err)
	}

	for i := 0; i < len(batchQuery); i++ {
		idx := batchQuery[i]
		query := responses[i]
		entry := rawDB[idx]
		for j := 0; j < len(entry); j++ {
			if query[j] != entry[j] {
				t.Errorf("query[%v] = %v; want %v", idx, query[j], entry[j])
			}
		}
	}

	// we make a batch query with each partition having 4 queries

	batchQuery = make([]uint64, 4*config.PartitionNum)
	for i := 0; i < int(config.PartitionNum); i++ {
		start := i * int(config.PartitionSize)
		end := min((i+1)*int(config.PartitionSize), int(DBSize))

		for j := 0; j < 4; j++ {
			offset := int(rand.Uint64() % uint64(end-start))
			// append the query to the batch query
			batchQuery[i*4+j] = uint64(start + offset)
		}
	}

	responses, err = PIR.Query(batchQuery)

	if err != nil {
		t.Errorf("PIR.Query(%v) failed: %v", batchQuery, err)
	}

	for i := 0; i < len(batchQuery); i++ {
		idx := batchQuery[i]
		query := responses[i]
		entry := rawDB[idx]
		for j := 0; j < len(entry); j++ {
			if query[j] != entry[j] {
				t.Errorf("query[%v] = %v; want %v", idx, query[j], entry[j])
			}
		}
	}

	//t.Logf("Batch PIR.Query(%v) passed", batchQuery)

	// now make another batch query
	// it only has queries in the first partition
	// so only the first PartitionQueryNum queries should be correct

	querySet := make(map[uint64]bool)
	batchQuery = make([]uint64, 0, BatchSize)
	for i := uint64(0); i < BatchSize; i++ {
		idx := rand.Uint64() % config.PartitionSize
		if _, ok := querySet[idx]; ok {
			// resample the index
			i--
			continue
		}
		querySet[idx] = true
		batchQuery = append(batchQuery, idx)
	}

	// now make a batch query
	// only the first PartitionQueryNum queries should be correct
	// the rest should be all zeros

	//fmt.Println("batchQuery: ", batchQuery)

	responses, err = PIR.Query(batchQuery)

	if err != nil {
		t.Errorf("PIR.Query(%v) failed: %v", batchQuery, err)
	}

	for i := uint64(0); i < BatchSize; i++ {
		idx := batchQuery[i]
		query := responses[i]

		if i < QueryPerPartition {
			// check if the first PartitionQueryNum queries are correct
			entry := rawDB[idx]
			for j := 0; j < len(entry); j++ {
				if query[j] != entry[j] {
					t.Errorf("query[%v] = %v; want %v", idx, query[j], entry[j])
				}
			}
		} else {

			// otherwise check if they are all zeros
			// Beforehand they would return all 0s for everything outside of the batch. We return actual data (but we don't
			// really care about it)
			//for j := uint64(0); j < DBEntrySize; j++ {
			//	if query[j] != 0 {
			//		t.Errorf("query[%v] = %v; want 0", idx, query[j])
			//	}
			//}
		}
	}
}

func TestBatchPIRPerf(t *testing.T) {
	// Arrange
	// Set up any necessary data or arguments

	DBSize := uint64(8000)
	DBEntrySize := uint64(192 * 10)
	BatchSize := uint64(32)

	// a seed that's depending on the current time
	//seed := time.Now().UnixNano()
	//rng := rand.New(rand.NewSource(seed))

	MaxDBEntrySize := uint64(192 * 30) // alternate between 40, 80 and 0 for testing
	seed := time.Now().UnixNano()
	rng := rand.New(rand.NewSource(seed))

	rawDB := make([][]uint64, DBSize)
	for i := uint64(0); i < DBSize; i++ {
		rand_int := rand.Intn(100)
		var entry []uint64
		// 50 chance to put a zero, 40% to put a random 192 * 40 and 10% to put a random 192 * 80
		if rand_int <= 75 {
			entry = make([]uint64, 1)
		} else if rand_int <= 90 {
			entry = make([]uint64, 192*10/8)
		} else {
			entry = make([]uint64, 192*30/8)
		}

		for j := 0; j < len(entry); j++ {
			entry[j] = rng.Uint64()
		}
		rawDB[i] = entry
	}

	PIR := NewSimpleBatchPianoPIR(DBSize, MaxDBEntrySize, DBEntrySize, BatchSize, rawDB, 40, BatchSize)
	PIR.SetNoDrop(true)

	// print the config of the PIR
	config := PIR.Config()
	t.Logf("Batch PIR config: %v\n", config)
	t.Logf("Batch PIR storage %v MB\n", PIR.LocalStorageSize()/1024/1024)
	t.Logf("Batch PIR max query num%v\n", PIR.subPIR[0].client.MaxQueryNum)
	t.Logf("Sub PIR config: %v\n", PIR.subPIR[0].Config())
	t.Logf("Sub PIR primary hint num: %v\n", PIR.subPIR[0].client.primaryHintNum)
	t.Logf("Sub PIR strorae %v MB\n", PIR.subPIR[0].LocalStorageSize()/1024/1024)

	start := time.Now()
	PIR.Preprocessing()
	end := time.Now()
	t.Logf("Preprocessing time = %v\n", end.Sub(start))

	// now we make 1000 random batchQuery

	queryNum := 300

	start = time.Now()
	for i := 0; i < queryNum; i++ {
		batch := make([]uint64, 0, BatchSize)
		for j := 0; j < int(BatchSize); j++ {
			batch = append(batch, rng.Uint64()%DBSize)
		}
		response, err := PIR.Query(batch)
		if err != nil {
			t.Errorf("PIR.Query(%v) failed: %v", batch, err)
		}
		//we check the first response, either it's all zeros, or it's correct
		entry := rawDB[batch[0]]
		for j := 0; j <
			len(entry); j++ {
			if response[0][j] != 0 && response[0][j] != entry[j] {
				t.Errorf("response[0][%v] = %v; want %v", j, response[0][j], entry[j])
			}
		}
	}
	end = time.Now()
	t.Logf("Total query time = %v\n", end.Sub(start))
	t.Logf("Average query time per batch = %v\n", end.Sub(start)/time.Duration(queryNum))
	avgBatchTime := end.Sub(start) / time.Duration(queryNum)

	rtt := time.Duration(50) * time.Millisecond
	parallel := 2
	step := 15

	// now we estimate the average ann latency by (avgBatchTime * parallel + rtt) * step
	annLatency := (avgBatchTime*time.Duration(parallel) + rtt) * time.Duration(step)
	t.Logf("Estimated ANN latency = %v\n", annLatency)
}

func TestXORPerf(t *testing.T) {

	p := make([]uint64, 8)
	q := make([]uint64, 8)
	for i := 0; i < 8; i++ {
		p[i] = 12312312
		q[i] = 12312
	}
	xorSlices(p, q, 8)
	for i := 0; i < 8; i++ {
		if p[i] != 12312312^12312 {
			t.Errorf("p[%v] = %v; want %v", i, p[i], 12312312^12312)
		}
	}

	n := 1000000
	l := 112
	a := make([]uint64, l*n)
	b := make([]uint64, l*n)

	for i := 0; i < n; i++ {
		for j := 0; j < l; j++ {
			a[i*l+j] = 12312312
			b[i*l+j] = 12312
		}
	}

	// naive xor

	start := time.Now()
	for i := 0; i < n; i++ {
		for j := 0; j < l; j++ {
			a[i*l+j] ^= b[i*l+j]
		}
	}
	end := time.Now()
	t.Logf("Naive XOR time = %v\n", end.Sub(start))

	for i := 0; i < l*n; i++ {
		a[i] = 12312312
		b[i] = 12312
	}

	// use XorSlice
	start = time.Now()
	xorSlices(a, b, l*n)
	end = time.Now()
	t.Logf("XorSlices time = %v\n", end.Sub(start))

	// verify the result
	for i := 0; i < l*n; i++ {
		if a[i] != 12312312^12312 {
			t.Errorf("a[%v] = %v; want %v", i, a[i], 12312312^12312)
		}
	}

	// pir XOR for different sized arrays
	new_a := make([][]uint64, len(a))
	new_b := make([][]uint64, len(b))

	for i := 0; i < len(new_a); i++ {
		new_a[i] = make([]uint64, 1)
		new_b[i] = make([]uint64, 1)
		new_a[i][0] = 12312312
		new_b[i][0] = 12312
	}

	start = time.Now()

	for i := range new_a {
		xorWords(new_a[i], new_b[i])
	}
	end = time.Now()
	t.Logf("New XOR time = %v\n", end.Sub(start))

	// verify the result
	for i := 0; i < len(new_a); i++ {
		if new_a[i][0] != 12312312^12312 {
			t.Errorf("new_a[%v][0] = %v; want %v", i, new_a[i][0], 12312312^12312)
		}
	}
}

func TestAESPerf(t *testing.T) {

	seed := time.Now().UnixNano()
	rng := rand.New(rand.NewSource(seed))
	masterKey := RandKey(rng)
	longKey := GetLongKey((*PrfKey128)(&masterKey))

	n := 1000000
	tag := make([]uint64, n)
	results := make([]uint64, n)

	for i := 0; i < n; i++ {
		tag[i] = rng.Uint64()
		results[i] = 0
	}

	start := time.Now()
	for i := 0; i < n; i++ {
		results[i] = PRFEvalWithLongKeyAndTag(longKey, tag[i], uint64(i))
	}
	end := time.Now()
	t.Logf("PRFEvalWithLongKeyAndTag time = %v\n", end.Sub(start))
	t.Logf("average time = %v ns", end.Sub(start).Nanoseconds()/int64(n))

	l := 112
	a := make([]uint64, l*n)
	b := make([]uint64, l*n)

	for i := 0; i < l*n; i++ {
		a[i] = 12312312
		b[i] = 12312
	}

	// use XorSlice
	start = time.Now()

	for i := 0; i < n; i++ {
		xorSlices(a[i*l:(i+1)*l], b[i*l:(i+1)*l], l)
	}

	end = time.Now()
	t.Logf("XorSlices time = %v\n", end.Sub(start))
	t.Logf("average time = %v ns", end.Sub(start).Nanoseconds()/int64(n))
}

// Re-preprocessing reuses the hint tables in place. Check the answers stay
// correct across several rounds and that the database is never modified
// (replacementVal points at DB rows, so clearing it wrongly would zero them).
func TestPIRRepreprocessing(t *testing.T) {
	DBSize := uint64(4000)
	MaxDBEntrySize := uint64(64)
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))

	rawDB := make([][]uint64, DBSize)
	for i := range rawDB {
		rawDB[i] = make([]uint64, 1+rng.Intn(int(MaxDBEntrySize)))
		for j := range rawDB[i] {
			rawDB[i][j] = rng.Uint64()
		}
	}
	snapshot := DeepCopy2DUint64(rawDB)

	ChunkSize := uint64(1)
	for ChunkSize < uint64(2*math.Sqrt(float64(DBSize))) {
		ChunkSize *= 2
	}
	SetSize := (uint64(math.Ceil(float64(DBSize)/float64(ChunkSize))) + 3) / 4 * 4

	PIR := NewPianoPIR(&PianoPIRConfig{
		DBEntryByteNum:  MaxDBEntrySize * 8,
		MaxDBEntrySize:  MaxDBEntrySize,
		DBSize:          DBSize,
		ChunkSize:       ChunkSize,
		SetSize:         SetSize,
		ThreadNum:       uint64(DefaultThreadNum),
		FailureProbLog2: 40,
	}, rawDB)

	for round := 0; round < 3; round++ {
		PIR.Preprocessing()
		for q := uint64(0); q < PIR.client.MaxQueryNum/2; q++ {
			idx := rng.Uint64() % DBSize
			got, err := PIR.Query(idx, true)
			if err != nil {
				t.Fatalf("round %d: Query(%d) failed: %v", round, idx, err)
			}
			for j, want := range snapshot[idx] {
				if got[j] != want {
					t.Fatalf("round %d: Query(%d)[%d] = %d; want %d", round, idx, j, got[j], want)
				}
			}
		}
	}

	for i := range snapshot {
		for j := range snapshot[i] {
			if PIR.server.rawDB[i][j] != snapshot[i][j] {
				t.Fatalf("database row %d was modified", i)
			}
		}
	}
}
