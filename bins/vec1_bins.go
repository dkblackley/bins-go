package bins

// vec1_bins.go: Single-DB PILLAR-Bin ("vec1", -t bins -vectors=true).
// Entry i holds the concatenated embeddings of every doc in bin i, so each
// query takes one batched PIR round and Decode hashes vectors back to doc IDs.

import (
	"encoding/binary"
	"math"
	"strconv"
	"time"

	"github.com/schollz/progressbar/v3"
	"github.com/sirupsen/logrus"
	"pillar/diskstore"
	"pillar/globals"
	"pillar/pianopir"
)

// SingleDBBatchSize is the PIR batch size for the single DB.
const SingleDBBatchSize = 14

type VecBinsSingle struct {
	N       int
	Queries map[string]globals.Query
	PIR     *pianopir.SimpleBatchPianoPIR
	config  *globals.Args
}

func (v VecBinsSingle) PIRPreprocess() time.Duration {
	return v.PIR.Preprocessing()
}

func (v VecBinsSingle) Preprocess() {
	v.PIR.Preprocessing()
}

func (v VecBinsSingle) GetBatchNums() (uint64, uint64, uint64) {
	return v.PIR.FinishedBatchNum, v.PIR.Config().BatchNumNeeded, v.PIR.SupportBatchNum
}

func (v VecBinsSingle) GetMetaData() map[string]string {
	return addQueryTermMeta(v.PIR.PrintInfo(), v.config.Bins.MaxTerms)
}

type DBEntrySingle struct {
	entry [][]uint64
}

func (d DBEntrySingle) Decode(config *globals.Args) []string {
	results := d.entry
	empty := 0
	docIDs := make([]string, 0)
	idLookup := config.IDLookup

	for _, singleResult := range results {
		if len(singleResult) <= 1 {
			empty++
			if empty == len(results) {
				logrus.Errorf("All results were empty")
			}
			continue
		}
		multipleVectors, err := DecodeEntryToVectors(singleResult, int(config.Dimensions))
		Must(err)
		for _, vec := range multipleVectors {
			id := HashFloat32s(vec)
			docID, ok := idLookup[id]
			if !ok {
				logrus.Warnf("Vector hash not found: %x", id)
				continue
			}
			docIDs = append(docIDs, docID)
		}
	}
	return docIDs
}

func (v VecBinsSingle) DoSearch(QID string, _ int) (globals.Decodable, error) {
	indices := v.MakeIndices(QID)
	results, err := v.PIR.Query(indices)
	return DBEntrySingle{entry: results}, err
}

func (v VecBinsSingle) MakeIndices(QID string) []uint64 {
	return queryBinIndicesBalanced(v.Queries[QID].Text, v.config.Bins.DChoice, v.N, v.config.Bins.MaxTerms, v.PIR)
}

func MakeVecBinsSingle(config *globals.Args) VecBinsSingle {
	metaData := config.DatasetMeta
	logrus.Debugf("Loading data from: %s and %s", metaData.Vectors.CorpusVec, metaData.IndexDir)

	bm25Vectors, err := globals.LoadFloat32MatrixFromNpy(metaData.Vectors.CorpusVec, int(config.DBSize), int(config.Dimensions))
	Must(err)
	logrus.Infof("Size of vectors: %d", len(bm25Vectors))

	var DB [][]string
	if config.Bins.Load {
		DB, err = ReadCSV(config.DataName + "_unigram_DB.csv")
		Must(err)
	} else {
		reader := OpenBinsIndex(metaData)
		defer reader.Close()
		DB = MakeUnigramDB(reader, metaData, config)
		if config.Bins.Save {
			Must(WriteCSV(config.DataName+"_unigram_DB.csv", DB))
		}
	}

	if config.DebugLevel >= 1 {
		nonEmpty, empty := 0, 0
		for i := range DB {
			if len(DB[i]) == 0 {
				empty++
			} else {
				nonEmpty++
			}
		}
		logrus.Debugf("bins: non-empty=%d empty=%d total=%d", nonEmpty, empty, len(DB))
		config.Metadata["EmptyBins"] = strconv.Itoa(empty)
	}

	maxRowSize := 0
	for _, e := range DB {
		if len(e) > maxRowSize {
			maxRowSize = len(e)
		}
	}

	docMap, _ := MakeDocIDAndQueryIDMap(config.DatasetMeta)
	flipped := make(map[string]int, len(docMap))
	for k, v := range docMap {
		flipped[v] = k
	}

	if diskstore.Enabled {
		sink := newRowSink("bins_vec1_db", len(DB))
		bar := progressbar.Default(int64(len(DB)), "Packing bins into PIR entries (noram)")
		for i, entry := range DB {
			sink.Put(i, packBinSingle(config.Dimensions, binVectorsSingle(entry, flipped, bm25Vectors, config.DBSize)))
			DB[i] = nil
			bar.Add(1)
		}
		bar.Finish()
		DB = nil
		return finishVecBinsSingle(config, newVecBinsSingle(config, uint(maxRowSize), sink.Finish()))
	}

	newDb := make([][][]float32, 0, len(DB))
	for _, entry := range DB {
		newDb = append(newDb, binVectorsSingle(entry, flipped, bm25Vectors, config.DBSize))
	}
	return finishVecBinsSingle(config, processVecDBSingle(config, uint(maxRowSize), newDb))
}

func binVectorsSingle(entry []string, flipped map[string]int, bm25Vectors [][]float32, dbSize uint) [][]float32 {
	row := make([][]float32, 0, len(entry))
	for _, idStr := range entry {
		id, ok := flipped[idStr]
		if !ok {
			logrus.Warnf("doc %s not in corpus map", idStr)
			continue
		}
		if uint(id) >= dbSize {
			panic("doc ID exceeds database size")
		}
		row = append(row, bm25Vectors[id])
	}
	return row
}

func finishVecBinsSingle(config *globals.Args, binPir VecBinsSingle) VecBinsSingle {
	queries, err := LoadQueries(config.DatasetMeta.Queries)
	Must(err)
	queryMap := make(map[string]globals.Query, len(queries))
	for _, q := range queries {
		queryMap[q.ID] = q
	}
	binPir.Queries = queryMap
	return binPir
}

func processVecDBSingle(config *globals.Args, maxRowSize uint, vectorsInBins [][][]float32) VecBinsSingle {
	sink := newRowSink("bins_vec1_db", len(vectorsInBins))
	bar := progressbar.Default(int64(len(vectorsInBins)), "Packing bins into PIR entries")
	for i := range vectorsInBins {
		sink.Put(i, packBinSingle(config.Dimensions, vectorsInBins[i]))
		vectorsInBins[i] = nil
		bar.Add(1)
	}
	bar.Finish()
	return newVecBinsSingle(config, maxRowSize, sink.Finish())
}

func newVecBinsSingle(config *globals.Args, maxRowSize uint, rawDB [][]uint64) VecBinsSingle {
	dbSize := len(rawDB)
	dbEntrySize := config.Dimensions * 4 * maxRowSize
	maxWordsPerEntry := (uint64(dbEntrySize) + 7) / 8

	batchSize := SingleDBBatchSize
	partNum := batchSize / 2
	partSize := (dbSize + partNum - 1) / partNum
	if maxQ := uint64(math.Sqrt(float64(partSize)) * math.Log(float64(partSize))); maxQ < 4*2 {
		logrus.Errorf("BatchSize %d too large for DBSize %d: %d-row partitions allow only %d lookups between preprocessings",
			batchSize, dbSize, partSize, maxQ)
		batchSize = int(maxQ)
	}

	pir := pianopir.NewSimpleBatchPianoPIR(
		uint64(dbSize),
		maxWordsPerEntry,
		uint64(dbEntrySize),
		uint64(batchSize),
		rawDB,
		20,
		1,
	)
	logrus.Info("PIR Ready for preprocessing")
	return VecBinsSingle{
		N:      dbSize,
		PIR:    pir,
		config: config,
	}
}

func packBinSingle(dimensions uint, vectors [][]float32) []uint64 {
	entryBytes := make([]byte, 0, len(vectors)*int(dimensions)*4)
	vb := make([]byte, dimensions*4)
	for _, vec := range vectors {
		clear(vb)
		for k := 0; k < int(dimensions) && k < len(vec); k++ {
			binary.LittleEndian.PutUint32(vb[k*4:], math.Float32bits(vec[k]))
		}
		entryBytes = append(entryBytes, vb...)
	}

	wordsPerEntry := (len(entryBytes) + 7) / 8
	entry := make([]uint64, wordsPerEntry)
	for k := 0; k < wordsPerEntry; k++ {
		off := k * 8
		if off+8 <= len(entryBytes) {
			entry[k] = binary.LittleEndian.Uint64(entryBytes[off : off+8])
		} else {
			var tmp [8]byte
			copy(tmp[:], entryBytes[off:])
			entry[k] = binary.LittleEndian.Uint64(tmp[:])
		}
	}
	return entry
}
