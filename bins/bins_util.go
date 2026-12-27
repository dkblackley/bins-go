package bins

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"math"
	"os"
	"strings"

	"github.com/blugelabs/bluge"
	"github.com/schollz/progressbar/v3"
	"github.com/sirupsen/logrus"
	"pillar/globals"
)

func MakeDocIDAndQueryIDMap(meta globals.DatasetMetadata) (map[int]string, map[int]string) {
	docIDs, err := LoadCorpusIDs(meta.OriginalDir)
	Must(err)

	docIDMap := make(map[int]string, len(docIDs))
	for i, id := range docIDs {
		docIDMap[i] = id
	}

	qs, err := LoadQueries(meta.Queries)
	Must(err)

	queryIDMap := make(map[int]string, len(qs))
	for i, q := range qs {
		queryIDMap[i] = q.ID
	}

	return docIDMap, queryIDMap
}

// buildBlugeIndexSerial is the single-goroutine reference builder tested against BuildBlugeIndexFromJSONL.
func buildBlugeIndexSerial(jsonlPath, indexDir string) error {
	if err := os.RemoveAll(indexDir); err != nil {
		return err
	}
	if err := os.MkdirAll(indexDir, 0o755); err != nil {
		return err
	}

	w, err := bluge.OpenWriter(bluge.DefaultConfig(indexDir))
	if err != nil {
		return err
	}

	f, err := os.Open(jsonlPath)
	if err != nil {
		return err
	}
	defer f.Close()

	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 1024*1024), 16*1024*1024)

	batch := bluge.NewBatch()
	const flushEvery = 2000
	batchCount := 0
	totalInserted := 0

	for sc.Scan() {
		var d beirDoc
		if err := json.Unmarshal(sc.Bytes(), &d); err != nil {
			logrus.Tracef("json unmarshal failed: %v", err)
		}

		id := strings.Clone(d.ID)
		if id == "" {
			continue
		}

		title := strings.Clone(d.Title)
		text := strings.Clone(d.Text)

		doc := bluge.NewDocument(id)
		if title != "" {
			doc.AddField(binsTextField("title", title))
		}
		if text != "" {
			doc.AddField(binsTextField("body", text))
		}
		doc.AddField(bluge.NewKeywordField("_id", id).StoreValue())

		batch.Insert(doc)
		batchCount++
		totalInserted++

		if batchCount >= flushEvery {
			if err := w.Batch(batch); err != nil {
				return err
			}
			batch = bluge.NewBatch()
			batchCount = 0
		}
	}

	if err := sc.Err(); err != nil {
		return err
	}
	if batchCount > 0 {
		if err := w.Batch(batch); err != nil {
			return err
		}
	}
	if totalInserted == 0 {
		return fmt.Errorf("no documents indexed")
	}
	return w.Close()
}

func OpenBinsIndex(meta globals.DatasetMetadata) *bluge.Reader {
	reader, err := bluge.OpenReader(bluge.DefaultConfig(meta.IndexDir))
	if err != nil {
		logrus.Fatalf("Can't open the bins index %s (%v). Build it once with: pir_app -t index -name <name> -dataset <dir>",
			meta.IndexDir, err)
	}
	return reader
}

func BuildBinsIndex(meta globals.DatasetMetadata) error {
	tmp := meta.IndexDir + ".tmp"
	if err := BuildBlugeIndexFromJSONL(meta.OriginalDir, tmp); err != nil {
		return err
	}
	if err := os.RemoveAll(meta.IndexDir); err != nil {
		return err
	}
	return os.Rename(tmp, meta.IndexDir)
}

func ReadCSV(path string) ([][]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func(f *os.File) {
		if err := f.Close(); err != nil {
			log.Fatal(err)
		}
	}(f)

	r := csv.NewReader(f)
	r.FieldsPerRecord = -1
	return r.ReadAll()
}

func WriteCSV(path string, data [][]string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer func(f *os.File) {
		if err := f.Close(); err != nil {
			log.Fatal(err)
		}
	}(f)

	w := csv.NewWriter(f)
	if err := w.WriteAll(data); err != nil {
		log.Fatal(err)
	}
	return w.Error()
}

func MakeLookup(meta globals.DatasetMetadata, dbsize, dimensions int) map[[32]byte]string {
	docIDs, er := LoadCorpusIDs(meta.OriginalDir)
	Must(er)

	IDLookup := make(map[[32]byte]string, len(docIDs))
	vectors, err := globals.LoadFloat32MatrixFromNpy(meta.Vectors.CorpusVec, dbsize, dimensions)
	Must(err)

	bar := progressbar.NewOptions64(
		int64(len(vectors)),
		progressbar.OptionSetDescription("Making map"),
		progressbar.OptionShowElapsedTimeOnFinish(),
	)
	for i := 0; i < len(docIDs) && i < len(vectors); i++ {
		IDLookup[HashFloat32s(vectors[i])] = docIDs[i]
		bar.Add(1)
	}
	bar.Finish()
	return IDLookup
}

func DecodeEntryToVectors(entry []uint64, Dim int) ([][]float32, error) {
	if Dim <= 0 {
		return nil, errors.New("DecodeEntryToVectors: Dim must be > 0")
	}
	if len(entry) == 0 {
		return nil, errors.New("DecodeEntryToVectors: empty entry")
	}

	wordsPerVec := (Dim + 1) / 2
	if len(entry)%wordsPerVec != 0 {
		return nil, fmt.Errorf(
			"DecodeEntryToVectors: len(entry)=%d not divisible by wordsPerVec=%d (Dim=%d)",
			len(entry), wordsPerVec, Dim,
		)
	}

	maxRowSize := len(entry) / wordsPerVec
	actualRows := maxRowSize
	for actualRows > 0 {
		start := (actualRows - 1) * wordsPerVec
		end := start + wordsPerVec
		allZero := true
		for _, w := range entry[start:end] {
			if w != 0 {
				allZero = false
				break
			}
		}
		if !allZero {
			break
		}
		actualRows--
	}

	out := make([][]float32, actualRows)
	pos := 0
	for r := 0; r < actualRows; r++ {
		row := make([]float32, Dim)
		d := 0
		for d < Dim {
			w := entry[pos]
			pos++
			row[d] = math.Float32frombits(uint32(w))
			d++
			if d < Dim {
				row[d] = math.Float32frombits(uint32(w >> 32))
				d++
			}
		}
		out[r] = row
	}
	return out, nil
}

func HashFloat32s(xs []float32) [32]byte {
	buf := make([]byte, 4*len(xs))
	for i, f := range xs {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(f))
	}
	return sha256.Sum256(buf)
}
