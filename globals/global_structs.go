package globals

import (
	"fmt"
	"math"

	"github.com/kshedden/gonpy"
	"pillar/diskstore"
)

type Args struct {
	DatasetsDirectory string
	K                 uint
	SearchType        string
	DataName          string
	Dimensions        uint
	DBSize            uint
	MaxQueries        int // 0 = all queries (tree, tiptoe)
	DebugLevel        int
	OutFile           string
	OutDir            string
	QueryNum          uint
	DatasetMeta       DatasetMetadata
	IDLookup          map[[32]byte]string
	Metadata          map[string]string
	DocIDMap          map[int]string

	Bins    BinsConf
	Pacmann PacmannConf
	Tree    TreeConf
	Tiptoe  TiptoeConf
}

type BinsConf struct {
	Vectors    bool   // true = single DB storing embeddings (vec1), false = ID DB + embedding DB (vec0)
	DChoice    uint   // number of alternative hash choices (0..d)
	BinSize    uint   // number of hash bins
	DocsPerBin uint   // max documents per bin
	IDBatch    uint   // vec0: ID-DB batch size (0 = 24)
	VecBatch   uint   // vec0: embedding-DB batch size per round (0 = automatic)
	VecRounds  uint   // vec0: embedding-DB rounds per query (0 = automatic)
	VecOrder   string // vec0: candidate order ("rr" round-robin or "bin" term-by-term)
	VecPrune   bool   // vec0: omit docs that appear in no bin from the embedding DB
	MaxTerms   uint   // max analysed query terms (0 = all)
	Save       bool
	Load       bool
}

type PacmannConf struct {
	Steps     uint
	Neighbors uint
}

type TreeConf struct {
	Index               string
	Queries             string
	Vocab               string
	B                   int
	R                   int
	L                   int
	S                   int
	KCandidates         int
	Scale               float64
	K1                  float64
	BParam              float64
	Precompute          bool
	Stage1DataBin       string
	Stage1IdmapBin      string
	Stage2DataBin       string
	Stage2IdmapBin      string
	LayoutPath          string
	PIRBatchSize        int64
	Stage3BatchSize     int64
	DocEmbed            string
	DocIDMap            string
	QueryEmbed          string
	QueryWords          int
	BlockPerm           string
	DisablePIR          bool
	StrictPIR           bool
	CuckooLoadFactor    float64
	CuckooHashes        int
	CuckooKeyBytes      int
	CuckooUBBits        int
	CuckooMaxKicks      int
	CuckooBuildAttempts int
	CuckooCacheDir      string
	TreeVariant         string
	BM25Dir             string
}

type TiptoeConf struct {
	Dir       string
	EmbHintMB int
	URLHintMB int
}

type Vectors struct {
	CorpusVec string
	QueryVec  string
}

type DatasetMetadata struct {
	Name        string
	IndexDir    string
	OriginalDir string
	Queries     string
	Qrels       string
	Vectors     Vectors
}

type Decodable interface {
	Decode(config *Args) []string
}

type Query struct {
	ID      string `json:"_id"`
	AltID   string `json:"id"`
	QueryID string `json:"query_id"`
	Text    string `json:"text"`
}

func CosineSimilarity(a, b []float32) float32 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dotProd, normA, normB float32
	for i := 0; i < len(a); i++ {
		dotProd += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dotProd / (float32(math.Sqrt(float64(normA))) * float32(math.Sqrt(float64(normB))))
}

func LoadFloat32MatrixFromNpy(filename string, n int, dim int) ([][]float32, error) {
	if diskstore.Enabled {
		return diskstore.MmapNpyFloat32(filename, n, dim)
	}
	if err := diskstore.CheckNpyFloat32(filename, 0, 0); err != nil {
		return nil, err
	}
	r, err := gonpy.NewFileReader(filename)
	if err != nil {
		return nil, err
	}
	shape := r.Shape
	if len(shape) != 2 || shape[0] < n || shape[1] != dim {
		return nil, fmt.Errorf("invalid shape %v, expected (%d, %d)", shape, n, dim)
	}
	data, err := r.GetFloat32()
	if err != nil {
		return nil, err
	}
	// Re-slice the flat buffer instead of copying every row.
	ret := make([][]float32, n)
	for i := 0; i < n; i++ {
		ret[i] = data[i*dim : (i+1)*dim : (i+1)*dim]
	}
	return ret, nil
}
