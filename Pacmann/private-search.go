package Pacmann

import (
	"encoding/binary"
	"errors"
	"fmt"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	"pillar/Pacmann/graphann"
	"pillar/bins"
	"pillar/globals"
	"pillar/pianopir"
)

const SearchWidth = 3

func PacmannMain(args *globals.Args) *PIRGraphInfo {
	n := int(args.DBSize)
	dim := int(args.Dimensions)
	m := int(args.Pacmann.Neighbors)
	k := int(args.K)
	stepN := int(args.Pacmann.Steps)
	q := int(args.QueryNum)

	inputFile := args.DatasetMeta.Vectors.CorpusVec
	queryFile := args.DatasetMeta.Vectors.QueryVec
	if inputFile == "" || queryFile == "" {
		log.Fatalf("PACMANN requires corpus and query embedding paths")
	}

	workingDir := os.Getenv("PACMANN_CACHE_DIR")
	if workingDir == "" {
		workingDir = filepath.Join(args.DatasetsDirectory, args.DataName, "pacmann_cache")
	}
	if err := os.MkdirAll(workingDir, 0o755); err != nil {
		log.Fatalf("PACMANN cache dir %s: %v", workingDir, err)
	}

	dataName := strings.TrimSuffix(filepath.Base(inputFile), filepath.Ext(inputFile))
	dataset := fmt.Sprintf("%s_%d_%d_%d", dataName, n, dim, m)

	log.Print("Loading vectors from file: ", inputFile)
	vectors, err := globals.LoadFloat32MatrixFromNpy(inputFile, n, dim)
	if err != nil {
		log.Fatalf("Error reading corpus vectors: %v", err)
	}

	graphFileName := filepath.Join(workingDir, fmt.Sprintf("%s_neigh%d_step%d_k%d_graph.npy", dataset, m, stepN, k))
	var graph [][]int
	if os.Getenv("PACMANN_GRAPH_CACHE") == "1" {
		cached := filepath.Join(workingDir, fmt.Sprintf("%s_neigh%d_graph.npy", dataset, m))
		if g, err := graphann.LoadIntMatrixFromFile(cached, n, m); err == nil {
			log.Printf("PACMANN_GRAPH_CACHE: loaded %s", cached)
			graph = g
		}
	}
	if graph == nil {
		log.Printf("Generating NGT graph -> %s", graphFileName)
		start := time.Now()
		ngtName := fmt.Sprintf("%s_neigh%d_step%d_k%d", dataset, m, stepN, k)
		graph = graphann.BuildGraph(n, dim, m, vectors, workingDir, ngtName)
		elapsed := time.Since(start)
		if err := graphann.SaveGraphToFile(graphFileName, graph); err != nil {
			log.Fatalf("Error saving graph %s: %v", graphFileName, err)
		}
		log.Printf("Graph generation time: %v", elapsed)
		auxFileName := filepath.Join(workingDir, dataset+"_graph_aux.txt")
		if auxFile, err := os.Create(auxFileName); err == nil {
			fmt.Fprintf(auxFile, "Dataset: %s\nGraph generation time: %v\n", dataset, elapsed)
			_ = auxFile.Close()
		}
		args.Metadata["GraphGenerationTime"] = elapsed.String()
		if os.Getenv("PACMANN_GRAPH_CACHE") == "1" {
			cached := filepath.Join(workingDir, fmt.Sprintf("%s_neigh%d_graph.npy", dataset, m))
			_ = graphann.SaveGraphToFile(cached, graph)
		}
	}

	log.Print("Loading queries from file: ", queryFile)
	queries, err := globals.LoadFloat32MatrixFromNpy(queryFile, q, dim)
	if err != nil {
		log.Fatalf("Error reading query vectors: %v", err)
	}
	stringQueries, err := bins.LoadQueries(args.DatasetMeta.Queries)
	if err != nil {
		log.Fatalf("Error reading queries: %v", err)
	}
	queryMap := make(map[string][]float32, q)
	for i := 0; i < q && i < len(stringQueries); i++ {
		queryMap[stringQueries[i].ID] = queries[i]
	}

	return &PIRGraphInfo{
		N:        n,
		Dim:      dim,
		M:        m,
		graph:    graph,
		vectors:  vectors,
		queries:  queries,
		queryMap: queryMap,
		stepN:    stepN,
	}
}

type PIRGraphInfo struct {
	N       int
	Dim     int
	M       int
	graph   [][]int
	vectors [][]float32

	DBEntryByteNum uint64
	DBTotalSize    uint64
	rawDB          [][]uint64
	PIR            *pianopir.SimpleBatchPianoPIR
	stepN          int

	totalQueryNum int
	succQueryNum  int
	queries       [][]float32
	queryMap      map[string][]float32
	frontend      graphann.GraphANNFrontend
}

func (g *PIRGraphInfo) PIRPreprocess() time.Duration {
	return g.PIR.Preprocessing()
}

func (g *PIRGraphInfo) GetBatchNums() (uint64, uint64, uint64) {
	return g.PIR.FinishedBatchNum, g.PIR.Config().BatchNumNeeded, g.PIR.SupportBatchNum
}

func (g *PIRGraphInfo) GetMetaData() map[string]string {
	return g.PIR.PrintInfo()
}

type vertexIDs struct {
	vertices []int
}

func (v vertexIDs) Decode(config *globals.Args) []string {
	finalIDs := make([]string, len(v.vertices))
	for i, vertex := range v.vertices {
		finalIDs[i] = config.DocIDMap[vertex]
	}
	return finalIDs
}

func (g *PIRGraphInfo) DoSearch(QID string, k int) (globals.Decodable, error) {
	query, exists := g.queryMap[QID]
	if !exists {
		logrus.Errorf("QID not found: %s", QID)
		return nil, errors.New("query not found")
	}
	vertexIds, _ := g.frontend.SearchKNN(query, k, g.stepN, SearchWidth, false)
	return vertexIDs{vertices: vertexIds}, nil
}

func (g *PIRGraphInfo) Preprocess() {
	N, Dim, M := g.N, g.Dim, g.M
	DBEntryByteNum := uint64(Dim*4 + M*4)
	entryWords := (DBEntryByteNum + 7) / 8

	rawDB := make([][]uint64, N)
	entryBytes := make([]byte, entryWords*8)
	for i := 0; i < N; i++ {
		clear(entryBytes)
		vector := g.vectors[i]
		for j := 0; j < Dim; j++ {
			binary.LittleEndian.PutUint32(entryBytes[j*4:], math.Float32bits(vector[j]))
		}
		neighbors := g.graph[i]
		for j := 0; j < M; j++ {
			binary.LittleEndian.PutUint32(entryBytes[(Dim+j)*4:], uint32(neighbors[j]))
		}
		entry := make([]uint64, entryWords)
		for j := uint64(0); j < entryWords; j++ {
			entry[j] = binary.LittleEndian.Uint64(entryBytes[j*8:])
		}
		rawDB[i] = entry
	}

	g.rawDB = rawDB
	g.DBEntryByteNum = DBEntryByteNum
	g.DBTotalSize = uint64(N) * DBEntryByteNum

	// BatchNumNeeded = one batch per graph step plus 1 spare.
	g.PIR = pianopir.NewSimpleBatchPianoPIR(uint64(N), entryWords, DBEntryByteNum,
		uint64(M), g.rawDB, 20, uint64(g.stepN)+1)
	g.PIR.Preprocessing()

	g.frontend = graphann.GraphANNFrontend{Graph: g}
	v, err := g.GetStartVertex()
	if err != nil {
		panic(err)
	}
	g.frontend.StartVertices = v
}

func (g *PIRGraphInfo) GetMetadata() (int, int, int) {
	return g.N, g.Dim, g.M
}

func Entry2VectorAndNeighbors(dim int, m int, entry []uint64) ([]float32, []int) {
	entryBytes := make([]byte, len(entry)*8)
	for i := range entry {
		binary.LittleEndian.PutUint64(entryBytes[i*8:], entry[i])
	}
	vector := make([]float32, dim)
	for i := 0; i < dim; i++ {
		vector[i] = math.Float32frombits(binary.LittleEndian.Uint32(entryBytes[i*4:]))
	}
	neighbors := make([]int, m)
	for i := 0; i < m; i++ {
		neighbors[i] = int(binary.LittleEndian.Uint32(entryBytes[(dim+i)*4:]))
	}
	return vector, neighbors
}

func (g *PIRGraphInfo) GetVertexInfo(vertexIds []int) ([]graphann.Vertex, error) {
	g.totalQueryNum += len(vertexIds)
	indices := make([]uint64, len(vertexIds))
	for i, id := range vertexIds {
		indices[i] = uint64(id)
	}
	responses, err := g.PIR.Query(indices)
	if err != nil {
		return nil, err
	}

	vertices := make([]graphann.Vertex, len(vertexIds))
	entryWords := len(g.rawDB[0])
	for i, response := range responses {
		if len(response) < entryWords {
			// Dropped by partial batch retrieval: substitute an all-zero entry.
			response = make([]uint64, entryWords)
		}
		vector, neighbors := Entry2VectorAndNeighbors(g.Dim, g.M, response)
		vertices[i] = graphann.Vertex{
			Id:        vertexIds[i],
			Vector:    vector,
			Neighbors: neighbors,
		}
		correctQ := true
		for j := 0; j < len(neighbors); j++ {
			if neighbors[j] != g.graph[vertexIds[i]][j] {
				correctQ = false
				break
			}
		}
		if correctQ {
			g.succQueryNum++
		}
	}
	return vertices, nil
}

func (g *PIRGraphInfo) GetStartVertex() ([]graphann.Vertex, error) {
	n, _, _ := g.GetMetadata()
	added := make(map[int]bool)
	targetNum := int(math.Sqrt(float64(n)))
	ret := make([]graphann.Vertex, targetNum)
	for i := 0; i < targetNum; i++ {
		x := rand.Intn(n)
		for added[x] {
			x = rand.Intn(n)
		}
		added[x] = true
		ret[i] = graphann.Vertex{
			Id:        x,
			Vector:    g.vectors[x],
			Neighbors: g.graph[x],
		}
	}
	return ret, nil
}
