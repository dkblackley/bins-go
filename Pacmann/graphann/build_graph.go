/*


Input: file with list of vectors
Output: 1) An HNSW index 2) A constant-degree index graph


Argument:
	-n number of vectors
	-d dimension of vectors
	-m number of neighbors in the graph
	-input file name of the list of vectors
	-output file name of the index graph
	--newgraph if true, create a new index graph
*/

package graphann

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"runtime"
	"sort"
	"sync"
	"time"

	"github.com/yahoojapan/gongt"
)

func BuildGraph(n int, dim int, m int, vectors [][]float32, savepath string, dataset string) [][]int {
	ngtFileName := savepath + "/" + dataset + ".ngt"
	fmt.Println("NGT index file name: ", ngtFileName)
	graph := CreateGraphBasedOnNGT(vectors, ngtFileName, m)
	EvaluateGraphQuality(vectors, graph)
	return graph
}

func L2Dist(v1, v2 []float32) float32 {
	dim := len(v1)
	remainder := dim & 7
	d := L2DistSIMD(v1[:dim-remainder], v2[:dim-remainder])
	for i := dim - remainder; i < dim; i++ {
		d += (v1[i] - v2[i]) * (v1[i] - v2[i])
	}
	return d
}

func L2DistanceSIMD(a, b *float32, dim int) float32

func L2DistSIMD(v1, v2 []float32) float32 {
	return L2DistanceSIMD(&v1[0], &v2[0], len(v1))
}

type IdWithDist struct {
	id   int
	dist float32
}

// robust prune function
// for the vertex u, we prune the candidates to only m
// it's the same as the prune function in the diskann paper
func robustPrune(vectors [][]float32, u int, candidates []int, m int, alpha float32) []int {
	if len(candidates) <= m {
		return candidates
	}

	// first we compute the distance from u to all candidates
	dist2u := make([]IdWithDist, len(candidates))
	for i := 0; i < len(candidates); i++ {
		dist2u[i] = IdWithDist{
			id:   candidates[i],
			dist: L2Dist(vectors[u], vectors[candidates[i]]),
		}
	}

	sort.Slice(dist2u, func(i, j int) bool {
		return dist2u[i].dist < dist2u[j].dist
	})

	accept := make([]IdWithDist, 0)
	discarded := make([]IdWithDist, 0)
	for i := 0; i < len(dist2u); i++ {
		v := dist2u[i].id
		dist_uv := dist2u[i].dist
		ok := true
		// now we check the triangle condition:
		for j := 0; j < len(accept); j++ {
			if L2Dist(vectors[accept[j].id], vectors[v])*alpha < dist_uv {
				ok = false
				break
			}
		}
		if ok {
			accept = append(accept, dist2u[i])
			if len(accept) == m {
				break
			}
		} else {
			discarded = append(discarded, dist2u[i])
		}
	}

	// now let's see if I don't add the discarded ones, do we have enough candidates?

	// if we have not enough candidates, we add the discarded ones
	if len(accept) < m {
		for i := 0; i < len(discarded); i++ {
			accept = append(accept, discarded[i])
			if len(accept) == m {
				break
			}
		}

		// DEPRECATED: we don't need to sort the accept list
		// in this case we sort the accept list by distance to u again
		//sort.Slice(accept, func(i, j int) bool {
		//	return accept[i].dist < accept[j].dist
		//})
	}

	ret := make([]int, len(accept))
	for i := 0; i < len(accept); i++ {
		ret[i] = accept[i].id
		//if i > 0 && accept[i].dist < accept[i-1].dist {
		//	fmt.Println("Error in robust prune: the neighbors are not sorted by distance")
		//}
	}
	return ret
}

func CreateGraphBasedOnNGT(vectors [][]float32, ngtFile string, m int) [][]int {

	n := len(vectors)
	dim := len(vectors[0])

	start := time.Now()

	var ngt *gongt.NGT
	if _, err := os.Stat(ngtFile); os.IsNotExist(err) {

		start := time.Now()
		ngt = gongt.New(ngtFile).SetObjectType(gongt.Float).SetDimension(dim).Open()

		for _, v := range vectors {
			// convert the vector to float64
			tmp := make([]float64, len(v))
			for i := 0; i < len(v); i++ {
				tmp[i] = float64(v[i])
			}
			ngt.Insert(tmp)
		}

		if err := ngt.CreateAndSaveIndex(runtime.GOMAXPROCS(0)); err != nil {
			fmt.Println("Error in creating ngt index: ", err)
		}

		end := time.Now()
		fmt.Printf("NGT index created, time = %v\n", end.Sub(start))

		// test the ngt index

		hit := 0
		checkN := min(1000, n)
		for i := 0; i < checkN; i++ {
			tmp := make([]float64, len(vectors[i]))
			for j := 0; j < len(vectors[i]); j++ {
				tmp[j] = float64(vectors[i][j])
			}
			res, err := ngt.Search(tmp, 10, gongt.DefaultEpsilon)
			if err != nil {
				fmt.Println("Error in searching: ", err)
			}
			// verify that the search has found the vertex itself
			for j := 0; j < len(res); j++ {
				if int(res[j].ID-1) == i {
					hit += 1
					break
				}
			}
		}

		fmt.Printf("Hit rate for NGT: %f\n", float32(hit)/float32(checkN))
	} else {
		ngt = gongt.New(ngtFile).Open()
	}
	defer ngt.Close()

	alpha := float32(1.2) // the alpha parameter in the robust prune function

	graph := make([][]int, n)

	maxThread := max(runtime.GOMAXPROCS(0), 1)
	fmt.Print("Number of threads: ", maxThread, "\n")

	// we now use multithread to build the graph
	// each thread will process n/maxThread vertices

	var wg sync.WaitGroup
	wg.Add(maxThread)

	perThreadVertices := (n + maxThread - 1) / maxThread

	for t := 0; t < maxThread; t++ {
		start := t * perThreadVertices
		end := min((t+1)*perThreadVertices, n)

		go func(start, end int) {
			for u := start; u < end; u++ {
				//  convert the vectors to float64
				tmp := make([]float64, len(vectors[u]))
				for j := 0; j < len(vectors[u]); j++ {
					tmp[j] = float64(vectors[u][j])
				}
				candidatesList, err := ngt.Search(tmp, int(float32(m)*1.5), gongt.DefaultEpsilon)
				if err != nil {
					fmt.Println("Error in searching: ", err)
				}

				// we cast the candidates to int
				candidates := make([]int, 0)
				for j := 0; j < len(candidatesList); j++ {
					v := int(candidatesList[j].ID) - 1 // very important to -1
					if v != u && v < n {
						candidates = append(candidates, v)
					}
				}

				// also, there may already some connected vertices
				//candidates = append(candidates, graph[u]...)

				// we prune the neighbors to m
				candidates = robustPrune(vectors, u, candidates, m, alpha)
				graph[u] = candidates
			}

			wg.Done()
		}(start, end)
	}

	wg.Wait()

	fmt.Printf("First pass done\n")

	// we now add the bi-directional edges
	biGraph := make([][]int, n)
	for u := 0; u < n; u++ {
		biGraph[u] = make([]int, 0)
	}
	for u := 0; u < n; u++ {
		for _, v := range graph[u] {
			biGraph[u] = append(biGraph[u], v)
			biGraph[v] = append(biGraph[v], u)
		}
	}

	// do a count of inbound degree
	inbounds := make([]int, n)
	for i := 0; i < n; i++ {
		inbounds[i] = len(biGraph[i])
	}

	// now we enumerate all edges (u -> v), and sample the edge with prob. (1.5*m)/inbounds[v]
	// again we use multithread to do this

	var wg2 sync.WaitGroup
	wg2.Add(maxThread)

	for t := 0; t < maxThread; t++ {
		start := t * perThreadVertices
		end := min((t+1)*perThreadVertices, n)

		go func(start, end int) {
			r := rand.New(rand.NewSource(int64(start)))
			for u := start; u < end; u++ {
				connection := make([]int, 0)
				for _, v := range biGraph[u] {
					prob := math.Min(float64(1.5*float64(m))/float64(inbounds[v]), 1.0)
					if r.Float64() < prob {
						connection = append(connection, v)
					}
				}

				if len(connection) > m {
					connection = robustPrune(vectors, u, connection, m, alpha)
				}

				// we fill the connection by random neighbors
				for len(connection) < m {
					// we add a random vertex to the outbounds
					// make sure it's not i and not already in the outbounds
					v := r.Intn(n)
					if v == u {
						continue
					}
					ok := true
					for _, vv := range connection {
						if vv == v {
							ok = false
							break
						}
					}
					if ok {
						connection = append(connection, v)
					}
				}

				graph[u] = connection
			}

			wg2.Done()
		}(start, end)
	}

	wg2.Wait()

	inbounds = make([]int, n)
	for i := 0; i < n; i++ {
		for j := 0; j < len(graph[i]); j++ {
			inbounds[graph[i][j]]++
		}
	}

	// now we check the min and the max inbounds
	minInbound := n
	maxInbound := 0
	for i := 0; i < n; i++ {
		if inbounds[i] < minInbound {
			minInbound = inbounds[i]
		}
		if inbounds[i] > maxInbound {
			maxInbound = inbounds[i]
		}
	}

	fmt.Printf("Min inbound: %d, Max inbound: %d\n", minInbound, maxInbound)

	end := time.Now()
	fmt.Println("Graph built, time = ", end.Sub(start))

	return graph
}

func EvaluateGraphQuality(vectors [][]float32, graph [][]int) {
	n := len(vectors)
	dim := len(vectors[0])
	m := len(graph[0])

	g := BasicGraphInfo{
		N:       n,
		Dim:     dim,
		M:       m,
		Graph:   graph,
		Vectors: vectors,
	}

	frontend := GraphANNFrontend{
		Graph: &g,
	}

	frontend.Preprocess()

	// we evaluate the quality of the graph by
	// do search query for random vertices in the graph
	// and report the average steps to reach the target

	numQueries := 100
	hit := 0
	avgSteps := 0.0

	for i := 0; i < numQueries; i++ {
		target := rand.Intn(n)
		//fmt.Println("Query ", i, " target: ", target)
		knn, steps := frontend.SearchKNN(vectors[target], 20, 20, 2, false)
		if knn[0] == target {
			hit++
			avgSteps += float64(steps[0])
		}

		//fmt.Printf("Query %d: steps = %d\n", i, steps)
	}

	avgSteps /= float64(hit)
	fmt.Print("Hit rate: ", float64(hit)/float64(numQueries), " Average steps: ", avgSteps, "\n")
}
