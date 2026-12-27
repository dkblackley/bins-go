package graphann

import (
	"fmt"

	"github.com/kshedden/gonpy"
)

func LoadIntMatrixFromFile(filename string, n int, m int) ([][]int, error) {
	r, err := gonpy.NewFileReader(filename)
	if err != nil {
		return nil, err
	}
	shape := r.Shape
	if len(shape) != 2 || shape[0] < n || shape[1] != m {
		return nil, fmt.Errorf("invalid graph shape %v, expected (%d, %d)", shape, n, m)
	}
	data, err := r.GetInt32()
	if err != nil {
		return nil, err
	}
	ret := make([][]int, n)
	for i := 0; i < n; i++ {
		ret[i] = make([]int, m)
		for j := 0; j < m; j++ {
			ret[i][j] = int(data[i*m+j])
		}
	}
	return ret, nil
}

func SaveGraphToFile(filename string, graph [][]int) error {
	n := len(graph)
	m := len(graph[0])
	data := make([]int32, n*m)
	for i := 0; i < n; i++ {
		for j := 0; j < m; j++ {
			data[i*m+j] = int32(graph[i][j])
		}
	}
	w, err := gonpy.NewFileWriter(filename)
	if err != nil {
		return err
	}
	w.Shape = []int{n, m}
	return w.WriteInt32(data)
}
