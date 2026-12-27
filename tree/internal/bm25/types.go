package bm25

// HitSubBlock represents a block of documents with their upper bound score
type HitSubBlock struct {
	Start   int
	End     int
	ScoreUB float64
}

// LayoutWithStats represents the document layout with precomputed statistics
type LayoutWithStats struct {
	N        int
	B        int
	R        int
	MinDLMap map[int]int
}
