package bm25

import (
	"math"
)

// NodeToDocRange calculates document range for a given node
func (l *LayoutWithStats) NodeToDocRange(node int) (int, int) {
	var level float64
	if l.R > 1 {
		level = math.Floor(math.Log(math.Max(1, float64(node-1))) / math.Log(float64(l.R)))
	} else {
		level = 0
	}
	h := l.Height()
	leavesPerNode := math.Pow(float64(l.R), float64(h)-level)
	var firstNodeAtLevel int
	if l.R > 1 {
		firstNodeAtLevel = int(math.Pow(float64(l.R), level))
	} else {
		firstNodeAtLevel = 1
	}
	idxInLevel := node - firstNodeAtLevel
	leafStart := float64(idxInLevel) * leavesPerNode
	docStart := int(leafStart) * l.B
	docEnd := int(math.Min(float64(l.N), float64(docStart)+leavesPerNode*float64(l.B)))
	return docStart, docEnd
}

// Height calculates the height of the tree
func (l *LayoutWithStats) Height() int {
	if l.R <= 1 {
		return 0
	}
	numLeaves := float64(l.NumLeaves())
	return int(math.Ceil(math.Log(numLeaves) / math.Log(float64(l.R))))
}

// NumLeaves returns the number of leaf nodes
func (l *LayoutWithStats) NumLeaves() int {
	return int(math.Ceil(float64(l.N) / float64(l.B)))
}
