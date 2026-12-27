package pianopir

import "math/rand"

// ShuffleSeed is the public seed used to permute DB rows across partitions.
const ShuffleSeed = 12345

// ShufflePermutation returns, for every physical position p, the logical row placed there.
// Used by diskstore (-noram) so sequential preprocessing walks the shuffled file in order.
func ShufflePermutation(DBSize uint64) []int {
	return rand.New(rand.NewSource(ShuffleSeed)).Perm(int(DBSize))
}
