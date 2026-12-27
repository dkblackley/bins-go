//go:build amd64

package pianopir

// xorSlicesAVX XORs chunks * 4 uint64 words from src into dst using AVX2.
func xorSlicesAVX(dst *uint64, src *uint64, chunks int)

// xorSlices XORs n uint64 words from b into a (assembly in aes_amd64.s).
func xorSlices(dst, src []uint64, n int)

// xorWords XORs min(len(dst), len(src)) words from src into dst.
func xorWords(dst, src []uint64) {
	n := min(len(dst), len(src))
	if n == 0 {
		return
	}
	chunks := n / 4
	if chunks > 0 {
		xorSlicesAVX(&dst[0], &src[0], chunks)
	}
	for j := chunks * 4; j < n; j++ {
		dst[j] ^= src[j]
	}
}
