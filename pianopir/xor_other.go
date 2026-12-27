//go:build !amd64

package pianopir

// xorWords XORs min(len(dst), len(src)) words from src into dst.
func xorWords(dst, src []uint64) {
	n := min(len(dst), len(src))
	for j := 0; j < n; j++ {
		dst[j] ^= src[j]
	}
}
