package pianopir

import (
	"encoding/binary"
	"math/rand"
)

type PrfKey128 [16]byte
type PrfKey PrfKey128

func RandKey128(rng *rand.Rand) PrfKey128 {
	var key [16]byte
	binary.LittleEndian.PutUint64(key[0:8], rng.Uint64())
	binary.LittleEndian.PutUint64(key[8:16], rng.Uint64())
	return key
}

func RandKey(rng *rand.Rand) PrfKey {
	return PrfKey(RandKey128(rng))
}

func aes128MMO(xk *uint32, dst, src *byte)
func expandKeyAsm(key *byte, enc *uint32)

func PRFEvalWithLongKeyAndTag(longKey []uint32, tag uint64, x uint64) uint64 {
	var src = make([]byte, 16)
	var dst = make([]byte, 16)
	// the tag has to be less than 2^29
	binary.LittleEndian.PutUint64(src, (tag<<35)+x)
	aes128MMO(&longKey[0], &dst[0], &src[0])
	return binary.LittleEndian.Uint64(dst)
}

func GetLongKey(key *PrfKey128) []uint32 {
	longKey := make([]uint32, 11*4)
	expandKeyAsm(&key[0], &longKey[0])
	return longKey
}
