package pianopir

import (
	"fmt"
	"math"
	"math/rand"
	"time"

	"github.com/sirupsen/logrus"
)

const (
	DefaultProgramPoint = 0x7fffffff
	// ResponseLengthHeaderBytes is charged per trimmed response / stored hint on variable-length DBs.
	ResponseLengthHeaderBytes = 4
	noRow                     = ^uint32(0)
)

// Client-storage knobs. Defaults reproduce the original Piano parameters.
var (
	// ChunkSizeFactor sets ChunkSize to the next power of two >= factor*sqrt(DBSize).
	ChunkSizeFactor = 2.0
	// QueryBudgetScale scales the sqrt(n)*ln(n) queries between hint refreshes.
	QueryBudgetScale = 1.0
)

type PianoPIRConfig struct {
	DBEntryByteNum  uint64 // bytes in a (max-width) DB entry
	MaxDBEntrySize  uint64 // max uint64 words in a DB entry
	DBSize          uint64
	ChunkSize       uint64
	SetSize         uint64
	ThreadNum       uint64
	HintRound       uint64 // rounding granularity for primaryHintNum and maxQueryPerChunk (0 = ThreadNum)
	FailureProbLog2 uint64
	FixedWidth      bool // true = flat fixed-width DB (exact bytes/storage, no length header or trimming)
}

func pianoChunkLayout(n uint64) (uint64, uint64) {
	targetChunkSize := uint64(ChunkSizeFactor * math.Sqrt(float64(n)))
	if targetChunkSize < 1 {
		targetChunkSize = 1
	}
	chunkSize := uint64(1)
	for chunkSize < targetChunkSize {
		chunkSize *= 2
	}
	setSize := uint64(math.Ceil(float64(n) / float64(chunkSize)))
	setSize = (setSize + 3) / 4 * 4
	return chunkSize, setSize
}

func primaryNumParam(chunkSize, target uint64) uint64 {
	k := math.Ceil(math.Log(2) * float64(target))
	return uint64(k) * chunkSize
}

func clientHintCounts(config *PianoPIRConfig) (maxQueryNum, primaryHintNum, maxQueryPerChunk uint64) {
	round := config.HintRound
	if round == 0 {
		round = max(config.ThreadNum, 1)
	}
	maxQueryNum = uint64(math.Sqrt(float64(config.DBSize)) * math.Log(float64(config.DBSize)))
	if QueryBudgetScale != 1.0 {
		// keep at least one backup per chunk so the first query in a chunk does not exhaust it
		maxQueryNum = max(uint64(QueryBudgetScale*float64(maxQueryNum)), config.SetSize)
	}
	primaryHintNum = primaryNumParam(config.ChunkSize, config.FailureProbLog2+1)
	primaryHintNum = (primaryHintNum + round - 1) / round * round
	maxQueryPerChunk = 3 * uint64(float64(maxQueryNum)/float64(config.SetSize))
	maxQueryPerChunk = (maxQueryPerChunk + round - 1) / round * round
	return maxQueryNum, primaryHintNum, maxQueryPerChunk
}

func hintStorageBytes(config *PianoPIRConfig) float64 {
	_, primaryHintNum, maxQueryPerChunk := clientHintCounts(config)
	backups := float64(config.SetSize) * float64(maxQueryPerChunk)
	e := float64(config.DBEntryByteNum)
	return float64(primaryHintNum)*(16+e) + backups*(16+2*e)
}

type PianoPIRServer struct {
	config *PianoPIRConfig

	// Jagged variable-length DB (FixedWidth == false).
	rawDB [][]uint64

	// Flat fixed-width DB (FixedWidth == true) with optional read-only row view.
	flatDB  []uint64
	rows    []uint32
	zeroRow []uint64

	privateQueryCount    uint64
	RetrievalCount       uint64 // bytes sent (trimmed + length header for jagged DBs; exact for fixed-width)
	RetrievalCountPadded uint64 // bytes sent if every response were padded to MaxDBEntrySize
}

func NewPianoPIRServer(config *PianoPIRConfig, rawDB [][]uint64) *PianoPIRServer {
	return &PianoPIRServer{config: config, rawDB: rawDB}
}

func newFlatPianoPIRServer(config *PianoPIRConfig, flatDB []uint64, rows []uint32) *PianoPIRServer {
	return &PianoPIRServer{config: config, flatDB: flatDB, rows: rows}
}

func (s *PianoPIRServer) zeros() []uint64 {
	if uint64(len(s.zeroRow)) != s.config.MaxDBEntrySize {
		s.zeroRow = make([]uint64, s.config.MaxDBEntrySize)
	}
	return s.zeroRow
}

// row returns logical row idx of this partition (read-only: may alias a shared mmap).
// Out-of-bounds or partial trailing rows read as zero-padded.
func (s *PianoPIRServer) row(idx uint64) []uint64 {
	if !s.config.FixedWidth {
		if idx >= uint64(len(s.rawDB)) {
			return nil
		}
		return s.rawDB[idx]
	}
	w := s.config.MaxDBEntrySize
	r := idx
	if s.rows != nil {
		if idx >= uint64(len(s.rows)) || s.rows[idx] == noRow {
			return s.zeros()
		}
		r = uint64(s.rows[idx])
	}
	if end := (r + 1) * w; end <= uint64(len(s.flatDB)) {
		return s.flatDB[r*w : end]
	}
	out := make([]uint64, w)
	if r*w < uint64(len(s.flatDB)) {
		copy(out, s.flatDB[r*w:])
	}
	return out
}

func (s *PianoPIRServer) PrivateQuery(offsets []uint32) ([]uint64, error) {
	ret := make([]uint64, s.config.MaxDBEntrySize)
	maxLen := 0
	for i := uint64(0); i < s.config.SetSize; i++ {
		idx := uint64(offsets[i]) + i*s.config.ChunkSize
		if idx >= s.config.DBSize {
			continue
		}
		entry := s.row(idx)
		if len(entry) > maxLen {
			maxLen = len(entry)
		}
		if len(entry) > 0 {
			xorWords(ret, entry)
		}
	}
	s.chargeQuery(len(offsets), maxLen)
	return ret, nil
}

func (s *PianoPIRServer) chargeQuery(nOffsets, maxLen int) {
	s.privateQueryCount++
	padded := uint64(nOffsets*4) + s.config.MaxDBEntrySize*8
	s.RetrievalCountPadded += padded
	if s.config.FixedWidth {
		s.RetrievalCount += padded
		return
	}
	// For variable-length DBs, only send up to the longest XORed entry plus a 4-byte length header.
	s.RetrievalCount += uint64(nOffsets*4) + uint64(maxLen)*8 + ResponseLengthHeaderBytes
}

type PianoPIRClient struct {
	config   *PianoPIRConfig
	skipPrep bool

	masterKey PrfKey
	longKey   []uint32

	MaxQueryNum      uint64
	FinishedQueryNum uint64

	maxQueryPerChunk uint64
	QueryHistogram   []uint64

	primaryHintNum      uint64
	primaryShortTag     []uint64
	primaryParity       [][]uint64
	primaryProgramPoint []uint64

	replacementIdx [][]uint64
	replacementVal [][][]uint64

	backupShortTag [][]uint64
	backupParity   [][][]uint64

	localCache    map[uint64][]uint64
	dummyScanSink uint64

	sim *simClient

	// Offline-phase accounting: every Preprocessing call streams this partition to the client.
	PreprocCount uint64
	PreprocBytes uint64
}

func NewPianoPIRClient(config *PianoPIRConfig) *PianoPIRClient {
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	masterKey := RandKey(rng)
	longKey := GetLongKey((*PrfKey128)(&masterKey))

	maxQueryNum, primaryHintNum, maxQueryPerChunk := clientHintCounts(config)

	if Simulate {
		return &PianoPIRClient{
			config:           config,
			MaxQueryNum:      maxQueryNum,
			QueryHistogram:   make([]uint64, config.SetSize),
			primaryHintNum:   primaryHintNum,
			maxQueryPerChunk: maxQueryPerChunk,
			localCache:       make(map[uint64][]uint64),
			sim:              newSimClient(),
		}
	}

	return &PianoPIRClient{
		config:              config,
		masterKey:           masterKey,
		longKey:             longKey,
		MaxQueryNum:         maxQueryNum,
		QueryHistogram:      make([]uint64, config.SetSize),
		primaryHintNum:      primaryHintNum,
		primaryShortTag:     make([]uint64, primaryHintNum),
		primaryParity:       newParityTable(config, primaryHintNum, maxQueryPerChunk),
		primaryProgramPoint: make([]uint64, primaryHintNum),
		maxQueryPerChunk:    maxQueryPerChunk,
		replacementIdx:      make([][]uint64, config.SetSize),
		replacementVal:      make([][][]uint64, config.SetSize),
		backupShortTag:      make([][]uint64, config.SetSize),
		backupParity:        make([][][]uint64, config.SetSize),
		localCache:          make(map[uint64][]uint64),
	}
}

func (c *PianoPIRClient) LocalStorageSize() float64 {
	backups := float64(c.config.SetSize) * float64(c.maxQueryPerChunk)
	e := float64(c.config.DBEntryByteNum)
	return float64(c.primaryHintNum)*(16+e) + backups*(16+2*e)
}

func (c *PianoPIRClient) Initialization() {
	if c.sim != nil {
		c.simInitialization()
		return
	}
	c.FinishedQueryNum = 0

	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	c.masterKey = RandKey(rng)
	c.longKey = GetLongKey((*PrfKey128)(&c.masterKey))

	c.QueryHistogram = resetUint64s(c.QueryHistogram, c.config.SetSize)
	c.primaryShortTag = resetUint64s(c.primaryShortTag, c.primaryHintNum)
	c.primaryProgramPoint = resetUint64s(c.primaryProgramPoint, c.primaryHintNum)
	c.primaryParity = c.resetPrimaryParity()

	shortTagCount := uint64(0)
	for i := uint64(0); i < c.primaryHintNum; i++ {
		c.primaryShortTag[i] = shortTagCount
		c.primaryProgramPoint[i] = DefaultProgramPoint
		shortTagCount++
	}

	if uint64(len(c.backupParity)) != c.config.SetSize {
		c.replacementIdx = make([][]uint64, c.config.SetSize)
		c.replacementVal = make([][][]uint64, c.config.SetSize)
		c.backupShortTag = make([][]uint64, c.config.SetSize)
		c.backupParity = make([][][]uint64, c.config.SetSize)
	}

	for i := uint64(0); i < c.config.SetSize; i++ {
		c.replacementIdx[i] = resetUint64s(c.replacementIdx[i], c.maxQueryPerChunk)
		c.backupShortTag[i] = resetUint64s(c.backupShortTag[i], c.maxQueryPerChunk)
		c.backupParity[i] = c.resetBackupParity(i)

		if uint64(len(c.replacementVal[i])) != c.maxQueryPerChunk {
			c.replacementVal[i] = make([][]uint64, c.maxQueryPerChunk)
		} else if !c.config.FixedWidth {
			// For jagged DBs, rows alias rawDB and must never be zeroed in place.
			clear(c.replacementVal[i])
		}

		for j := uint64(0); j < c.maxQueryPerChunk; j++ {
			c.replacementIdx[i][j] = DefaultProgramPoint
			c.backupShortTag[i][j] = shortTagCount
			shortTagCount++
		}
	}

	c.localCache = make(map[uint64][]uint64)
}

func resetUint64s(s []uint64, n uint64) []uint64 {
	if uint64(len(s)) != n {
		return make([]uint64, n)
	}
	clear(s)
	return s
}

func resetRows(rows [][]uint64, n, width uint64) [][]uint64 {
	if uint64(len(rows)) != n {
		return allocSlabRows(n, width)
	}
	for i := range rows {
		rows[i] = resetUint64s(rows[i], width)
	}
	return rows
}

func (c *PianoPIRClient) Preprocessing(server *PianoPIRServer) {
	c.Initialization()
	c.PreprocCount++
	if server.config.FixedWidth {
		c.PreprocBytes += server.config.DBSize * server.config.DBEntryByteNum
	} else {
		c.PreprocBytes += rawDBBytes(server.rawDB)
		if want := int(c.config.ChunkSize * c.config.SetSize); len(server.rawDB) < want {
			server.rawDB = append(server.rawDB, make([][]uint64, want-len(server.rawDB))...)
		}
	}

	if c.skipPrep || c.sim != nil {
		return
	}
	if c.diskHints() {
		c.preprocessBlocked(server.rawDB)
		return
	}

	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	for chunkId := uint64(0); chunkId < c.config.SetSize; chunkId++ {
		c.updatePreprocessing(chunkId, server, rng)
	}
}

func (c *PianoPIRClient) updatePreprocessing(chunkId uint64, server *PianoPIRServer, rng *rand.Rand) {
	base := chunkId * c.config.ChunkSize
	mask := c.config.ChunkSize - 1

	for i := uint64(0); i < c.primaryHintNum; i++ {
		offset := PRFEvalWithLongKeyAndTag(c.longKey, c.primaryShortTag[i], chunkId) & mask
		if entry := server.row(base + offset); len(entry) > 0 {
			xorWords(c.primaryParity[i], entry)
		}
	}

	for i := uint64(0); i < c.config.SetSize; i++ {
		if i == chunkId {
			continue
		}
		for j := uint64(0); j < c.maxQueryPerChunk; j++ {
			offset := PRFEvalWithLongKeyAndTag(c.longKey, c.backupShortTag[i][j], chunkId) & mask
			if entry := server.row(base + offset); len(entry) > 0 {
				xorWords(c.backupParity[i][j], entry)
			}
		}
	}

	for j := uint64(0); j < c.maxQueryPerChunk; j++ {
		offset := rng.Uint64() & mask
		c.replacementIdx[chunkId][j] = base + offset
		entry := server.row(base + offset)
		if c.config.FixedWidth {
			// Copy out of flatDB so read-only mmaps are not retained by replacementVal.
			c.replacementVal[chunkId][j] = resetUint64s(c.replacementVal[chunkId][j], c.config.MaxDBEntrySize)
			copy(c.replacementVal[chunkId][j], entry)
		} else {
			c.replacementVal[chunkId][j] = entry
		}
	}
}

func (c *PianoPIRClient) Query(idx uint64, server *PianoPIRServer, realQuery bool) ([]uint64, error) {
	if c.sim != nil {
		return c.simQuery(idx, server, realQuery)
	}

	ret := make([]uint64, c.config.MaxDBEntrySize)
	if !realQuery {
		offsets := make([]uint32, c.config.SetSize)
		for i := uint64(0); i < c.config.SetSize; i++ {
			offsets[i] = uint32(rand.Uint64() & (c.config.ChunkSize - 1))
		}
		_, err := server.PrivateQuery(offsets)
		return ret, err
	}

	if idx >= c.config.DBSize {
		return ret, fmt.Errorf("idx %v is out of range", idx)
	}

	// Cache hits always run a full primary-hint scan and a dummy server query so repeats remain indistinguishable.
	if v, ok := c.localCache[idx]; ok {
		if err := c.constantWorkDummyQuery(idx, server); err != nil {
			return ret, err
		}
		return v, nil
	}

	if c.FinishedQueryNum >= c.MaxQueryNum {
		return ret, fmt.Errorf("exceed the maximum number of queries (%d)", c.MaxQueryNum)
	}

	chunkId := idx / c.config.ChunkSize
	offset := idx % c.config.ChunkSize
	if c.QueryHistogram[chunkId] >= c.maxQueryPerChunk {
		return ret, fmt.Errorf("too many queries in chunk %v (limit %d)", chunkId, c.maxQueryPerChunk)
	}

	// Always scan all primaryHintNum hints (no early break) to avoid a client-side timing shortcut.
	hitId := uint64(DefaultProgramPoint)
	for i := uint64(0); i < c.primaryHintNum; i++ {
		hintOffset := PRFEvalWithLongKeyAndTag(c.longKey, c.primaryShortTag[i], chunkId) & (c.config.ChunkSize - 1)
		if hintOffset == offset {
			if hitId == DefaultProgramPoint && (c.primaryProgramPoint[i] == DefaultProgramPoint || c.primaryProgramPoint[i]/c.config.ChunkSize != chunkId) {
				hitId = i
			}
		}
	}
	if hitId == DefaultProgramPoint {
		return ret, fmt.Errorf("no hit hint in the primary hint table")
	}

	querySet := make([]uint64, c.config.SetSize)
	for i := uint64(0); i < c.config.SetSize; i++ {
		hintOffset := PRFEvalWithLongKeyAndTag(c.longKey, c.primaryShortTag[hitId], i) & (c.config.ChunkSize - 1)
		querySet[i] = i*c.config.ChunkSize + hintOffset
	}
	if c.primaryProgramPoint[hitId] != DefaultProgramPoint {
		querySet[c.primaryProgramPoint[hitId]/c.config.ChunkSize] = c.primaryProgramPoint[hitId]
	}

	inGroupIdx := c.QueryHistogram[chunkId]
	replIdx := c.replacementIdx[chunkId][inGroupIdx]
	replVal := c.replacementVal[chunkId][inGroupIdx]
	querySet[chunkId] = replIdx

	querySetOffset := make([]uint32, c.config.SetSize)
	for i := uint64(0); i < c.config.SetSize; i++ {
		querySetOffset[i] = uint32(querySet[i] & (c.config.ChunkSize - 1))
	}

	response, err := server.PrivateQuery(querySetOffset)
	if err != nil {
		return ret, err
	}
	xorWords(response, replVal)
	xorWords(response, c.primaryParity[hitId])

	// Refresh the consumed primary hint with a backup hint programmed to idx.
	c.primaryShortTag[hitId] = c.backupShortTag[chunkId][inGroupIdx]
	copy(c.primaryParity[hitId], c.backupParity[chunkId][inGroupIdx])
	c.primaryProgramPoint[hitId] = idx
	xorWords(c.primaryParity[hitId], response)

	c.FinishedQueryNum++
	c.QueryHistogram[chunkId]++
	c.localCache[idx] = response
	return response, nil
}

func (c *PianoPIRClient) constantWorkDummyQuery(idx uint64, server *PianoPIRServer) error {
	chunkID, offset := uint64(0), uint64(0)
	if c.config.DBSize > 0 {
		idx %= c.config.DBSize
		chunkID = idx / c.config.ChunkSize
		offset = idx % c.config.ChunkSize
	}
	var matched uint64
	for i := uint64(0); i < c.primaryHintNum; i++ {
		hintOffset := PRFEvalWithLongKeyAndTag(c.longKey, c.primaryShortTag[i], chunkID) & (c.config.ChunkSize - 1)
		if hintOffset == offset {
			matched ^= i + 1
		}
	}
	c.dummyScanSink = matched
	offsets := make([]uint32, c.config.SetSize)
	for i := uint64(0); i < c.config.SetSize; i++ {
		offsets[i] = uint32(rand.Uint64() & (c.config.ChunkSize - 1))
	}
	_, err := server.PrivateQuery(offsets)
	return err
}

type PianoPIR struct {
	config *PianoPIRConfig
	client *PianoPIRClient
	server *PianoPIRServer
}

func NewPianoPIR(config *PianoPIRConfig, rawDB [][]uint64) *PianoPIR {
	return &PianoPIR{
		config: config,
		client: NewPianoPIRClient(config),
		server: NewPianoPIRServer(config, rawDB),
	}
}

func newFlatPianoPIRView(config *PianoPIRConfig, flatDB []uint64, rows []uint32) *PianoPIR {
	return &PianoPIR{
		config: config,
		client: NewPianoPIRClient(config),
		server: newFlatPianoPIRServer(config, flatDB, rows),
	}
}

func DeepCopy2DUint64(src [][]uint64) [][]uint64 {
	if src == nil {
		return nil
	}
	dst := make([][]uint64, len(src))
	for i := range src {
		if src[i] == nil {
			continue
		}
		dst[i] = make([]uint64, len(src[i]))
		copy(dst[i], src[i])
	}
	return dst
}

func (p *PianoPIR) Preprocessing() {
	p.client.Preprocessing(p.server)
}

func (p *PianoPIR) DummyPreprocessing() {
	p.client.Initialization()
	p.client.skipPrep = true
}

func (p *PianoPIR) Query(idx uint64, realQuery bool) ([]uint64, error) {
	if p.client.FinishedQueryNum >= p.client.MaxQueryNum {
		logrus.Errorf("exceeded max queries %d, re-preprocessing", p.client.MaxQueryNum)
		p.client.Preprocessing(p.server)
	}
	return p.client.Query(idx, p.server, realQuery)
}

func (p *PianoPIR) LocalStorageSize() float64 {
	return p.client.LocalStorageSize()
}

func (p *PianoPIR) CommCostPerQuery() float64 {
	return float64(p.config.SetSize*4 + p.config.MaxDBEntrySize*8)
}

func (p *PianoPIR) Config() *PianoPIRConfig {
	return p.config
}

func trimmedWords(e []uint64) int {
	n := len(e)
	for n > 0 && e[n-1] == 0 {
		n--
	}
	return n
}

func (c *PianoPIRClient) LocalStorageSizeTrimmed() float64 {
	if c.config.FixedWidth {
		return c.LocalStorageSize()
	}
	if c.sim != nil {
		return c.sim.trimmedStorage
	}
	var words, stored uint64
	for _, p := range c.primaryParity {
		words += uint64(trimmedWords(p))
		stored++
	}
	for i := range c.backupParity {
		for _, p := range c.backupParity[i] {
			words += uint64(trimmedWords(p))
			stored++
		}
	}
	for i := range c.replacementVal {
		for _, p := range c.replacementVal[i] {
			words += uint64(trimmedWords(p))
			stored++
		}
	}
	totalBackupHintNum := c.config.SetSize * c.maxQueryPerChunk
	tags := 2*c.primaryHintNum*8 + 2*totalBackupHintNum*8
	return float64(tags + words*8 + stored*ResponseLengthHeaderBytes)
}

func (p *PianoPIR) LocalStorageSizeTrimmed() float64 {
	if p.config.FixedWidth {
		return p.client.LocalStorageSize()
	}
	if c := p.client; c.sim != nil && c.sim.trimmedStorage < 0 {
		c.sim.trimmedStorage = c.expectedTrimmedStorage(p.server.rawDB)
	}
	return p.client.LocalStorageSizeTrimmed()
}
