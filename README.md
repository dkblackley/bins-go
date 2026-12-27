# PILLAR

Private Information Retrieval (PIR) for hybrid lexical-dense Retrieval-Augmented Generation (RAG). This repository implements:

- **PILLAR-Bin** (`bins/`): inverted-index hash-bin retrieval in one round (`-vectors=true`, single DB storing doc IDs and embeddings) or two rounds (`-vectors=false`, ID DB followed by embedding DB).
- **PILLAR-Tree** (`tree/`): three-stage hierarchical BM25 upper-bound tree traversal over Cuckoo-hashed PIR tables followed by private embedding retrieval and local cosine re-ranking.
- **Baselines**: **PACMANN** (`Pacmann/`), **Tiptoe** (`tiptoe/`, `baselines/tiptoe/`), **Coeus** (`baselines/coeus/`), and non-private BM25/dense/hybrid baselines (`baselines.py`, `cmd/plain_baselines/`).

All three Piano-based schemes (**PILLAR-Bin**, **PILLAR-Tree**, and **PACMANN**) share a single underlying BatchPIR implementation in `pianopir/` using constant-work partial batch retrieval (`drop` mode).

## Repository Structure

```text
.
├── main.go                       # Unified Go entry point (pir_app) for bins, tree, pacmann, tiptoe, index
├── go.mod / go.sum               # Go module "pillar" (Go >= 1.24)
├── go_env.sh                     # Sources Go >= 1.24 and NGT cgo flags
├── setup_pacmann.sh              # Builds NGT (libngt.so) without sudo for PACMANN's gongt dependency
├── run_PILLAR.sh                 # Local sequential end-to-end runner for prep, sweeps, stats, and plots
├── tree_sweep_grid.sh            # Shared PILLAR-Tree parameter sweep and path helpers
├── tree_ablation_grid.sh         # PILLAR-Tree ablation variants (order, BM25 final rank, centroid-only)
├── requirements.txt              # Python dependencies
├── collection_preproc.py         # Corpus embedding with intfloat/e5-base-v2 + PCA (768 -> 192)
├── query_preproc.py              # Query embedding with intfloat/e5-base-v2 + PCA (768 -> 192)
├── baselines.py                  # Non-private BM25, exact dense, RRF, and score-fusion baselines
├── dense_precision.py            # Exact dense retrieval under float32 / float16 / int8 embeddings
├── query_stats.py                # Per-query bootstrap CIs and BM25-rank buckets written to metadata.json
├── pianopir/                     # Unified Piano BatchPIR (SimpleBatchPianoPIR & FlatBatchPianoPIR)
│   ├── pir.go / batch-pir.go     # Core single-server PIR and constant-work BatchPIR (drop mode)
│   ├── layout.go / noram.go      # Entry encoding, fixed/variable layouts, and mmap-backed storage
│   ├── simulate.go               # Exact-answer simulation (-simulate) skipping hints and XOR
│   ├── aes_{amd64,arm64}.s       # AES/PRF assembly
│   ├── xor_{amd64,other}.go      # Build-tagged slice XOR helpers
│   └── *_test.go                 # Unit tests for PIR, BatchPIR, flat DBs, noram, trimming, simulation
├── bins/                         # PILLAR-Bin (Bluge index builder, unigram bins, vec1 & vec0 PIR flows)
├── tree/                         # PILLAR-Tree
│   ├── cmd/tree_main.go          # Go driver invoked by main.go -t tree
│   ├── internal/bm25/            # Cuckoo tables, Stage 1/2/3 PIR, ablation variants, mmap helpers
│   ├── build_tree_artifacts.py   # Builds Stage 1/2/3 DBs, vocab, docmap, and analyzed queries
│   ├── make_doc_order.py         # Generates random and two-level k-means doc orderings
│   └── build_bm25_qterms.py      # Builds per-query BM25 postings for bm25final ablation
├── Pacmann/                      # PACMANN baseline (graphann index + private graph walk over pianopir)
├── tiptoe/                       # Optional real-HE Tiptoe Go wrapper (-tags tiptoe; stub by default)
├── diskstore/                    # Scratch mmap allocator and anonymous-RSS peak tracker (-noram)
├── globals/                      # Shared config structs, metadata types, and cosine similarity
├── cmd/
│   ├── docfetch/                 # Plaintext document-fetch latency benchmark
│   └── plain_baselines/          # Fast Go BM25 / dense / hybrid baseline runner
├── datasets/
│   ├── download.sh               # Downloads BEIR (scifact, nq, fever) and MS MARCO v2 raw corpora
│   ├── prepare_dataset.py        # Converts raw corpora to corpus.jsonl, queries.jsonl, qrels/test.tsv
│   ├── prep_tree.sh              # Builds Lucene index and PILLAR-Tree artifacts for a dataset
│   └── prep_tree_ablation.sh     # Builds reordered/BM25 artifacts for tree ablations
├── baselines/
│   ├── common.py                 # Shared loaders, metrics, reranking, and metadata.json writer
│   ├── setup_baselines.sh        # Optional SEAL 4.1.1 (Tiptoe) and SEAL 3.5.6 (Coeus opt2) builder
│   ├── tiptoe/                   # Tiptoe offline clustering (preprocess_tiptoe.py) and simulator
│   └── coeus/                    # Coeus TF-IDF/BM25 evaluator and cost model (run_coeus.py)
├── plotting/
│   ├── main.py                   # Entry point generating all paper figures (PLOTS=all|main|appendix|ablation)
│   ├── globals.py                # Paths, dataset groups, Okabe-Ito colors, and matplotlib style
│   ├── load_results.py           # Parallel metadata.json loader, client-storage filter, preproc/timing joins
│   ├── plot_utils.py             # Shared helpers, matching rules, layout constants, and tick formatters
│   ├── select_configs.py         # Selects representative configs per method/dataset
│   ├── best_configs.py           # Prints selected configs and summary statistics
│   ├── confidence.py             # Per-query bootstrap and Student-t confidence intervals
│   ├── fixed_sweep.py            # Shared plotter for fixed-MRR, fixed-Recall, and fixed-storage sweeps
│   ├── plot_*.py                 # Paper figures (main, appendix, and ablation)
│   ├── tables.py                 # LaTeX tables (booktabs) for cost, crossover, latency, and ablations
│   └── tree_ablation_table.py    # LaTeX table for PILLAR-Tree ablations
└── third_party/simplepir/        # Vendored patched SimplePIR (fixes Go >= 1.24 cgo type-method rule)
```

> **Note on `third_party/simplepir/`**: Upstream `github.com/henrycg/simplepir` defines methods on cgo types, which Go >= 1.24 rejects. `go.mod` redirects that module to the vendored patched copy in `third_party/simplepir/` (used by the optional Tiptoe wrapper).

## Prerequisites and Building

### 1. Native library (NGT) and Go (>= 1.24)

PACMANN uses `github.com/yahoojapan/gongt`, which requires `libngt.so` and `NGT/Capi.h`:

```bash
bash setup_pacmann.sh          # builds NGT into $HOME/opt/ngt-amd (no sudo)
```

Ensure Go >= 1.24 is installed (e.g., `/usr/local/go` or `$HOME/opt/go`), then build the Go binaries:

```bash
source go_env.sh
go build -o pir_app ./main.go
go build -o docfetch ./cmd/docfetch
go build -o plain_baselines ./cmd/plain_baselines
```

Run Go unit tests:

```bash
source go_env.sh
go test ./pianopir/... ./bins/... ./diskstore/... ./tree/internal/bm25/...
```

### 2. Python environment

```bash
pip install -r requirements.txt
pip install faiss-cpu          # or faiss-gpu for embedding PCA and k-means clustering
```

For building PILLAR-Tree Lucene indexes (`datasets/prep_tree.sh`, `datasets/prep_tree_ablation.sh`), install **Java 21+** and `pyserini`.

### 3. Optional real-HE baselines (SEAL)

Simulated Tiptoe and Coeus runs need only Python. To build real SEAL-based binaries (`pir_app_tiptoe` with SEAL 4.1.1 and Coeus's `opt2` benchmark with SEAL 3.5.6; requires GCC >= 10):

```bash
./baselines/setup_baselines.sh tiptoe
./baselines/setup_baselines.sh coeus
```

## Running the End-to-End Sweep

`run_PILLAR.sh` runs every stage sequentially on a single machine:

```bash
# Full end-to-end pipeline across default datasets
# (msmarco, scifact, nq, fever, msmarco-v2-25m, msmarco-v2-50m, msmarco-v2)
DATASETS_ROOT=../datasets RESULTS_DIR=../results ./run_PILLAR.sh

# Run a subset of stages and datasets (simulated PIR, capped to 1 config per stage)
./run_PILLAR.sh --datasets "scifact" --stages bins,tree,pacmann --simulate 1 --max-configs 1

# Inspect generated sweep configs without executing
./run_PILLAR.sh --list bins scifact
./run_PILLAR.sh --list tree msmarco
```

### Stages (`--stages s1,s2,...`)

`build`, `prep`, `embed`, `index`, `tree-db`, `bins`, `tree`, `pacmann`, `tiptoe`, `coeus`, `baselines`, `docfetch`, `tree-abl-db`, `tree-abl`, `query-stats`, `plot`.

### Runner options & environment variables

| Option / Env Var | Default | Description |
|---|---|---|
| `--datasets "..."` | all 7 | Space- or comma-separated dataset names (also accepted positionally) |
| `--stages s1,s2,...` | all stages | Comma-separated stages to execute |
| `--list [method] [ds]` | — | Print configs for `bins`, `tree`, `pacmann`, `tiptoe`, `coeus`, or `tree-abl` |
| `--max-configs N` | `0` (all) | Cap configs executed per `(stage, dataset)` |
| `--simulate 0\|1` | `0` | Pass `-simulate` to `pir_app` |
| `--noram 0\|1` | `0` | Pass `-noram` to `pir_app` |
| `--force` | off | Rerun configs even when `metadata.json` already exists |
| `--dry-run` | off | Print commands without running them |
| `DATASETS_ROOT` | `../datasets` | Root containing prepared datasets and indexes |
| `RESULTS_DIR` | `../results` | Output root for run directories |
| `WORKERS` | `$(nproc)` | CPU worker count passed to `-pir-threads` and Python scripts |
| `PIR_APP` | `./pir_app` | Path to the compiled `pir_app` binary |
| `OPT2_BIN` | unset | Optional path to Coeus `matmult/bin/opt2` server-time benchmark |

### Uniform Parameter Grids

Every dataset (`msmarco`, `nq`, `fever`, `msmarco-v2-25m`, `msmarco-v2-50m`, `msmarco-v2`) uses the **exact same** parameter sweep across all methods. The sole exception is **`scifact`**, which uses a smaller sweep and anchor because it contains only **5,183 documents** (vs. 2.7M–138M for the other corpora).

- **PILLAR-Bin** (`bins`): `vec∈{true,false} × binSize × docsPerBin`, plus a `vec0` batch/round sweep pruned only by `vb <= 8*dpb && vb*(vr-1) < 8*dpb && vb <= 2*n/16`.
- **PILLAR-Tree** (`tree`): defined in `tree_sweep_grid.sh` (uniform anchor `B=32, r=32, s=8, L=100, q=4, c=128` plus pool grid and low-target anchor fill; SciFact anchor `B=16, r=8, s=4, L=20, q=8, c=20`).
- **PACMANN** (`pacmann`): 76 identical `(steps, neighb)` pairs on every dataset.
- **Tiptoe** (`tiptoe`): `dpc∈{250,2500,40000} × ma∈{1,2} × bundle∈{40,320} × hint∈{125,500} × prec∈{fp32,fp8,fp1}` on every dataset.
- **Coeus** (`coeus`): `F∈{8192,32768,262144} × tf∈{raw,log,lognorm,bm25}` on every dataset.

## Generating Figures and Tables

```bash
cd plotting

# Figures -> plotting/figures/*.pdf
RESULTS_DIR=../results DATASETS_ROOT=../datasets python3 main.py --plots all       # all|main|appendix|ablation
DATASETS=paper python3 main.py --plots main                                        # MS MARCO + SciFact

# LaTeX summary tables
python3 tables.py
python3 tree_ablation_table.py
```

## `pir_app` CLI Flag Reference

All flags defined in `main.go`, grouped by component.

### Shared flags

| Flag | Default | Description |
|---|---|---|
| `-t` | `bins` | Method: `bins`, `tree`, `pacmann`, `tiptoe`, or `index` (build Bluge index and exit) |
| `-name` | `msmarco` | Dataset name (`msmarco`, `scifact`, `nq`, `fever`, `msmarco-v2`, `msmarco-v2-25m`, `msmarco-v2-50m`) |
| `-dataset` | `../datasets` | Root directory containing datasets and indexes |
| `-n` | `8841823` | Number of documents/vectors in DB |
| `-k` | `10` | Number of results to return |
| `-dim` | `192` | Embedding dimensionality |
| `-max-queries` | `0` | Maximum queries to execute (`0` = all; `tree`, `tiptoe`) |
| `-debug` | `0` | Log verbosity (`-1` errors, `0` info, `1` debug, `2` trace) |
| `-outFile` | `results` | Output filename stem (`<outFile>.json`, `<outFile>_reRank.json`) |
| `-outDir` | `.` | Output directory for JSON results and `metadata.json` |

### Shared PIR flags (`bins`, `tree`, `pacmann`)

| Flag | Default | Description |
|---|---|---|
| `-pir-threads` | `30` | Worker goroutines for BatchPIR partitions |
| `-pir-download-small` | `false` | Download DB in the clear when Piano hints are >= DB size |
| `-pir-chunk-factor` | `2.0` | `ChunkSize = nextPow2 >= factor * sqrt(partition rows)` |
| `-pir-query-budget` | `1.0` | Scale on `sqrt(n) ln(n)` queries between hint refreshes |
| `-simulate` | `false` | Simulate PIR (skip hints and XOR; server timings recorded as `-1`) |
| `-noram` | `false` | Low-RAM mode: mmap PIR DBs, hint tables, and embeddings on disk |
| `-noram-dir` | `temp_storage` | Scratch directory for `-noram` mmap files |
| `-noram-hint-block-mb` | `512` | MB of hint table filled per pass in `-noram` mode |

### PILLAR-Bin flags (`-t bins`)

| Flag | Default | Description |
|---|---|---|
| `-vectors` | `true` | `true` = single DB with embeddings (`vec1`); `false` = ID DB + embedding DB (`vec0`) |
| `-d` | `1` | Extra hash choices per term (`0..d`) |
| `-binSize` | `1000000` | Number of hash bins |
| `-docsPerBin` | `100` | Maximum documents stored per bin |
| `-idBatch` | `0` | `vec0` ID-DB batch size (`0` = `24`) |
| `-vecBatch` | `0` | `vec0` embedding-DB batch size per round (`0` = automatic) |
| `-vecRounds` | `0` | `vec0` embedding-DB rounds per query (`0` = automatic) |
| `-vecOrder` | `rr` | `vec0` candidate order: `rr` (round-robin) or `bin` (term-by-term) |
| `-vecPrune` | `true` | `vec0`: omit documents appearing in no bin from the embedding DB |
| `-maxTerms` | `0` | Keep only the first `N` analyzed query terms (`0` = all) |
| `-save` | `false` | Save constructed bins to `<name>_unigram_DB.csv` |
| `-load` | `false` | Load pre-built bins from `<name>_unigram_DB.csv` |

### PACMANN flags (`-t pacmann`)

| Flag | Default | Description |
|---|---|---|
| `-steps` | `15` | Number of graph traversal steps |
| `-neighb` | `32` | Number of neighbors retrieved per step |

### PILLAR-Tree flags (`-t tree`)

| Flag | Default | Description |
|---|---|---|
| `-index` | `""` | Path to Lucene index directory containing `docmap.bin` |
| `-queries` | `""` | Path to `queries.tsv` (loads sibling `.analyzed.json`) |
| `-B` | `32` | Leaf block size |
| `-r` | `32` | Tree fan-out for Round 1 |
| `-L` | `100` | Beam width for Round 1 |
| `-s` | `8` | Sub-block size for Round 2 |
| `-k_candidates` | `128` | Candidate sub-blocks selected in Round 2 |
| `-k1` | `0.9` | BM25 `k1` parameter (used by `-treeVariant *bm25final`) |
| `-b` | `0.4` | BM25 `b` parameter (used by `-treeVariant *bm25final`) |
| `-precompute` | `false` | Load precomputed Stage 1/2 artifacts |
| `-stage1-data-bin` | `""` | Path to Stage 1 `data.bin` |
| `-stage1-idmap-bin` | `""` | Path to Stage 1 `idmap.bin` |
| `-stage2-data-bin` | `""` | Path to Stage 2 `data.bin` |
| `-stage2-idmap-bin` | `""` | Path to Stage 2 `idmap.bin` |
| `-layout-path` | `""` | Path to `layout.json` |
| `-vocab` | `""` | Path to `stage1_vocab.json` |
| `-scale` | `10.0` | Quantization scale factor |
| `-pir-batch-size` | `1024` | Stage 1/2 BatchPIR batch size |
| `-stage3-batch-size` | `32` | Stage 3 embedding BatchPIR batch size |
| `-doc-embed` | `""` | Path to Stage 3 document embeddings (`.npy`) |
| `-doc-id-map` | `""` | Path to Stage 3 document ID map (`.ids`) |
| `-query-embed` | `""` | Path to Stage 3 query embeddings (`.npy`) |
| `-query-words` | `8` | Fixed query term count `q*` (pad/truncate) |
| `-block-permutation` | `""` | Optional block permutation JSON |
| `-disable-pir` | `false` | Diagnostic: use direct plaintext reads instead of PIR |
| `-strict-pir` | `true` | Verify PIR responses against the local plaintext DB |
| `-cuckoo-load-factor` | `0.4` | Cuckoo table load factor |
| `-cuckoo-hashes` | `2` | Hash functions per Cuckoo key (`2` or `3`) |
| `-cuckoo-key-bytes` | `8` | Key bytes stored per Cuckoo slot (`1..8`) |
| `-ub-bits` | `8` | Bits per Stage 1/2 upper bound (`1..8`) |
| `-cuckoo-max-kicks` | `1000` | Max displacement kicks per Cuckoo insertion |
| `-cuckoo-build-attempts` | `8` | Max full-table Cuckoo rehash attempts |
| `-cuckoo-cache-dir` | `""` | Persistent cache directory for Cuckoo tables |
| `-treeVariant` | `""` | Ablation variant: `[clustered\|random\|kmeans][-bm25final\|-centroid]` |
| `-bm25-dir` | `""` | Directory of postings from `tree/build_bm25_qterms.py` (`*bm25final`) |

### Tiptoe flags (`-t tiptoe`, built with `-tags tiptoe`)

| Flag | Default | Description |
|---|---|---|
| `-tiptoe-dir` | `""` | Preprocessed Tiptoe directory from `baselines/tiptoe/preprocess_tiptoe.py` |
| `-tiptoe-emb-hint-mb` | `500` | Ranking-service hint size target in MB |
| `-tiptoe-url-hint-mb` | `100` | URL-service hint size target in MB |

## License

MIT License — see [LICENSE](LICENSE).
