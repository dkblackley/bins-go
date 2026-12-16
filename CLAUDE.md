# bins-go: guide for Claude

PIR (private information retrieval) document-retrieval experiments for the PILLAR paper: two PILLAR methods (Bin,
Tree) and the baselines they are compared against, run as large parameter grids on the GMU Hopper cluster (slurm) and
plotted for the paper and rebuttal. `README.md` is the detailed manual (section numbers below refer to it); this file
is the map.

@AGENT.md

## Rules (also in AGENT.md)
- Commit locally, never `git push`.
- Hopper (`ssh hopper`, repo at `/scratch/dblackle/bins-go`) is read-only for agents: read files and logs, run nothing
  (no sbatch/squeue/sacct, no check_runs.sh/run_me.sh/run_all.sh, not even `DRY_RUN=1`), change nothing. Give the user
  the command instead.
- Baselines: the default (simulated) runs measure quality + communication only. Server time comes only from the real
  runs that `run_me.sh REAL=1` queues (2026-12-01): the real Tiptoe protocol (`run_tiptoe.slurm MODE=real`,
  `pir_app_tiptoe`) and Coeus with its `opt2` kernel (`run_coeus.slurm COEUS_TIMING=1`), never on msmarco-v2*. Never
  add `simplepir_bench` / `--bench-bin` back, and keep `--opt2-bin` out of the simulated path.
- Don't commit `pir_app` (machine-specific rpath).

## The methods
One Go binary, `pir_app` (`main.go`), runs every Piano-PIR method with `-t <method>`:

| method | paper name | code | slurm grid |
|---|---|---|---|
| `bins` | PILLAR-Bin | `bins/` (keyword bins, Bluge index), PIR in `pianopir/` | `run_bins_high.slurm` / `run_bins_low.slurm` |
| `tree` | PILLAR-Tree | `tree/` (Go in `tree/internal`, artifacts via `tree/build_tree_artifacts.py`), PIR in `pir-old/` | `run_tree_pir_old.slurm`, grid in `tree_sweep_grid.sh` |
| `pacmann` | PACMANN baseline | `Pacmann/` (NGT graph, cgo) | `run_pacmann.slurm` |
| `tiptoe` | Tiptoe baseline | `tiptoe/`, `baselines/tiptoe/` (built with `-tags tiptoe`) | `run_tiptoe*.slurm` |
| `coeus` | Coeus baseline | Python, `baselines/` | `run_coeus.slurm` |

Non-private BM25/dense/hybrid reference numbers: `baselines.py` (README 7.3). Client-hint sizes: `pirhint/`.
Low-RAM mode (`-noram`): `diskstore/` + `pianopir/noram.go`. `-simulate` skips hints and XOR: same answers, MRR,
bytes, LAN/WAN and client storage, but server timings are -1. **Simulated low-RAM runs are the default since 2026-11-10.**

## Running things (README 5)
- `datasets/run_all.sh <datasets>`: the whole pipeline, stage by stage (prep, embed, tree-db, bins-index, bins,
  pacmann, tree, tiptoe, coeus; `STAGES=...` picks some). It plans each config's memory/time and submits one job
  array per bucket. It skips configs that already have a `metadata.json` or are already queued.
  On msmarco-v2* only (`THROTTLE_DATASETS`, since 2026-12-04; other datasets run unthrottled),
  at most `TREE_MAX_RUNNING=8` tree(+ablation) and `PACMANN_MAX_RUNNING=8` PACMANN tasks run at once in total (each
  array gets `%N` and waits, afterany, on the previous array of its kind, including ones already queued).
- `run_sim_noram.sh` = `run_all.sh` with `SIMULATE=1 NORAM=1`. It does **not** `git pull`.
- `run_me.sh`: what the user runs after every fix. It pulls, fixes exec bits, rebuilds `pir_app` if needed, resubmits
  crashed and not-started configs with fresh estimates, cleans caches, and moves the "since" mark. `REAL=1` gives real runs.
  Every tree job also runs `clean_caches.sh` when it ends (`CLEAN_ONLY=tree`), and every bins job runs it
  (`CLEAN_ONLY=bins`) to delete the dataset's Bluge index once all bins runs finish (`run_all.sh` rebuilds it if
  needed again). `FORCE=1 DO_IT=1 bash clean_caches.sh` wipes all program-built caches (`cuckoo_cache*`, `pac`,
  `temp_storage`, Bluge `index_*`; add `INCLUDE_TREE_DB=1` to also wipe `data/*_tree`).
- `check_runs.sh`: read-only status (queue, failed jobs, done/queued/crashed per method and dataset, common errors).
  It writes `logs/check/<timestamp>/<method>_<dataset>_not_done.tsv`; read those on hopper instead of running it.
  `EXPECTED_ONLY=1` lists every config the grids produce (works locally with `module` stubbed; see
  `plotting/save_current_grid.sh`).
- Resource model: `slurm_common.sh` has the dataset sizes, the usage log (`$RESULTS_DIR/resource_usage.tsv`, one
  line per finished/failed run), and the estimates (`estimate_resources`, `_estimate_resources`, `bins_model`,
  `bins_sim_noram_model`). A measured run replaces the model. An OOM is logged at 1.5x so the retry asks for more.
  For tree, a config never measured on a dataset asks for at least that shape's smallest run there.
- Local runs: `run_scifact_local.sh`, `datasets/run_local.sh`, `local_run_go_simulated.sh` (README 6).

## Where to change what
- **Bins grid**: `BS_LIST` / `DPB_LIST` / `BINS_VECS` near the top of `run_bins_high.slurm` **and**
  `run_bins_low.slurm` (keep them identical). The vec0 sweep is `vec0_sweep_param`. `LEAN_GRID` (in `run_me.sh`,
  `check_runs.sh`, `clean_caches.sh`) picks the grid of every method: `union` (default since 2026-12-16) is one grid
  for every dataset, the union of the per-dataset lean values; `1` is the per-dataset lean grid (`bins_lean_bs` /
  `bins_lean_dpb`); `0` the full legacy grid. `union` and `1` drop `text`, `maxterms`, and cells over `EMBED_DB_MB`
  (`bins_exceeds_embed_db`); in `union`, scifact keeps its own vec0 sweep as an extra.
- **Datasets**: the defaults are scifact msmarco nq fever msmarco-v2-25m msmarco-v2-50m msmarco-v2. dbpedia-entity
  was dropped on 2026-12-16 (still runs when named).
- **Tree grid**: `tree_sweep_grid.sh` (B r s L q c). `SWEEP=legacy|oat|grid|lowmrr|all|lean|union` (`union` is default via
  `run_me.sh` `LEAN_GRID=union`: the lean values of every big dataset together, lowmrr on msmarco-v2 too; `lean`:
  per-dataset active shapes + anchor `lowmrr` without `q=1`). `lowmrr` holds extra
  configs only for the fixed-MRR plots. `c` is clamped to `L*B/s`. `--count` / `--list` / `--mem` inspect it.
  `tree/SWEEP.md` explains it. MRR knobs: q > L > c, while B/r/s barely matter.
- **Tree doc order**: `tree_main_order` (`slurm_common.sh`). The default is k-means on generic-layout datasets (since
  2026-12-04), with artifacts in `data/<d>_tree/abl/kmeans/` built by `prep_tree.sh`. `TREE_ORDER=main` gives corpus
  order. scifact keeps the collaborator's order (README 4.2).
- **Tree ablation** (reviewer item 4): `tree_ablation_grid.sh` (variants, sweep), stages `tree-abl-db` / `tree-abl`,
  folders `treeabl_<variant>_...`, table `plotting/tree_ablation_table.py` (README 5.5b).
- **PACMANN grid**: a `case` in `run_pacmann.slurm` (`PACMANN_GRID`, `g4` legacy / `g5` lean via `LEAN_GRID=1` / `g6` union via `LEAN_GRID=union`, the default; old grids are kept so queued
  jobs can still be decoded).
- **New dataset**: `GetDatasets` in `main.go` (only if the layout isn't generic), `baselines/common.py`
  `DATASETS`, `DATASET_EMBEDS` in `baselines/tiptoe/preprocess_tiptoe.py`, and `DATASET_SIZES` in `slurm_common.sh`
  (README 9).
- **Memory/time estimates, buckets, partitions**: `slurm_common.sh`.
- **BatchPIR mode** (`pianopir/constant_work.go`, `pir_app -pir-batch-mode`, slurm `PIR_BATCH_MODE`): `drop` (default
  in `run_me.sh`, `check_runs.sh`, `clean_caches.sh`, and `plotting/globals.py` since 2026-12-15: PACMANN's
  constant-work partial batch retrieval, folders end in `_drop`), `max` (every run before 2026-12-12, old folder names
  with no suffix, kept intact) or `bound` (public bound, `_bound`). Override with `BATCH_MODES=...` / `PIR_BATCH_MODE=...`
  (`all` in the loader for mode comparisons, `run['batch_mode']`). In the plotting loader, real timings for a `_drop` /
  `_bound` folder come from the real run's folder without the suffix.
- **Result folder names**: README 7.1. The same names are rebuilt in `queued_dirs` (`slurm_common.sh`),
  `check_runs.sh` and `plotting/load_results.py`, so change all of them together.
- **Metrics written per run**: `main.go` (`calcMRR`, `calcRecall`, metadata) → `metadata.json`.

## Results and plotting (README 7)
- Each config writes one folder: `metadata.json` holds every metric (MRR, Recall, ClientStorageMB, TotalByteSent,
  TotalLAN/WANTime, ...), plus `results*.json` with the per-query answers. No `metadata.json` means crashed or unfinished.
- Roots: real runs go to `/scratch/dblackle/results`, simulated runs to `/scratch/dblackle/results_simulated`.
  Locally, results are rsync'd to `../../../datasets/results_simulated`, which the loader reads by default.
  Rsync only `metadata.json` + `results*.json`; see the top of `local_run_go_simulated.sh`.
- `plotting/`: `globals.py` holds every setting and env flag (datasets, methods, colours, filters).
  `load_results.py` loads the results into `{method: {dataset: [runs]}}`. `main.py` makes every figure; comment
  lines in or out there. Each `plot_*.py` also runs alone.
- Loader filters, all on by default:
  - `ONLY_SIMULATED`.
  - The client-storage filter (`FILTER_CLIENT_STORAGE`).
  - `ONLY_CURRENT_GRID`: only configs in `plotting/current_grid.txt` load. Regenerate the file with
    `bash plotting/save_current_grid.sh` when a grid change should show up everywhere.
  - The fixed-MRR scripts (`plot_fixed_mrr.py`, `fixed_recall.py`, `frozen_values.py`) and `main.py`'s
    `all_data` pass `only_grid=False`, so they see every run.
- Rebuttal/camera-ready outputs: `rebuttal_final.py`, `plot_fixed_mrr.py` (`TARGETS` per dataset, ±0.01 window),
  `plot_fixed_storage.py`, `scale_v2.py`.

## Gotchas (README 9)
- `build.sh` deletes old bins/pacmann results. Use `run_me.sh` to rebuild without deleting.
- There are three different default dataset roots (`../datasets`, `../../datasets`, `../../../datasets`). Set
  `DATASETS_ROOT` when in doubt.
- msmarco-v2 (full) tree uses Cuckoo `h3_lf0.88`, so its results sit under `h3_lf0.88/`.
- The bins Bluge index was rebuilt on 2026-11-13 with stemming. Bins results from before then are stale.
- Go 1.24. Only PACMANN needs cgo, while bins/tree build with `CGO_ENABLED=0`. Tests: `go test ./bins/ ./pianopir/
  ./pirhint/` (the Go packages with `_test.go` files).
