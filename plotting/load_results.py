"""
Loads every run under g.RESULTS_DIRS (RESULTS_DIR, ':'-separated), falling back to
g.SIMULATED_RESULTS_DIRS for configs that have no real run (see REAL VS SIMULATED), into

    nested_data[method][dataset] = [run, run, ...]

where each run is a flat dict (keys listed under RUN KEYS below). Run
`python load_results.py` for a summary, or
`python load_results.py <folder>` to print one run.

REAL VS SIMULATED
-----------------
With g.FALLBACK_TO_SIMULATED (the default; FALLBACK_TO_SIMULATED=0 turns it off, or pass
fallback_simulated=False), each config is taken from the first place that has a
metadata.json for it: RESULTS_DIRS, the extra baseline dirs, then SIMULATED_RESULTS_DIRS.
run['source'] says which ('real' / 'simulated'). With g.ONLY_SIMULATED (ONLY_SIMULATED=1, or pass
only_simulated=True) only SIMULATED_RESULTS_DIRS and the Tiptoe/Coeus dirs (EXTRA_RESULTS_DIRS, always simulated)
are read: no real runs, no fallback. Simulated runs write -1 for every server
timing, so any negative value is loaded as NaN (total_time, preprocessing_time, ...);
quality, bytes, LAN/WAN and client storage are the same as a real run's. Sub-folders
named like h3_lf0.88/ (msmarco-v2's tree runs with other Cuckoo settings) are read too;
their runs' folder is 'h3_lf0.88/<name>'.

REAL TIMINGS (default)
----------------------
Every run is loaded from the simulated results as above. With g.REAL_TIMINGS (default on) its timing keys
(TIMING_KEYS: total_time, preprocessing_time, maintenance_time, rerank_time, graph_generation_time, and their
_bm25 / _vec / _s1.. splits) are then taken from the real run of the same folder in g.REAL_RESULTS_DIRS (a simulated
x_bound / x_drop folder uses the real folder x, without the BatchPIR suffix, when there is no real x_bound), if that run
says "Simulated": "false"; run['timing_source'] = 'real'. Nothing else comes from the real run. Configs without one
keep NaN and are counted in MISSING_REAL_TIMINGS; require_real_timings(runs) raises MissingRealTimings for a table
that must have them. Tiptoe / Coeus are never touched (quality and communication only).

SERVER TIME IN WAN / LAN (off by default)
-----------------------------------------
With g.SERVER_TIME_IN_NET (default off; SERVER_TIME_IN_NET=1, or pass server_time=True) wan_time and lan_time are
end-to-end: the per-query real server answer time (real TotalAnswerTime / the real run's NumQueries, so the real and
simulated query counts needn't match) is added to both, after the offline phase. Bins / pacmann / tree get it from
REAL TIMINGS; a simulated Tiptoe / Coeus run from its real run (same folder) in REAL_RESULTS_DIRS / EXTRA_RESULTS_DIRS.
A run with no such real run is dropped (NO_SERVER_TIME lists them). The network-only values stay in wan_time_net /
lan_time_net, the added time in server_time; the _s1 / _vec split keys stay network-only.
with_server_time(nested_data) does the same on a copy, so one plot can have it while the rest stay network-only
(what main.py does for plot_pareto_vs_latency).

REAL RUNS PER DATASET (off by default)
--------------------------------------
On the datasets in g.REAL_DATASETS (empty by default; e.g. "scifact msmarco nq fever") the bins / pacmann / tree runs are read from
g.REAL_RESULTS_DIRS (run['source'] = 'real'); a config that has only a simulated run uses that one with
g.REAL_FALLBACK (default), or is left out (REAL_FALLBACK=0), counted in the log either way. RAGAS scores, which exist
on the simulated runs only, are copied onto the real runs of the same configs (g.RAGAS_FROM_SIMULATED). Tree folders in the old pre-November name format (tree_<d>_b.._r.._s.._L.._k10, or tree_grid_ without _c<N>:
an older version of the method) are never taken as real runs. Tiptoe / Coeus get their source from the metadata, wherever they
are stored: 'real' for the real Tiptoe protocol (no TiptoeSimulated) and for Coeus with opt2 server time
(TotalAnswerTime), from run_me.sh REAL=1; 'simulated' otherwise. The real ones take their RAGAS scores from the
simulated copy that run_tiptoe.slurm / run_coeus.slurm moved to results_simulated. Every other dataset (msmarco-v2 and its subsets) keeps its simulated runs. If no REAL_RESULTS_DIRS folder
exists, those datasets fall back to the simulated runs with a warning. REAL_DATASETS="" turns this off.

CURRENT GRID FILTER
-------------------
Off by default (since 2026-12-17: every folder of g.PIR_BATCH_MODE loads). With g.ONLY_CURRENT_GRID
(ONLY_CURRENT_GRID=1, or pass only_grid=True), bins / pacmann / tree folders are only loaded when they are listed in
g.CURRENT_GRID_FILE (plotting/current_grid.txt, with or without the _drop / _bound suffix): the configs run_me.sh's
grids produced when plotting/save_current_grid.sh last ran. Older grids' leftovers and extras (tree_sweep_grid.sh
SWEEP=lowmrr, there only to fill fixed MRR@10 values) are left out, so the regular plots stay readable. The fixed-MRR
scripts (frozen_values.py, fixed_recall.py, plot_fixed_mrr.py) call load_results(only_grid=False)
and get every run; main.py loads everything once and makes the filtered copy with current_grid_only(). Tiptoe and
Coeus are never filtered. A missing grid file turns the filter off (with a warning).

CLIENT STORAGE FILTER
---------------------
With g.FILTER_CLIENT_STORAGE (default on; FILTER_CLIENT_STORAGE=0, or pass
filter_client=False), runs of every method whose client_storage_mb is
>= g.MAX_CLIENT_FRACTION (1.0) x g.EMBED_DB_MB[dataset] (the dataset's embedding file)
are dropped after loading (with g.KEEP_IF_ALL_DROPPED, off by default, a method that would lose every run on a
dataset keeps them all). The count per method/dataset is logged and the dropped runs
are kept in DROPPED[method][dataset]. Datasets missing from EMBED_DB_MB keep all their
runs (with a warning), and so do the datasets in g.CLIENT_FILTER_EXEMPT (default scifact;
CLIENT_FILTER_EXEMPT="" filters it too) and the (method, dataset) pairs in g.CLIENT_FILTER_EXEMPT_PAIRS (default
PILLAR-Tree on NQ).

FOLDERS
-------
One folder per run, e.g. /scratch/dblackle/results/bins_vec0_msmarco_k10_bs100_dpb10/
containing metadata.json (the only file read here), results.json,
results_reRank.json, slurm_name.txt. Folders are created before the run
finishes, so a folder without metadata.json is skipped (counted in the log).

    bins_vec{0|1}_{dataset}_k{K}_bs{BS}_dpb{DPB}[_vb{B}_vr{R}_ib{I}]
        _vb_vr_ib  vec0 client-storage sweep: embedding-DB batch, rounds, ID-DB batch (g.INCLUDE_VEC0_SWEEP;
                 run['vec_sweep'] is True for these, and pu.bins_sweep leaves them out of the bs/dpb ablations)
        vec0     two DBs: BM25 bins DB, then a separate embedding (Vec) DB  -> "2-stage"
        vec1     one single DB holding everything                           -> "1-stage"
    bins_text_{dataset}_k{K}_bs{BS}_dpb{DPB}
        text     one DB of compressed doc text, client BM25 re-rank (-text)  -> vec=2,
                 loaded as more 'bins' runs (vec=2, config text_bs<BS>_dpb<DPB>), only with
                g.INCLUDE_TEXT_BINS = True (default False: skipped)
        dataset  msmarco | scifact
        k        documents returned per query in the final list (10 or 100)
        bs       bin size: number of entries in the DB (same as RealBinSize)
        dpb      docs per bin: documents returned by one entry, so the DB
                 stores bs * dpb documents in total

    pacmann_{dataset}_k{K}_steps{S}_neighb{N}
        steps    rounds of approximate nearest neighbour search before stopping
        neighb   neighbours uncovered per round (used to pick the next hop)

    tree_{dataset}_..._k{K}
        Layout not fixed yet, see parse_tree().

    tiptoe_{dataset}_c{C}[_m{M}][_b{B}][_h{H}]_k{K}[_{P}]
        C        number of k-means clusters (baselines/tiptoe/preprocess_tiptoe.py)
        M        clusters each doc is assigned to (default 2)
        B        bundle size (default 160)
        H        embedding hint MB (default 500)
        P        embedding precision fp16|fp8|fp4|fp2|fp1 (default fp32; simulate_tiptoe.py --precision)

    coeus_{dataset}_k{K}_f{F}[_tf{raw|log|lognorm|bm25}]
        F        keyword dictionary size (baselines/coeus/run_coeus.py)
        tf       term-frequency weighting (default raw)

METADATA.JSON (all values are strings)
-------------
Common to every method:
    ClientStorageMB     size of the client's PIR hint
    CommCostPerBatchKB  KB sent for one batched PIR query
    DBSizeInBytesMB     server DB size (MB, despite the name)
    FailureProbLog2     PIR failure probability, log2
    MRR / Recall        of the final list output by the method. For the
                        methods in g.MRR_FROM_PRE_RERANK (Coeus, Tiptoe) the
                        loaded 'mrr' is MRRPreReRank instead, see parse_common()
    MRRPreReRank / RecallPreReRank
                        before the local rerank (cosine similarity against the
                        query embedding, keep top-k)
    NumQueries          queries in the run, used to make everything per-query
    PreprocessingTime   PIR preprocessing, Go duration ('11.17s'), one-off
    ReRankTime          local rerank time, Go duration, summed over all queries
    TotalAnswerTime     raw computation for all queries, Go duration ('5m36.1s')
    TotalByteSent       bytes up + down over the whole run
    TotalLANTime        simulated LAN time for the whole run, seconds
    TotalWANTime        simulated WAN time for the whole run, seconds
    Faithfulness        (added later) does the LLM stick to the retrieved context
    AnswerRelevancy     (added later) usefulness of the answer itself
                        (rag-eval writes faithfulness / answer_relevancy over every query, or the _q1000 keys for
                        its 1000-query sample; the sample is used when there is no full score and
                        g.RAGAS_SAMPLE_FALLBACK is on: run['rag_sample'] True, run['rag_num_queries'] the count)
                        Confidence intervals of these and MRR / Recall: confidence.py
    Pre*                values from before the run, ignored

Bins only:
    EmptyBins           entries holding no documents
    RealBinSize         entries in the DB (should equal bs in the folder name)
    VocabSize           unique words in the corpus
    Vec*                same meaning as above, but for the embedding DB. Only
                        present for vec0. Totals are main + Vec, e.g. the full
                        LAN time is TotalLANTime + VecTotalLANTime. There is no
                        VecTotalAnswerTime.

Pacmann only:
    GraphGenerationTime graph building, a pacmann-only preprocessing step

Tiptoe only (Tiptoe* keys, see tiptoe/tiptoe.go):
    TiptoeTokenKBPerQuery   offline per-query token (counted in TotalByteSent,
                            not in LAN/WAN time, like PIR preprocessing)
    TiptoeOfflineLANTime / TiptoeOfflineWANTime   network time of those tokens

Coeus only (Coeus* keys, see baselines/coeus/run_coeus.py):
    TotalAnswerTime is only present when Coeus' opt2 benchmark was calibrated.

RUN KEYS
--------
Per query (divided by NumQueries):
    total_time   TotalAnswerTime (s)
    rerank_time  ReRankTime (s)
    lan_time     TotalLANTime (+ VecTotalLANTime) (s)
    wan_time     TotalWANTime (+ VecTotalWANTime) (s)
    comm_kb      TotalByteSent (+ VecTotalByteSent) in KB
Not per query:
    mrr          MRR, or MRRPreReRank for g.MRR_FROM_PRE_RERANK methods
    mrr_reranked MRR as written in metadata.json, whatever the method
    mrr_pre_rerank, recall, recall_pre_rerank, faithfulness,
    answer_relevancy, db_size_mb, client_storage_mb, comm_per_batch_kb,
    failure_prob_log2, preprocessing_time (s, one-off),
    graph_generation_time (s, pacmann only), empty_bins, vocab_size,
    real_bin_size (bins only)
    preproc_count, preproc_kb, preproc_wan_time, preproc_lan_time
                 offline phase (Piano hint refreshes, first preprocessing included): number of full
                 preprocessings, and the KB / WAN s / LAN s it streamed per query (PreprocCount, PreprocBytes,
                 PreprocWANTime, PreprocLANTime; summed over a run's DBs like the other split keys)
                 INCLUDE_PREPROC=1 adds them to wan_time / lan_time / comm_kb (see include_preproc; older tree
                 runs get them from their Stage<N>TotalPreProc counts, older bins / pacmann runs have none)
    pir_rounds   sequential PIR rounds per query: bins 1 (vec1) or 2 (vec0),
                 pacmann = steps, tree = ceil(sum of Stage{N}Rounds / NumQueries)
Split keys (bins only): lan_time, wan_time, comm_kb, db_size_mb,
client_storage_mb and comm_per_batch_kb also exist as <key>_bm25 (main DB)
and <key>_vec (embedding DB). The unsuffixed key is always the total. For
vec1, <key>_vec is 0.
Labels: folder, method, dataset, k, config, num_queries, and per method
vec/bs/dpb (bins) or steps/neighb (pacmann).
Anything missing from metadata.json is NaN, and summarised at the end.
"""

import json
import logging
import math
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import globals as g

log = logging.getLogger('load')

# bins_text_* = the -text mode (compressed doc text in one DB, client BM25 re-rank); parsed as vec=2
# optional _vb<B>_vr<R>_ib<I>: the vec0 client-storage sweep (run_bins_*.slurm add_vec0_sweep: embedding-DB batch,
# rounds, ID-DB batch, round-robin candidates)
BINS_NAME = re.compile(r'^bins_(?:vec(?P<vec>\d)|(?P<text>text))_(?P<dataset>[a-z0-9-]+)_k(?P<k>10)_bs(?P<bs>\d+)_dpb(?P<dpb>\d+)'
                       r'(?:_vb(?P<vb>\d+)_vr(?P<vr>\d+)_ib(?P<ib>\d+)(?:_mt(?P<mt>\d+))?)?$')
PACMANN_NAME = re.compile(r'^pacmann_(?P<dataset>[a-z0-9-]+)_k(?P<k>10)_steps(?P<steps>\d+)_neighb(?P<neighb>\d+)$')
TREE_NAME = re.compile(r'^tree_(?:(?P<grid>grid)_)?(?P<dataset>[a-z0-9-]+)_b(?P<b>\d+)_r(?P<r>\d+)_s(?P<s>\d+)_L(?P<L>\d+)(?:_q(?P<q>\d+))?(?:_c(?P<c>\d+))?_k(?P<k>10)$')
# tree ablation (tree_ablation_grid.sh treeabl_out_dir; the same rule is in slurm_common.sh queued_dirs and
# check_runs.sh). Not in PARSERS: the main loader skips these folders, load_tree_ablation() reads them.
TREEABL_NAME = re.compile(r'^treeabl_(?P<variant>[a-z0-9-]+)_(?P<dataset>[a-z0-9-]+)_b(?P<b>\d+)_r(?P<r>\d+)_s(?P<s>\d+)'
                          r'_L(?P<L>\d+)_q(?P<q>\d+)_c(?P<c>\d+)_k(?P<k>10)$')

CUCKOO_SUBDIR = re.compile(r'^h\d+_lf[0-9.]+$')   # tree results with non-default Cuckoo settings

TREE_STAGES = [1, 2, 3]   # each stage is one PIR DB; totals are the sum over these

DURATION_PART = re.compile(r'(\d+(?:\.\d+)?)(h|ms|µs|μs|us|ns|m|s)')
DURATION_UNITS = {'h': 3600, 'm': 60, 's': 1, 'ms': 1e-3, 'µs': 1e-6, 'μs': 1e-6, 'us': 1e-6, 'ns': 1e-9}


def read_float(meta, key):
    """meta[key] as a float, NaN if missing or unreadable."""
    if key not in meta:
        return math.nan
    try:
        return float(meta[key])
    except (TypeError, ValueError):
        log.warning("could not read %s=%r as a number", key, meta[key])
        return math.nan


def read_seconds(meta, key):
    """Seconds from either a plain number ('34.91') or a Go duration ('5m36.15s', '101ms')."""
    if key not in meta:
        return math.nan
    value = str(meta[key]).strip()
    try:
        return float(value)
    except ValueError:
        pass
    parts = DURATION_PART.findall(value)
    if not parts:
        log.warning("could not read %s=%r as a duration", key, value)
        return math.nan
    return sum(float(num) * DURATION_UNITS[unit] for num, unit in parts)


def read_db_part(meta, n, prefix=''):
    """
    Values reported once per DB. prefix='' reads the main DB, prefix='Vec'
    the embedding DB of a bins vec0 run.
    """
    return {
        'lan_time':          read_seconds(meta, prefix + 'TotalLANTime') / n,
        'wan_time':          read_seconds(meta, prefix + 'TotalWANTime') / n,
        'comm_kb':           read_float(meta, prefix + 'TotalByteSent') / 1024 / n,
        'db_size_mb':        read_float(meta, prefix + 'DBSizeInBytesMB'),
        'client_storage_mb': read_float(meta, prefix + 'ClientStorageMB'),
        'comm_per_batch_kb': read_float(meta, prefix + 'CommCostPerBatchKB'),
        'maintenance_time': read_seconds(meta, prefix + 'MaintainenceTime'),  # all preproc calls
        'preprocessing_time': read_seconds(meta, prefix + 'PreprocessingTime'),  # first call only
        'preproc_rounds': read_float(meta, prefix + 'TotalPreProc'),  # number of calls
        # offline phase (hint refreshes, the first preprocessing included), from PreprocMetrics in the PIR code:
        # NOT in lan_time / wan_time / comm_kb, which are online only. NaN for runs from before 2026-11-16.
        'preproc_count':     read_float(meta, prefix + 'PreprocCount'),            # full preprocessings
        'preproc_kb':        read_float(meta, prefix + 'PreprocBytes') / 1024 / n,  # streamed, per query
        'preproc_wan_time':  read_seconds(meta, prefix + 'PreprocWANTime') / n,     # per query
        'preproc_lan_time':  read_seconds(meta, prefix + 'PreprocLANTime') / n,     # per query
    }

def combine_parts(run, parts):
    """
    Writes one set of per-DB values per part plus their total. `parts` is
    {suffix: {key: value}}, e.g. {'s1': {...}, 's2': {...}, 's3': {...}}.
    run[key] ends up as the sum, run[key_suffix] as that part's own value.
    """
    for key in next(iter(parts.values())):
        for suffix, values in parts.items():
            run[f'{key}_{suffix}'] = values[key]
        run[key] = sum(values[key] for values in parts.values())



def ragas_full(meta):
    """True if the run has RAGAS scores over every query (not just the 1000-query sample)."""
    return any(k in meta for k in ('AnswerRelevancy', 'answer_relevancy', 'Faithfulness', 'faithfulness'))


def read_ragas(meta, camel, snake):
    """A RAGAS score: the full-query one (Camel or snake key), else with g.RAGAS_SAMPLE_FALLBACK the _q1000 sample's."""
    for key in (camel, snake):
        if key in meta:
            return read_float(meta, key)
    if g.RAGAS_SAMPLE_FALLBACK:
        return read_float(meta, snake + '_q1000')
    return math.nan


def parse_common(folder, meta, method):
    """Keys every method shares. Returns None if the run can't be made per-query."""
    n = read_float(meta, 'NumQueries')
    if not n > 0:
        log.error("%s: NumQueries is %r, skipping (can't compute per-query values)",
                  folder, meta.get('NumQueries'))
        return None

    mrr_key = 'MRRPreReRank' if method in g.MRR_FROM_PRE_RERANK else 'MRR'
    run = {
        'folder':             folder,
        'num_queries':        int(n),
        'mrr':                read_float(meta, mrr_key),
        'mrr_reranked':       read_float(meta, 'MRR'),
        'mrr_pre_rerank':     read_float(meta, 'MRRPreReRank'),
        'recall':             read_float(meta, 'Recall'),
        'recall_pre_rerank':  read_float(meta, 'RecallPreReRank'),
        # rag-eval/ragas_eval.py writes Faithfulness / AnswerRelevancy; older runs used the lowercase keys
        'faithfulness':       read_ragas(meta, 'Faithfulness', 'faithfulness'),
        'answer_relevancy':   read_ragas(meta, 'AnswerRelevancy', 'answer_relevancy'),
        'rag_num_queries':    read_float(meta, 'rag_num_queries') if 'rag_num_queries' in meta
                              else read_float(meta, 'rag_num_queries_q1000'),
        'rag_sample':         not ragas_full(meta) and 'answer_relevancy_q1000' in meta,
        'total_time':         read_seconds(meta, 'TotalAnswerTime') / n,
        'rerank_time':        read_seconds(meta, 'ReRankTime') / n,
        'preprocessing_time': read_seconds(meta, 'PreprocessingTime'),   # one-off, not per query
        'failure_prob_log2':  read_float(meta, 'FailureProbLog2'),
    }
    run.update(read_db_part(meta, n))

    if run['mrr'] == 0:
        log.warning("%s: %s is 0", folder, mrr_key)
    if run['comm_kb'] == 0:
        log.warning("%s: TotalByteSent is 0", folder)
    return run


def parse_bins(folder, meta):
    name = BINS_NAME.match(folder)
    if not name:
        if not "k100" in folder:
            log.warning("%s: doesn't match bins_vec<0|1>_<dataset>_k<K>_bs<BS>_dpb<DPB>, skipping", folder)
        return None
    if name['text'] and not g.INCLUDE_TEXT_BINS:
        return None   # bins_text_* runs, see g.INCLUDE_TEXT_BINS
    run = parse_common(folder, meta, 'bins')
    if run is None:
        return None

    vec = 2 if name['text'] else int(name['vec'])
    bs, dpb = int(name['bs']), int(name['dpb'])
    tag = 'text' if vec == 2 else f'vec{vec}'
    sweep = name['vb'] is not None
    if sweep and not g.INCLUDE_VEC0_SWEEP:
        return None
    if name['mt'] is not None and not g.INCLUDE_MAXTERMS:
        return None   # query-term sweep (-maxTerms): only query_terms_table.py reads it
    sweep_tag = f"_vb{name['vb']}_vr{name['vr']}_ib{name['ib']}" if sweep else ''
    if name['mt'] is not None:
        sweep_tag += f"_mt{name['mt']}"
    # text runs (vec=2) are PILLAR-Bin configs like the others (config 'text_bs.._dpb..'); the bs/dpb ablations
    # still keep them apart, since they always ask for vec=0 or vec=1
    run.update(method='bins', dataset=name['dataset'], k=int(name['k']),
               vec=vec, bs=bs, dpb=dpb, config=f'{tag}_bs{bs}_dpb{dpb}{sweep_tag}',
               # vec0 sweep: the batching asked for (VecBatchSize in metadata is what was used: pir_app cuts a batch
               # too big for the embedding DB) and how many candidates per query batch x rounds had no room for
               max_terms=int(name['mt']) if name['mt'] is not None else None,
               queries_truncated=read_float(meta, 'QueriesTruncatedFrac'), query_terms_mean=read_float(meta, 'QueryTermsMean'),
               vec_sweep=sweep, vec_batch=read_float(meta, 'VecBatchSize'), vec_rounds=read_float(meta, 'VecRounds'),
               id_batch=read_float(meta, 'IDBatchSize'), vec_dropped=read_float(meta, 'VecDroppedPerQuery'),
               vec_candidates=read_float(meta, 'VecCandidatesPerQuery'),
               pir_rounds=2 if vec == 0 else 1,   # vec0 queries the BM25 DB, then the Vec DB
               real_bin_size=read_float(meta, 'RealBinSize'),
               empty_bins=read_float(meta, 'EmptyBins'),
               vocab_size=read_float(meta, 'VocabSize'))

    has_vec_keys = 'VecTotalByteSent' in meta
    if vec == 0 and not has_vec_keys:
        log.warning("%s: vec0 run without Vec* keys, totals will be NaN", folder)
    if vec >= 1 and has_vec_keys:
        log.warning("%s: single-DB run has Vec* keys, they are ignored", folder)
    if run['real_bin_size'] != bs:
        log.warning("%s: RealBinSize=%s but folder says bs=%d", folder, meta.get('RealBinSize'), bs)

    # Split into main (BM25) DB and embedding DB; the plain key is the total.
    main = read_db_part(meta, run['num_queries'])
    if vec == 0:
        second = read_db_part(meta, run['num_queries'], prefix='Vec')
    else:
        second = {key: 0.0 for key in main}
    for key in main:
        run[key + '_bm25'] = main[key]
        run[key + '_vec'] = second[key]
        run[key] = main[key] + second[key]

    # est = estimate_client(meta, bs, vec, dpb)
    # run['client_storage_mb_reported'] = run['client_storage_mb']
    # run['client_storage_mb_bm25'] = est['client_mb_best']
    # run['client_storage_mb_low'] = est['client_mb_low'] + run['client_storage_mb_vec']
    # run['client_storage_mb'] = est['client_mb_low'] + run['client_storage_mb_vec']
    # if not est['consistent']:
    #     log.warning("%s: ClientStorageMB/CommCostPerBatchKB don't fit bs=%d, estimate is suspect", folder, bs)
    return run


def parse_pacmann(folder, meta):
    name = PACMANN_NAME.match(folder)
    if not name:
        if not "k100" in folder:
            log.warning("%s: doesn't match pacmann_<dataset>_k<K>_steps<S>_neighb<N>, skipping", folder)
        return None
    run = parse_common(folder, meta, 'pacmann')
    if run is None:
        return None

    steps, neighb = int(name['steps']), int(name['neighb'])
    run.update(method='pacmann', dataset=name['dataset'], k=int(name['k']),
               steps=steps, neighb=neighb, config=f'steps{steps}_neighb{neighb}',
               graph_generation_time=read_seconds(meta, 'GraphGenerationTime'),   # one-off
               pir_rounds=steps)   # one PIR round per graph hop
    return run


def parse_tree(folder, meta):
    """
    Three PIR stages, each with its own DB and its own Stage{N}* keys. The
    end-to-end value is the sum over the stages, and each stage is also kept as
    <key>_s1 / _s2 / _s3 for the stacked latency plot. A missing stage counts
    as 0 (stage 3 is still buggy) and is logged once per run.
    """
    abl = TREEABL_NAME.match(folder)   # tree ablation run (method 'treeabl', run['variant'])
    name = abl or TREE_NAME.match(folder)
    if not name:
        if not "k100" in folder:
            log.warning("%s: doesn't match tree_<dataset>_b<B>_r<R>_s<S>_L<L>[_q<Q>][_c<C>]_k<K>, skipping", folder)
        return None
    run = parse_common(folder, meta, 'tree')
    if run is None:
        return None

    b, r, s, L = int(name['b']), int(name['r']), int(name['s']), int(name['L'])
    # q / c (k_candidates) only appear in newer folder names; keep them in the label so
    # configs that differ only in q or c don't collapse into one point.
    q = int(name['q']) if name['q'] else None
    c = int(name['c']) if name['c'] else None
    config = f'b{b}_r{r}_s{s}_L{L}' + (f'_q{q}' if q is not None else '') + (f'_c{c}' if c is not None else '')
    run.update(method='tree', dataset=name['dataset'], k=int(name['k']),
               b=b, r=r, s=s, L=L, q=q, k_candidates=c, config=config)
    if abl:   # only ablation runs get these keys, so the main data (tree_grid_* runs) is exactly as before
        run.update(candidate_recall=read_float(meta, 'CandidateRecall'),   # recall of the pool before the final rank
                   candidate_pool_size=read_float(meta, 'CandidatePoolSize'))
        run.update(method='treeabl', variant=abl['variant'], tree_mode=meta.get('TreeMode', 'tree'),
                   final_ranker=meta.get('FinalRanker', 'cosine'),
                   centroid_storage_mb=read_float(meta, 'CentroidStorageMB'),
                   config=f"{abl['variant']}_{config}")

    parts, missing = {}, []
    for stage in TREE_STAGES:
        if f'Stage{stage}TotalLANTime' in meta:
            parts[f's{stage}'] = read_db_part(meta, run['num_queries'], prefix=f'Stage{stage}')
        else:
            missing.append(stage)
    if not parts:
        log.error("%s: no Stage* keys at all, skipping", folder)
        return None
    if missing and not (abl and meta.get('TreeMode') == 'centroid' and missing == [1, 2]):   # centroid: no Round 1/2
        log.warning("%s: stage(s) %s missing, counted as 0 in the totals",
                    folder, ', '.join(map(str, missing)))
    if missing:
        zero = {key: 0.0 for key in next(iter(parts.values()))}
        parts.update({f's{stage}': dict(zero) for stage in missing})

    combine_parts(run, {f's{stage}': parts[f's{stage}'] for stage in TREE_STAGES})
    run['preproc_source'] = 'recorded' if not math.isnan(run['preproc_kb']) else None
    if run['preproc_source'] is None:   # older run: rebuild the offline traffic from the refresh counts it did record
        est = tree_preproc_from_counts(meta, run['num_queries'])
        if est:
            run.update(est, preproc_source='tree refresh counts')
    run['pir_rounds'] = tree_pir_rounds(folder, meta, run['num_queries'])
    if run['num_queries'] == 300:
        run['maintenance_time'] = run['maintenance_time'] * 3.9
    return run


def tree_preproc_from_counts(meta, n):
    """
    Offline-phase traffic of a tree run that predates PreprocBytes, from what every tree run records per stage:
    Stage<N>TotalPreProc (full preprocessings, the first included) and Stage<N>DBSizeInBytesMB (DBSize x entry bytes;
    each preprocessing streams it once). Stage 1 is one PIR DB per tree level and both keys are sums over the levels,
    so it is (count / levels) x total size, levels = Stage1Rounds / NumQueries (one round per level per query). That
    charges every level the average count; small levels really refresh more often and big ones less, so Stage 1 is
    approximate (an over-estimate when the levels differ a lot in size). Single-partition refreshes after a hint
    miss were not counted by these runs (rare). Per query values, or None if a stage lacks the keys.
    """
    total, events = 0.0, 0.0
    for stage in TREE_STAGES:
        c, mb = read_float(meta, f'Stage{stage}TotalPreProc'), read_float(meta, f'Stage{stage}DBSizeInBytesMB')
        if f'Stage{stage}TotalLANTime' not in meta:
            continue   # stage not run
        if math.isnan(c) or math.isnan(mb):
            return None
        levels = 1
        if stage == 1:
            r = read_float(meta, 'Stage1Rounds')
            levels = max(1, round(r / n)) if not math.isnan(r) else 1
        total += c / levels * mb * 2 ** 20
        events += c
    return {'preproc_count': events, 'preproc_kb': total / 1024 / n,
            'preproc_wan_time': (total * 8 / 400e6 + events * 0.05) / n,    # pianopir netTime(..., 400, 0.05)
            'preproc_lan_time': (total * 8 / 1000e6 + events * 0.005) / n}  # pianopir netTime(..., 1000, 0.005)


def tree_pir_rounds(folder, meta, n):
    """
    Stage{N}Rounds are totals over the whole run, so the per-query count is
    their sum / NumQueries, rounded up (a query can't do part of a round).
    NaN if no stage reports its rounds.
    """
    keys = [f'Stage{stage}Rounds' for stage in TREE_STAGES if f'Stage{stage}Rounds' in meta]
    if not keys:
        log.warning("%s: no Stage*Rounds keys, pir_rounds is NaN", folder)
        return math.nan
    total = sum(read_float(meta, key) for key in keys)
    return math.nan if math.isnan(total) else math.ceil(total / n)


# m = multi-assign, b = bundle size, h = embedding hint MB (optional, older runs don't have them)
TIPTOE_NAME = re.compile(r'^tiptoe_(?P<dataset>[a-z0-9-]+)_c(?P<c>\d+)(?:_m(?P<m>\d+))?(?:_b(?P<b>\d+))?(?:_h(?P<h>\d+))?_k(?P<k>10)(?:_(?P<prec>fp16|fp8|fp4|fp2|fp1))?$')
COEUS_NAME = re.compile(r'^coeus_(?P<dataset>[a-z0-9-]+)_k(?P<k>10)_f(?P<f>\d+)(?:_tf(?P<tf>raw|lognorm|log|bm25))?$')


def parse_tiptoe(folder, meta):
    name = TIPTOE_NAME.match(folder)
    if not name:
        if "k100" not in folder:
            log.warning("%s: doesn't match tiptoe_<dataset>_c<C>_k<K>, skipping", folder)
        return None
    run = parse_common(folder, meta, 'tiptoe')
    if run is None:
        return None
    c = int(name['c'])
    m, b, h = int(name['m'] or 2), int(name['b'] or 160), int(name['h'] or 500)
    prec = name['prec'] or 'fp32'
    run.update(method='tiptoe', dataset=name['dataset'], k=int(name['k']), c=c, multi_assign=m, bundle=b,
               emb_hint_mb=h, precision=prec,
               config=f'c{c}_m{m}_b{b}_h{h}' + ('' if prec == 'fp32' else f'_{prec}'),
               pir_rounds=2,   # ranking round + URL round (the token is fetched offline)
               token_kb=read_float(meta, 'TiptoeTokenKBPerQuery'),
               offline_wan_time=read_seconds(meta, 'TiptoeOfflineWANTime') / run['num_queries'],
               offline_lan_time=read_seconds(meta, 'TiptoeOfflineLANTime') / run['num_queries'],
               # real protocol run (pir_app_tiptoe, run_me.sh REAL=1) vs simulate_tiptoe.py, wherever it is stored
               _source='simulated' if str(meta.get('TiptoeSimulated', 'false')).lower() == 'true' else 'real')
    return run


COEUS_RESP_CT_BYTES = 8192 * 2 * 2 * 8   # one step-1 response ciphertext (run_coeus.py S1_RESP_CT_BYTES)
COEUS_SCORES_PER_SLOT = 3


def fix_coeus_packing(folder, meta):
    """
    run_coeus.py sizes step 1's download as R = ceil(N/8192) response ciphertexts, but Coeus packs 3 15-bit scores into
    each 46-bit slot (artifact step1/client/split.cpp, bit_masks; paper: ceil(N/3) matrix rows), so the real R is
    ceil(N/(3*8192)). That equals ceil(CoeusR/3) exactly for every N, so the bytes, the LAN/WAN times (linear in bytes)
    and the server DB size are corrected here from CoeusR. MRR/Recall, upload, step 2 and client storage don't depend
    on R. TotalAnswerTime (opt2 at the old R, about 3x too high) is NOT corrected: Coeus server time isn't plotted.
    Returns a corrected copy of meta (meta itself if it has no CoeusR).
    """
    r_old = read_float(meta, 'CoeusR')
    n = read_float(meta, 'NumQueries')
    if math.isnan(r_old) or not n > 0 or int(meta.get('CoeusPacking', 1)) == COEUS_SCORES_PER_SLOT:
        if math.isnan(r_old):
            log.warning("%s: no CoeusR, step-1 download left uncorrected (3x too big)", folder)
        return meta
    r_old = int(r_old)
    r_new = math.ceil(r_old / COEUS_SCORES_PER_SLOT)
    saved = (r_old - r_new) * COEUS_RESP_CT_BYTES   # bytes per query
    fixed = dict(meta)
    fixed['CoeusR'] = r_new
    fixed['CoeusPacking'] = COEUS_SCORES_PER_SLOT
    fixed['CoeusStep1DownBytes'] = r_new * COEUS_RESP_CT_BYTES
    fixed['CommCostPerBatchKB'] = read_float(meta, 'CommCostPerBatchKB') - saved / 1024
    fixed['TotalByteSent'] = read_float(meta, 'TotalByteSent') - saved * n
    fixed['TotalLANTime'] = read_seconds(meta, 'TotalLANTime') - n * saved * 8 / 1000e6   # common.net_time(.., 1000, ..)
    fixed['TotalWANTime'] = read_seconds(meta, 'TotalWANTime') - n * saved * 8 / 400e6    # common.net_time(.., 400, ..)
    fixed['DBSizeInBytesMB'] = read_float(meta, 'DBSizeInBytesMB') * r_new / r_old
    return fixed


def parse_coeus(folder, meta):
    name = COEUS_NAME.match(folder)
    if not name:
        if "k100" not in folder:
            log.warning("%s: doesn't match coeus_<dataset>_k<K>_f<F>, skipping", folder)
        return None
    meta = fix_coeus_packing(folder, meta)
    run = parse_common(folder, meta, 'coeus')
    if run is None:
        return None
    f, tf = int(name['f']), name['tf'] or 'raw'
    run.update(method='coeus', dataset=name['dataset'], k=int(name['k']), f=f, tf=tf, config=f'f{f}_tf{tf}',
               pir_rounds=2,   # encrypted scoring, then metadata PIR
               # with opt2 server time (run_me.sh REAL=1, run_coeus.slurm COEUS_TIMING=1) = a real run
               _source='real' if 'TotalAnswerTime' in meta else 'simulated')
    return run


PARSERS = {'bins': parse_bins, 'pacmann': parse_pacmann, 'tree': parse_tree,
           'tiptoe': parse_tiptoe, 'coeus': parse_coeus}


# ==========================================
# LOADING
# ==========================================

def _load_folder(folder, candidates):
    """
    Reads and parses one run folder. `folder` is relative to a results dir (maybe 'h3_lf0.88/<name>'),
    `candidates` the [(results_dir, source), ...] that have it, best first: the first with a metadata.json wins.
    Returns (status, method_or_None, run_or_None) where status is 'ok', 'not_dir', 'unknown_method',
    'no_metadata', 'bad_json', or 'skipped'. Runs in a worker thread, so it must not touch shared state.
    """
    name = os.path.basename(folder)
    method = name.split('_', 1)[0]
    if method == 'treeabl':   # tree ablation runs stay out of the main data: load_tree_ablation() reads them
        return 'not_dir', None, None
    if method not in PARSERS:
        return ('unknown_method' if any(os.path.isdir(os.path.join(d, folder)) for d, _ in candidates)
                else 'not_dir'), None, None

    for results_dir, source in candidates:
        meta_path = os.path.join(results_dir, folder, 'metadata.json')
        if os.path.exists(meta_path):
            break
    else:
        return 'no_metadata', None, None
    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except json.JSONDecodeError as err:
        log.error("%s (%s): corrupted metadata.json (%s)", folder, results_dir, err)
        return 'bad_json', None, None

    base, batch_mode = split_batch_mode(name)
    run = PARSERS[method](base, meta)   # parsed without the _drop / _bound suffix: the same config keys in every mode
    if run is None:
        return 'skipped', None, None
    run['batch_mode'] = batch_mode
    # simulated runs write -1 for every timing they don't measure: NaN, not a negative per-query time
    for key, value in run.items():
        if isinstance(value, float) and value < 0:
            run[key] = math.nan
    run.update(folder=folder, source=run.pop('_source', source), results_dir=results_dir)
    return 'ok', run.get('method', method), run


OLD_TREE_FORMAT_OK = re.compile(r'^tree_grid_.*_c\d+_k\d+$')   # the current tree folder format (with c = k_candidates)


BATCH_MODE_SUFFIX = re.compile(r'_(drop|bound)$')


def split_batch_mode(name):
    """(name without its BatchPIR mode suffix, mode): 'x_drop' -> ('x', 'drop'), 'x_bound' -> ('x', 'bound'), a name
    without one is a max run (the default, slurm_common.sh PIR_BATCH_MODE). Works on 'h3_lf0.88/<name>' too."""
    m = BATCH_MODE_SUFFIX.search(name)
    return (name[:m.start()], m[1]) if m else (name, 'max')


def wanted_batch_mode(folder):
    """True if g.PIR_BATCH_MODE loads this folder (bins / pacmann / tree only; 'all' loads every mode)."""
    if os.path.basename(folder).split('_', 1)[0] not in g.GRID_METHODS + ('treeabl',):
        return True
    return g.PIR_BATCH_MODE == 'all' or split_batch_mode(folder)[1] == g.PIR_BATCH_MODE


def _folder_dataset(name):
    """dataset of a bins / pacmann / tree folder name, or None"""
    name = split_batch_mode(name)[0]
    for pattern in (BINS_NAME, PACMANN_NAME, TREE_NAME):
        m = pattern.match(name)
        if m:
            return m['dataset']
    return None


def _list_folders(results_dir):
    """Run folders in results_dir, relative to it: the top level plus h<H>_lf<LF>/ sub-folders' contents."""
    out = []
    for name in sorted(os.listdir(results_dir)):
        if CUCKOO_SUBDIR.match(name) and os.path.isdir(os.path.join(results_dir, name)):
            out += [os.path.join(name, sub) for sub in sorted(os.listdir(os.path.join(results_dir, name)))]
        else:
            out.append(name)
    return out


def load_tree_ablation(results_dirs=None, datasets=None):
    """
    The tree ablation's runs (treeabl_* folders, tree_ablation_grid.sh), parsed by parse_tree: a list of run dicts
    with method 'treeabl', 'variant', 'candidate_recall', 'candidate_pool_size', the tree's per-query wan_time etc.
    results_dirs default to g.SIMULATED_RESULTS_DIRS (the ablation is simulated); the first dir with a folder's
    metadata.json wins. datasets: keep only these.
    """
    runs, seen = [], set()
    for results_dir in (results_dirs or g.SIMULATED_RESULTS_DIRS):
        if not os.path.isdir(results_dir):
            log.warning("tree ablation: %s is not a folder, skipped", results_dir)
            continue
        for folder in _list_folders(results_dir):
            if not wanted_batch_mode(folder):   # g.PIR_BATCH_MODE, as load_results
                continue
            name, batch_mode = split_batch_mode(os.path.basename(folder))
            m = TREEABL_NAME.match(name)
            if not m or folder in seen or (datasets and m['dataset'] not in datasets):
                continue
            meta_path = os.path.join(results_dir, folder, 'metadata.json')
            if not os.path.exists(meta_path):
                continue
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
            except json.JSONDecodeError as err:
                log.error("%s: corrupted metadata.json (%s)", meta_path, err)
                continue
            run = parse_tree(name, meta)
            if run is None:
                continue
            for key, value in run.items():   # simulated timings are -1: NaN
                if isinstance(value, float) and value < 0:
                    run[key] = math.nan
            run.update(folder=folder, results_dir=results_dir, source='simulated', batch_mode=batch_mode)
            seen.add(folder)
            runs.append(run)
    return runs


_GRID_CACHE = {}


def current_grid(path=None):
    """Folders (relative to a results dir, e.g. 'h3_lf0.88/tree_grid_...') of g.CURRENT_GRID_FILE, or None if the
    file is missing (then nothing is filtered)."""
    path = path or g.CURRENT_GRID_FILE
    if path not in _GRID_CACHE:
        if not os.path.exists(path):
            log.warning("%s not found: current-grid filter off (bash plotting/save_current_grid.sh writes it)", path)
            _GRID_CACHE[path] = None
        else:
            with open(path) as f:
                _GRID_CACHE[path] = {line.rstrip('\n').split('\t')[2] for line in f
                                     if line.strip() and not line.startswith('#')}
    return _GRID_CACHE[path]


def in_current_grid(folder, grid):
    """True if `folder` is kept by the current-grid filter: not a grid method, or listed in `grid` (the file may name
    it with its _drop / _bound suffix, as check_runs.sh does, or without)."""
    return (grid is None or os.path.basename(folder).split('_', 1)[0] not in g.GRID_METHODS
            or folder in grid or split_batch_mode(folder)[0] in grid)


def current_grid_only(nested_data, grid=None):
    """A copy of nested_data with only the current grid's bins / pacmann / tree runs (the run dicts are shared, not
    copied). For main.py: load once with only_grid=False, give the fixed-MRR plots that, everything else this."""
    grid = current_grid() if grid is None else grid
    out, dropped = {}, Counter()
    for method, per_dataset in nested_data.items():
        out[method] = {}
        for dataset, runs in per_dataset.items():
            keep = [r for r in runs if in_current_grid(r['folder'], grid)]
            dropped[method] += len(runs) - len(keep)
            out[method][dataset] = keep
    if sum(dropped.values()):
        log.info("current-grid filter: left out %s (not in %s)",
                 ', '.join(f'{n} {m}' for m, n in dropped.items() if n), g.CURRENT_GRID_FILE)
    return out


def load_results(results_dirs=None, max_workers=32, simulated_dirs=None, fallback_simulated=None,
                 filter_client=None, only_simulated=None, only_grid=None, server_time=None):
    """
    Reads every folder's metadata.json in `results_dirs` (one path, a list of
    paths, or None for g.RESULTS_DIRS) with a thread pool. With fallback_simulated
    (default g.FALLBACK_TO_SIMULATED), a config with no metadata.json there is read
    from `simulated_dirs` (default g.SIMULATED_RESULTS_DIRS) instead; run['source']
    says which. Loading is I/O-bound (many small file reads, often over a network
    filesystem), so threads give a big speedup despite the GIL: it's released during
    file I/O, and json.load / the parsers only hold it for the small compute part.
    filter_client (default g.FILTER_CLIENT_STORAGE) drops the runs (every method) whose
    client storage reaches the embedding DB size, see filter_client_storage().
    only_simulated (default g.ONLY_SIMULATED) reads `simulated_dirs` and nothing else:
    results_dirs is ignored (the Tiptoe/Coeus EXTRA_RESULTS_DIRS are still read), and a config with no simulated
    run is simply missing (it never falls back to a real run).
    only_grid (default g.ONLY_CURRENT_GRID) loads only the bins / pacmann / tree folders listed in
    g.CURRENT_GRID_FILE, see CURRENT GRID FILTER in the module docstring.
    server_time (default g.SERVER_TIME_IN_NET, off) adds the real per-query answer time to wan_time / lan_time and drops
    runs without one, see include_server_time().
    """
    if results_dirs is None:
        results_dirs = g.RESULTS_DIRS
    elif isinstance(results_dirs, str):
        results_dirs = [d for d in results_dirs.split(os.pathsep) if d]
    if fallback_simulated is None:
        fallback_simulated = g.FALLBACK_TO_SIMULATED
    if simulated_dirs is None:
        simulated_dirs = g.SIMULATED_RESULTS_DIRS
    elif isinstance(simulated_dirs, str):
        simulated_dirs = [d for d in simulated_dirs.split(os.pathsep) if d]
    if only_simulated is None:
        only_simulated = g.ONLY_SIMULATED
    # Tiptoe / Coeus (EXTRA_RESULTS_DIRS) are always simulated runs, so they're read in both modes
    extra = [d for d in g.EXTRA_RESULTS_DIRS if d not in results_dirs and d not in simulated_dirs]
    for d in extra:
        if not os.path.isdir(d):
            log.debug("extra results directory not found, skipped: %s", d)
    extra_sources = [(d, 'simulated') for d in extra if os.path.isdir(d)]
    if only_simulated:
        if not simulated_dirs:
            raise ValueError("only_simulated is on but no simulated results dirs are set (SIMULATED_RESULTS_DIR)")
        sources = [(d, 'simulated') for d in simulated_dirs] + extra_sources
    else:
        sources = [(d, 'real') for d in results_dirs] + extra_sources
        if fallback_simulated:
            sources += [(d, 'simulated') for d in simulated_dirs if d not in results_dirs]
    real_policy = bool(g.REAL_DATASETS)
    if real_policy:
        real_dirs = [d for d in g.REAL_RESULTS_DIRS if os.path.isdir(d)]
        if not real_dirs:
            log.warning("REAL_DATASETS=%s but no REAL_RESULTS_DIRS folder exists (%s): simulated runs used there too",
                        ' '.join(g.REAL_DATASETS), ', '.join(g.REAL_RESULTS_DIRS))
            real_policy = False
        else:
            sources = [(d, 'real') for d in real_dirs if (d, 'real') not in sources] + sources
    log.info("reading results from %s", ', '.join(f'{d} ({src})' for d, src in sources))
    nested_data = {method: {} for method in g.METHOD_ORDER}

    grid = current_grid() if (g.ONLY_CURRENT_GRID if only_grid is None else only_grid) else None
    off_grid = Counter()
    # folder -> [(results_dir, source), ...] in priority order; each folder is loaded once, from the first of these
    # with a metadata.json (a real run beats a simulated one; a real folder without metadata.json falls through)
    other_mode = Counter()   # folders of another BatchPIR mode (g.PIR_BATCH_MODE)
    candidates = {}
    for results_dir, source in sources:
        if not os.path.isdir(results_dir):
            (log.warning if source == 'simulated' else log.error)("results directory does not exist: %s", results_dir)
            continue
        is_extra = (results_dir, source) in extra_sources
        for folder in _list_folders(results_dir):
            # a mixed extra folder (datasets/results) only gives its baselines, see g.EXTRA_METHODS
            if is_extra and g.EXTRA_METHODS and os.path.basename(folder).split('_', 1)[0] not in g.EXTRA_METHODS:
                continue
            if not wanted_batch_mode(folder):
                other_mode[split_batch_mode(folder)[1]] += 1
                continue
            if not in_current_grid(folder, grid):
                off_grid[os.path.basename(folder).split('_', 1)[0]] += 1
                continue
            candidates.setdefault(folder, []).append((results_dir, source))
    if other_mode:
        log.info("PIR_BATCH_MODE=%s: left out %s", g.PIR_BATCH_MODE,
                 ', '.join(f'{n} {m}-mode folders' for m, n in sorted(other_mode.items())))
    if grid is not None:
        log.info("current-grid filter (%s, %d configs): %s", g.CURRENT_GRID_FILE, len(grid),
                 'skipped ' + ', '.join(f'{n} {m} folders not in it' for m, n in sorted(off_grid.items()))
                 if off_grid else 'every bins / pacmann / tree folder is in it')
    if real_policy:   # REAL_DATASETS: real runs only there, simulated runs only elsewhere (grid methods)
        no_real, fallback = Counter(), Counter()
        for folder in list(candidates):
            name = os.path.basename(folder)
            method = name.split('_', 1)[0]
            if method not in g.GRID_METHODS:   # Tiptoe / Coeus: real or not is read from the metadata (parse_tiptoe /
                # parse_coeus); real dirs come first, so a real run beats the simulated copy run_*.slurm moved aside
                candidates[folder] = list(dict.fromkeys((d, 'simulated') for d, _ in candidates[folder]))
                continue
            want = 'real' if _folder_dataset(name) in g.REAL_DATASETS else 'simulated'
            keep = [c for c in candidates[folder] if c[1] == want]
            if want == 'real' and method == 'tree' and not OLD_TREE_FORMAT_OK.search(name):
                no_real['tree (old name format, not used)'] += 1   # pre-November tree method
                del candidates[folder]
                continue
            if not keep and want == 'real' and g.REAL_FALLBACK:
                keep = [c for c in candidates[folder] if c[1] == 'simulated']   # no real run yet: the simulated one
                if keep and os.path.exists(os.path.join(keep[0][0], folder, 'metadata.json')):
                    fallback[f"{method}/{_folder_dataset(name)}"] += 1
            if not keep:
                if want == 'real' and os.path.exists(os.path.join(candidates[folder][0][0], folder, 'metadata.json')):
                    no_real[f"{name.split('_', 1)[0]}/{_folder_dataset(name)}"] += 1
                del candidates[folder]
            else:
                candidates[folder] = keep
        log.info("REAL_DATASETS (%s): bins / pacmann / tree from %s there%s", ' '.join(g.REAL_DATASETS),
                 ', '.join(d for d, s in sources if s == 'real'),
                 ('; left out (simulated run only): ' + ', '.join(f'{n} {k}' for k, n in sorted(no_real.items()))
                  if no_real else '')
                 + ('; simulated run used, no real run yet (REAL_FALLBACK): '
                    + ', '.join(f'{n} {k}' for k, n in sorted(fallback.items())) if fallback else ''))
        LEFT_OUT_NO_REAL.clear()
        LEFT_OUT_NO_REAL.update(no_real)
    jobs = sorted(candidates.items())
    no_metadata, bad_json, skipped = [], [], []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        # pool.map yields results in `jobs` order even though workers finish
        # out of order, so nested_data ends up built deterministically.
        for (folder, _), (status, method, run) in zip(
                jobs, pool.map(lambda job: _load_folder(*job), jobs)):
            if status == 'not_dir':
                continue
            if status == 'unknown_method':
                log.warning("%s: unknown method, skipping", folder)
                continue
            if status == 'no_metadata':
                no_metadata.append(folder)
                continue
            if status == 'bad_json':
                bad_json.append(folder)
                continue
            if status == 'skipped':
                skipped.append(folder)
                continue
            log.debug("loaded %s", folder)
            if method == 'bins-text' and method not in g.METHOD_ORDER:   # g.TEXT_BINS = []
                continue
            nested_data.setdefault(method, {}).setdefault(run['dataset'], []).append(run)

    if real_policy and g.RAGAS_FROM_SIMULATED:
        ragas_from_simulated(nested_data, simulated_dirs)
    if no_metadata:
        log.warning("%d folders have no metadata.json yet, e.g. %s",
                    len(no_metadata), ', '.join(no_metadata[:4]))
    if bad_json or skipped:
        log.warning("%d corrupted, %d skipped: %s", len(bad_json), len(skipped),
                    ', '.join(bad_json + skipped))
    if g.REAL_TIMINGS and not real_policy:
        attach_real_timings(nested_data)
    if g.FILTER_CLIENT_STORAGE if filter_client is None else filter_client:
        filter_client_storage(nested_data)
    exclude_client_storage(nested_data)
    if g.INCLUDE_PREPROC:
        include_preproc(nested_data)
    if g.SERVER_TIME_IN_NET if server_time is None else server_time:
        include_server_time(nested_data)
    print_summary(nested_data)
    return nested_data


LEFT_OUT_NO_REAL = Counter()   # method/dataset -> configs left out by REAL_DATASETS (simulated run only)

# ---- real timings on simulated runs (g.REAL_TIMINGS)
TIMING_KEYS = ('total_time', 'preprocessing_time', 'maintenance_time', 'rerank_time', 'graph_generation_time')
MISSING_REAL_TIMINGS = {}   # 'method/dataset' -> folders with no usable real run (timings NaN)


class MissingRealTimings(RuntimeError):
    pass


def is_timing_key(key):
    return any(key == k or key.startswith(k + '_') for k in TIMING_KEYS)


def _real_timing_run(folder, method, real_dirs):
    """the parsed real run of `folder` (first real dir that has it, "Simulated": "false"), or None. A simulated
    folder with a BatchPIR suffix (x_bound / x_drop) takes its timings from the real run of the same folder name
    without it (x: the real sweep has no suffix), unless a real x_bound / x_drop run exists."""
    names = list(dict.fromkeys((folder, split_batch_mode(folder)[0])))
    for d, name in ((d, n) for n in names for d in real_dirs):
        p = os.path.join(d, name, 'metadata.json')
        if not os.path.exists(p):
            continue
        try:
            meta = json.load(open(p))
        except ValueError:
            continue
        if str(meta.get('Simulated', '')).lower() != 'false':   # simulated, or a pre-November run that doesn't say
            continue
        run = PARSERS[method](split_batch_mode(os.path.basename(name))[0], meta)
        if run:
            return run
    return None


def attach_real_timings(nested_data, real_dirs=None):
    """g.REAL_TIMINGS: copy TIMING_KEYS (and their split keys) from the real run of the same folder onto every
    simulated bins / pacmann / tree run; run['timing_source'] = 'real'. Fills MISSING_REAL_TIMINGS."""
    real_dirs = [d for d in (real_dirs or g.REAL_RESULTS_DIRS) if os.path.isdir(d)]
    MISSING_REAL_TIMINGS.clear()
    if not real_dirs:
        log.warning("REAL_TIMINGS: no REAL_RESULTS_DIRS folder (%s), timings stay NaN", ', '.join(g.REAL_RESULTS_DIRS))
        return
    runs = [r for m in g.GRID_METHODS for rs in nested_data.get(m, {}).values() for r in rs
            if r.get('source') == 'simulated']
    with ThreadPoolExecutor(max_workers=32) as pool:
        found = list(pool.map(lambda r: _real_timing_run(r['folder'], r['method'], real_dirs), runs))
    got = Counter()
    for r, real in zip(runs, found):
        key = f"{r['method']}/{r['dataset']}"
        if real is None:
            MISSING_REAL_TIMINGS.setdefault(key, []).append(r['folder'])
            continue
        for k, v in real.items():
            if is_timing_key(k):
                r[k] = v if not (isinstance(v, float) and v < 0) else math.nan
        r['timing_source'] = 'real'
        got[key] += 1
    keys = sorted(set(got) | set(MISSING_REAL_TIMINGS))
    log.info("REAL_TIMINGS: timings from the real runs (%s) for %s", ', '.join(real_dirs),
             ', '.join(f"{k} {got[k]}/{got[k] + len(MISSING_REAL_TIMINGS.get(k, []))}" for k in keys) or 'no run')


def require_real_timings(runs, what=''):
    """raise MissingRealTimings (listing the folders) unless every run has real timings"""
    missing = [r['folder'] for r in runs if r.get('method') in g.GRID_METHODS and r.get('timing_source') != 'real'
               and r.get('source') != 'real']
    if missing:
        raise MissingRealTimings(f"{what or 'these runs'}: no real run (needed for compute / preprocessing time) for "
                                 f"{len(missing)} config(s); run them with REAL=1: " + ', '.join(sorted(missing)))


def ragas_from_simulated(nested_data, simulated_dirs):
    """g.RAGAS_FROM_SIMULATED: a real run with no RAGAS scores takes them from the simulated run of the same folder
    (they were only computed on the simulated runs). Sets run['rag_from'] = 'simulated' and run['rag_dir']."""
    filled = Counter()
    for method, per_dataset in nested_data.items():
        for runs in per_dataset.values():
            for r in runs:
                if r.get('source') != 'real' or not all(math.isnan(r.get(k, math.nan)) for k in ('faithfulness', 'answer_relevancy')):
                    continue
                for d in simulated_dirs:
                    p = os.path.join(d, r['folder'], 'metadata.json')
                    if not os.path.exists(p):
                        continue
                    try:
                        meta = json.load(open(p))
                    except ValueError:
                        break
                    faith = read_ragas(meta, 'Faithfulness', 'faithfulness')
                    rel = read_ragas(meta, 'AnswerRelevancy', 'answer_relevancy')
                    if math.isnan(faith) and math.isnan(rel):
                        break
                    r.update(faithfulness=faith, answer_relevancy=rel, rag_from='simulated',
                             rag_dir=os.path.join(d, r['folder']),
                             rag_num_queries=read_float(meta, 'rag_num_queries') if 'rag_num_queries' in meta
                             else read_float(meta, 'rag_num_queries_q1000'),
                             rag_sample=not ragas_full(meta) and 'answer_relevancy_q1000' in meta)
                    filled[f"{method}/{r['dataset']}"] += 1
                    break
    if filled:
        log.info("RAGAS scores taken from the simulated runs of the same configs (RAGAS_FROM_SIMULATED): %s",
                 ', '.join(f'{n} {k}' for k, n in sorted(filled.items())))

# ---- server computation inside WAN / LAN (g.SERVER_TIME_IN_NET)
NO_SERVER_TIME = {}   # 'method/dataset' -> folders dropped by include_server_time (no real TotalAnswerTime)


def _real_answer_time(r, real_dirs):
    """per-query real answer time (s) for run r, or NaN. A real run uses its own; a simulated bins / pacmann / tree run
    the one attach_real_timings() copied from its real run; a simulated Tiptoe / Coeus run looks for its real run
    (same folder, parser says 'real') in real_dirs. Per query = TotalAnswerTime / that run's own NumQueries, so the
    real and simulated sweeps may use different query counts."""
    t = r.get('total_time', math.nan)
    if r.get('source') == 'real' or r.get('timing_source') == 'real':
        return t
    if r.get('method') in g.GRID_METHODS:
        return math.nan
    for d in real_dirs:
        p = os.path.join(d, r['folder'], 'metadata.json')
        if not os.path.exists(p):
            continue
        try:
            meta = json.load(open(p))
        except ValueError:
            continue
        real = PARSERS[r['method']](os.path.basename(r['folder']), meta)
        if real and real.get('_source') == 'real' and real.get('total_time', -1) >= 0:
            r['timing_source'] = 'real'
            r['total_time'] = real['total_time']
            return real['total_time']
    return math.nan


def include_server_time(nested_data, real_dirs=None):
    """g.SERVER_TIME_IN_NET: wan_time / lan_time += the per-query real server answer time (see _real_answer_time), so
    both are end-to-end latencies. Network-only values are kept as wan_time_net / lan_time_net, the answer time added
    as server_time. Runs with no real answer time are dropped and listed in NO_SERVER_TIME."""
    if real_dirs is None:
        real_dirs = list(dict.fromkeys(g.REAL_RESULTS_DIRS + g.EXTRA_RESULTS_DIRS))
    real_dirs = [d for d in real_dirs if os.path.isdir(d)]
    if not g.REAL_TIMINGS and not g.REAL_DATASETS:
        log.warning("SERVER_TIME_IN_NET with REAL_TIMINGS=0: simulated PILLAR / PACMANN runs have no real answer "
                    "time, so they are all dropped")
    NO_SERVER_TIME.clear()
    jobs = [(method, runs) for method, per_dataset in nested_data.items() for runs in per_dataset.values()]
    flat = [r for _, runs in jobs for r in runs]
    with ThreadPoolExecutor(max_workers=32) as pool:
        times = list(pool.map(lambda r: _real_answer_time(r, real_dirs), flat))
    times = {id(r): t for r, t in zip(flat, times)}
    kept = Counter()
    for method, runs in jobs:
        keep = []
        for r in runs:
            t = times[id(r)]
            if not (isinstance(t, (int, float)) and t >= 0):   # NaN or missing
                NO_SERVER_TIME.setdefault(f"{method}/{r['dataset']}", []).append(r['folder'])
                continue
            for key in ('wan_time', 'lan_time'):
                r[key + '_net'] = r[key]
                r[key] = r[key] + t
            r['server_time'] = t
            keep.append(r)
            kept[f"{method}/{r['dataset']}"] += 1
        runs[:] = keep
    keys = sorted(set(kept) | set(NO_SERVER_TIME))
    log.info("SERVER_TIME_IN_NET: real answer time added to WAN / LAN (kept / dropped, no real run): %s",
             ', '.join(f"{k} {kept[k]}/{len(NO_SERVER_TIME.get(k, []))}" for k in keys) or 'no run')


def with_server_time(nested_data, real_dirs=None):
    """A copy of nested_data (each run dict copied too, so the original stays network-only) with include_server_time()
    applied: wan_time / lan_time end-to-end, runs with no real answer time dropped. For turning SERVER_TIME_IN_NET on
    for one plot only, e.g. main.py's plot_pareto_vs_latency. Data loaded with it on already is returned unchanged."""
    if any('server_time' in r for per_dataset in nested_data.values() for runs in per_dataset.values() for r in runs):
        return nested_data
    copy = {method: {dataset: [dict(r) for r in runs] for dataset, runs in per_dataset.items()}
            for method, per_dataset in nested_data.items()}
    include_server_time(copy, real_dirs)
    return copy


PREPROC_METHODS = ('bins', 'pacmann', 'tree')   # the Piano-based methods (hint refreshes); Coeus has no offline
                                                 # phase, Tiptoe's per-query token is handled in include_preproc too


def include_preproc(nested_data, missing=None):
    """g.INCLUDE_PREPROC: wan_time / lan_time / comm_kb += the offline phase (preproc_wan_time / preproc_lan_time /
    preproc_kb, per query, the first preprocessing included). The online-only values are kept as wan_time_online,
    lan_time_online, comm_kb_online; the _bm25 / _vec / _s1.. split keys stay online-only. A Piano run with no
    offline numbers (older PILLAR-Bin / PACMANN) is dropped (missing='drop', g.PREPROC_MISSING) or kept online-only
    ('keep'), and counted in the log either way. Tiptoe gets its per-query token the same way, see
    _include_tiptoe_token(). Coeus has no offline phase and is left as it is."""
    missing = missing or g.PREPROC_MISSING
    _include_tiptoe_token(nested_data, missing)
    for method in PREPROC_METHODS:
        for dataset, runs in nested_data.get(method, {}).items():
            keep, lacking, sources = [], 0, Counter()
            for r in runs:
                if not math.isnan(r.get('preproc_kb', math.nan)):
                    for key, extra in (('wan_time', 'preproc_wan_time'), ('lan_time', 'preproc_lan_time'),
                                       ('comm_kb', 'preproc_kb')):
                        r[key + '_online'] = r[key]
                        r[key] = r[key] + r[extra]
                    r['preproc_included'] = True
                    sources[r.get('preproc_source') or 'recorded'] += 1
                    keep.append(r)
                else:
                    lacking += 1
                    r['preproc_included'] = False
                    if missing == 'keep':
                        keep.append(r)
            if lacking:
                log.warning("%s/%s: %d of %d runs have no offline-phase numbers (run before 2026-11-16): %s",
                            method, dataset, lacking, len(runs),
                            'dropped (PREPROC_MISSING=keep keeps them online-only)' if missing != 'keep'
                            else 'kept with online-only WAN / LAN / comm')
            if sources:
                log.info("%s/%s: offline phase added to WAN / LAN / comm for %d runs (%s)", method, dataset,
                         sum(sources.values()), ', '.join(f'{n} from {s}' for s, n in sources.items()))
            runs[:] = keep


def _include_tiptoe_token(nested_data, missing):
    """Tiptoe's offline phase is one token per query (TiptoeOfflineWANTime / TiptoeOfflineLANTime). Its bytes are
    already in TotalByteSent (tiptoe/tiptoe.go), so comm_kb is unchanged and only WAN / LAN get the token time.
    comm_kb_online is comm_kb minus the token, so *_online means the same for every method. A run without the
    token keys is dropped or kept online-only, like the Piano runs in include_preproc()."""
    for dataset, runs in nested_data.get('tiptoe', {}).items():
        keep, lacking = [], 0
        for r in runs:
            if r.get('preproc_included'):   # already done (include_preproc called twice)
                keep.append(r)
                continue
            wan, lan = r.get('offline_wan_time', math.nan), r.get('offline_lan_time', math.nan)
            if math.isnan(wan) or math.isnan(lan):
                lacking += 1
                r['preproc_included'] = False
                if missing == 'keep':
                    keep.append(r)
                continue
            r['wan_time_online'], r['lan_time_online'] = r['wan_time'], r['lan_time']
            r['wan_time'] += wan
            r['lan_time'] += lan
            token = r.get('token_kb', math.nan)
            r['comm_kb_online'] = r['comm_kb'] - token if not math.isnan(token) else math.nan
            r['preproc_included'] = True
            keep.append(r)
        if lacking:
            log.warning("tiptoe/%s: %d of %d runs have no TiptoeOffline*Time: %s", dataset, lacking, len(runs),
                        'dropped (PREPROC_MISSING=keep keeps them online-only)' if missing != 'keep'
                        else 'kept with online-only WAN / LAN')
        added = sum(r['preproc_included'] for r in keep)
        if added:
            log.info("tiptoe/%s: per-query token added to WAN / LAN for %d runs (its bytes were already in comm)",
                     dataset, added)
        runs[:] = keep


def exclude_client_storage(nested_data, methods=None):
    """client_storage_mb -> NaN for g.STORAGE_EXCLUDE_METHODS (the reported value is kept as client_storage_mb_reported),
    so client-storage plots and tables leave those methods out while every other metric keeps them."""
    methods = g.STORAGE_EXCLUDE_METHODS if methods is None else methods
    for method in methods:
        n = 0
        for runs in nested_data.get(method, {}).values():
            for r in runs:
                r['client_storage_mb_reported'] = r.get('client_storage_mb', math.nan)
                r['client_storage_mb'] = math.nan
                n += 1
        if n:
            log.info("%s: client storage left out of the comparisons (%d runs; STORAGE_EXCLUDE_METHODS=\"\" keeps it)",
                     method, n)


DROPPED = {}   # method -> dataset -> runs the client storage filter took out (so reports can say what it hid)
DROPPED_BINS = DROPPED.setdefault('bins', {})   # same dict as DROPPED['bins'], for the older reports


def filter_client_storage(nested_data, fraction=None):
    """Drops runs of every method with client_storage_mb >= fraction x the dataset's embedding DB (g.EMBED_DB_MB),
    in place. Runs before exclude_client_storage(), so the reported value is what is compared. The dropped runs are
    kept in DROPPED[method][dataset]."""
    fraction = g.MAX_CLIENT_FRACTION if fraction is None else fraction
    for method, per_dataset in nested_data.items():
        for dataset, runs in per_dataset.items():
            if dataset in g.CLIENT_FILTER_EXEMPT or (method, dataset) in g.CLIENT_FILTER_EXEMPT_PAIRS:
                continue
            limit = g.EMBED_DB_MB.get(dataset)
            if limit is None:
                log.warning("%s/%s: no embedding DB size in g.EMBED_DB_MB, client storage filter not applied",
                            method, dataset)
                continue
            limit *= fraction
            # NaN client storage compares False, so those runs are kept
            keep = [r for r in runs if not r.get('client_storage_mb', math.nan) >= limit]
            if runs and not keep and g.KEEP_IF_ALL_DROPPED:   # the filter would wipe out this method on this dataset: keep all of its runs
                log.info("%s/%s: all %d runs have client storage >= %.1f MB (%.2f x the %.1f MB embedding DB), "
                         "filter not applied so the method stays in", method, dataset, len(runs), limit, fraction,
                         g.EMBED_DB_MB[dataset])
                DROPPED.setdefault(method, {})[dataset] = []
                continue
            DROPPED.setdefault(method, {})[dataset] = [r for r in runs if r.get('client_storage_mb', math.nan) >= limit]
            if len(keep) < len(runs):
                log.info("%s/%s: dropped %d of %d runs with client storage >= %.1f MB (%.2f x the %.1f MB embedding DB)",
                         method, dataset, len(runs) - len(keep), len(runs), limit, fraction, g.EMBED_DB_MB[dataset])
            runs[:] = keep


def print_summary(nested_data):
    """One line per method/dataset: run count (real / simulated), k values, and keys that are NaN."""
    for method, per_dataset in nested_data.items():
        if not per_dataset:
            log.warning("%s: no runs loaded", method)
        for dataset, runs in sorted(per_dataset.items()):
            ks = sorted({r['k'] for r in runs})
            src = Counter(r.get('source', 'real') for r in runs)
            nan_counts = Counter(key for r in runs for key, value in r.items()
                                 if isinstance(value, float) and math.isnan(value))
            missing = ', '.join(f'{key} ({n})' for key, n in nan_counts.most_common(8))
            log.info("%-8s %-15s %4d runs (%d real, %d simulated), k=%s%s", method, dataset, len(runs),
                     src['real'], src['simulated'], ks, f" | NaN: {missing}" if missing else "")


def find_run(nested_data, folder):
    """The run loaded from `folder`, or None. Handy for filling in hand-picked values."""
    for per_dataset in nested_data.values():
        for runs in per_dataset.values():
            for run in runs:
                if run['folder'] == folder:
                    return run
    return None


if __name__ == '__main__':
    g.setup_logging()
    data = load_results()
    for name in sys.argv[1:]:
        found = find_run(data, name)
        if found is None:
            print(f"{name}: not loaded")
            continue
        print(f"\n{name}")
        for key, value in found.items():
            print(f"  {key:<24} {value}")
