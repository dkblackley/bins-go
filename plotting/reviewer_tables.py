"""
The numbers behind the reviewer's tables (must-have items 1-3, would-strengthen items 5-6), printed as LaTeX
(booktabs) tables, each followed by the config and folder behind every cell so any number can be traced back.

    python reviewer_tables.py                  # every table
    python reviewer_tables.py --table 1 2      # some of them: 1, 1b, 2, 3, 5, 6
    python reviewer_tables.py --scan           # also: who wins at every "natural" MRR@10 (multiples of 0.025), to
                                               # check or change the targets below

Tables
  1   Symmetric cost table (item 1). Every protocol at one MRR@10 (T1_TARGETS: the reviewer's 0.25 / 0.30 on MS MARCO
      8.8M; v2 138M can't get there, since exact dense itself is 0.136, so 0.08 is ~60% of dense), plus "download
      all embeddings, search locally" in float32 and int8. Pick: the smallest client among the configs at T
      (T1_PICK). No storage filter here: the table has to show where client storage stops paying off.
  1b  Crossover (item 1's fallback): client storage and offline download at ~60% of exact dense (CROSS_FRACTION) on
      8.8M / 25M / 50M / 138M, against the embedding file at each size.
  2   Matched-quality latency (item 2): MRR@10 = 0.15 / 0.20 / 0.25 / 0.30 on all 6,980 dev queries. Lowest online
      WAN (the paper's WAN). Shows the achieved MRR@10 with a 95% bootstrap CI over queries, and each Bin row's round count.
  3   Held-out selection and significance on SciFact (item 3). The 300 test queries are split in half. C1-C5
      (select_configs.py, as in the paper) and each protocol's best config are picked on one half and scored on
      the other, both ways, so every query is scored by a config picked without it. Then a paired randomization
      test on per-query reciprocal rank, and the same over SPLITS random splits.
  5   Equal-budget frontier (item 5): hypervolume under each protocol's own (log WAN, MRR@10) frontier, from BUDGET
      configs drawn at random, RESAMPLES times.
  6   Recall@10 by lexical overlap (item 6): queries bucketed by the BM25 rank of their first gold passage. Needs
      ../baselines.py --dump-ranks.

Selection wherever a fixed MRR@10 appears: frozen_values.matching(). The raw MRR@10 must be within T +/- 0.005, or
within +/- 0.01 for a method with nothing closer (such a cell is marked *). Never "MRR >= T".

WAN everywhere is the paper's online WAN (wan_time_online). Tiptoe's single-use per-query token is counted in its WAN
(TIPTOE_TOKEN, as in working_rebuttal.py). The Piano hint refreshes (PILLAR / PACMANN) are not counted in WAN: they
are their own columns in Table 1, and the detail lines also give the WAN with them amortized in.

Anything the data doesn't hold is listed at the end with the command that fetches or produces it: items 4 and 7,
server timings (simulated runs have none), per-query files that aren't synced, and the BM25 ranks for Table 6.
"""

import argparse
import json
import logging
import math
import os
import random
import sys
from collections import defaultdict

import numpy as np

import confidence as ci
import frozen_values as fv
import globals as g
import load_results
import plot_utils as pu
import select_configs

log = logging.getLogger('reviewer')

# ===================================================================================================== CONFIG
K = g.K_MAIN
GB = 2 ** 30          # bytes per "GB": GiB, like every client-storage axis in the paper (MB_PER_GB = 1024).
                      # 1e9 gives the reviewer's arithmetic (8.8M x 192 x 4 B = 6.8 GB); with 2**30 it is 6.3 GB
EMBED_DIM = 192       # the PCA'd e5 embeddings every method and exact dense use
MIN_MRR = 0.01        # grid-search leftovers below this are ignored (as every fixed-MRR script)
TIPTOE_TOKEN = True   # Tiptoe's WAN includes its single-use per-query token (fetched per query, can't be amortized)
PICK_TIE = 'wan_on'   # ties on the pick key go to the lower online WAN

# protocol rows: (key, LaTeX label, method, fixed run fields)
VARIANTS = [
    ('bin1', 'PILLAR-Bin (1-round)', 'bins', {'vec': 1}),
    ('bin2', 'PILLAR-Bin (2-round)', 'bins', {'vec': 0}),
    ('tree', 'PILLAR-Tree', 'tree', {}),
    ('pacmann', 'PACMANN', 'pacmann', {}),
    ('tiptoe', 'Tiptoe', 'tiptoe', {}),
    ('coeus', 'Coeus', 'coeus', {}),
]
PILLAR = {'bin1', 'bin2', 'tree', 'bins'}
DATASET_LABELS = {'msmarco': 'MS MARCO 8.8M', 'msmarco-v2-25m': 'MS MARCO v2 25M', 'msmarco-v2-50m': 'MS MARCO v2 50M',
                  'msmarco-v2': 'MS MARCO v2 138M', 'scifact': 'SciFact'}
DOC_COUNTS_FALLBACK = {'msmarco': 8_841_823, 'msmarco-v2-25m': 25_000_000, 'msmarco-v2-50m': 50_000_000,
                       'msmarco-v2': 138_364_198, 'scifact': 5_183}

# ---- Table 1
T1_TARGETS = {'msmarco': [0.25, 0.30], 'msmarco-v2': [0.08]}
T1_PICK = 'client_mb'   # 'client_mb': the smallest client at T (the table's point); 'wan_on': the fastest, as Table 2
T1_PREFER_REAL = True   # among the configs at T, only those with a real run (server timings) when there are any
# where real (non-simulated) runs may hold server timings for the same folder name: the server ms/query and
# preprocessing-time columns come from there, marked with a dagger
REAL_DIRS = list(dict.fromkeys(g.REAL_RESULTS_DIRS + g.RESULTS_DIRS))
# ... and first of all from this snapshot of every real run on hopper (TotalAnswerTime / PreprocessingTime per folder),
# so nothing has to be synced for them. Refresh (read-only on hopper, ~3,200 runs):
#   ssh hopper 'cd /scratch/dblackle/results && grep -H -E "\"(NumQueries|TotalAnswerTime|PreprocessingTime|
#     VecPreprocessingTime|Stage[123]PreprocessingTime|MaintainenceTime|Simulated|MRR|PeakAnonMB)\"" \
#     bins_vec*_*_k10_*/metadata.json pacmann_*_k10_*/metadata.json tree_grid_*/metadata.json' > real_meta.txt
# and rebuild the TSV the way its header says.
REAL_TIMINGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'real_timings.tsv')

# ---- Table 1c: the same picks with every embedding stored as int8 (estimated, see int8_estimate)
INT8_TAG_BYTES = 16   # per-hint bytes that don't shrink with the entry (Piano: an 8-byte tag + an 8-byte index)

# ---- Table 1b
CROSS_DATASETS = ['msmarco', 'msmarco-v2-25m', 'msmarco-v2-50m', 'msmarco-v2']
CROSS_FRACTION = 0.60   # of exact dense MRR@10; each dataset's T = this x dense rounded to 0.01 (CROSS_TARGETS overrides)
CROSS_TARGETS = {}      # e.g. {'msmarco': 0.20}
CROSS_VARIANTS = ['bin1', 'bin2', 'tree', 'pacmann']

# ---- Table 2
T2_DATASET = 'msmarco'
T2_TARGETS = [0.15, 0.20, 0.25, 0.30]   # the reviewer's; --scan lists the alternatives
T2_STORAGE_FILTER = True   # the paper's filter: a config whose client is >= the embedding file is left out

# ---- Table 3
T3_DATASET = 'scifact'
T3_METHODS = ['bins', 'tree', 'pacmann']   # one protocol each (both Bin layouts together, as the paper's C1-C5)
T3_LABELS = {'bins': 'PILLAR-Bin', 'tree': 'PILLAR-Tree', 'pacmann': 'PACMANN'}
T3_PAIRS = [('tree', 'pacmann'), ('bins', 'pacmann'), ('tree', 'bins')]
SPLIT_SEED = 0
SPLITS = 20             # random half/half splits for the robustness line (the table itself uses SPLIT_SEED)
PERMUTATIONS = 10000    # paired randomization (sign-flip) test
N_PICKS = 5             # C1..C5

# ---- Table 5
T5_DATASETS = ['msmarco', 'scifact']
T5_METHODS = ['bins', 'tree', 'pacmann', 'tiptoe', 'coeus']
T5_LABELS = {'bins': 'PILLAR-Bin', 'tree': 'PILLAR-Tree', 'pacmann': 'PACMANN', 'tiptoe': 'Tiptoe', 'coeus': 'Coeus'}
BUDGET = 50
RESAMPLES = 1000

# ---- Table 6
T6_DATASET = 'msmarco'
T6_METHODS = ['bins', 'tree', 'pacmann']
T6_PICK = 'best'        # 'best': each protocol's best-MRR@10 config (storage filter on); or an MRR@10 target, e.g. 0.25
BUCKETS = [(1, 10, 'BM25 rank 1--10'), (11, 1000, 'rank 11--1000'), (1001, None, 'rank $>$1000')]
RANKS_DIRS = g.BASELINES_DIRS + [os.path.dirname(os.path.abspath(__file__)), os.path.join(g.DATASETS_ROOT, 'baselines')]

BASELINES_JSON = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baselines.json'),
                  os.path.join(g.DATASETS_ROOT, 'baselines.json')]
DENSE_PRECISION_DIRS = RANKS_DIRS + [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baselines_out')]
HOPPER_ROOT = {'results_simulated': '/scratch/dblackle/results_simulated/', 'results': '/scratch/dblackle/results/',
               'results_real': '/scratch/dblackle/results/'}
NEEDED_LIST_DIR = os.environ.get('NEEDED_LIST_DIR', g.FIGURE_DIR)   # rsync --files-from lists land here
# ================================================================================================= end CONFIG

NEED_FILES = defaultdict(set)   # results dir -> folders whose per-query files are missing here
NEED_REAL = set()               # folders whose server timing needs a REAL=1 run
STALE = set()                   # folders whose per-query file gives another MRR@10 than metadata.json (older run)
NOTES = []                      # free-text "missing" lines for the end
VAR = {v[0]: v for v in VARIANTS}


# ------------------------------------------------------------------------------------------------- basics

def num(x):
    return pu.is_number(x) and not isinstance(x, bool)


def baselines():
    for p in BASELINES_JSON:
        if os.path.exists(p):
            return json.load(open(p))
    return {}


BASE = baselines()


def dense_mrr(d):
    v = BASE.get(d, {}).get('Dense', {})
    return v.get('MRR@10', v.get('MRR'))


def doc_count(d):
    return BASE.get(d, {}).get('NumDocs') or DOC_COUNTS_FALLBACK.get(d)


def embed_gb(d, bytes_per_dim):
    n = doc_count(d)
    return n * EMBED_DIM * bytes_per_dim / GB if n else math.nan


def wan_online(r):
    """the paper's WAN: online phase only; Tiptoe's single-use per-query token counted (TIPTOE_TOKEN)"""
    w = r.get('wan_time_online', r.get('wan_time'))
    if r['method'] == 'tiptoe' and TIPTOE_TOKEN and num(r.get('offline_wan_time')):
        w += r['offline_wan_time']
    return w


def wan_amortized(r):
    """online WAN + the Piano hint refreshes amortized per query (the first preprocessing included)"""
    p = r.get('preproc_wan_time')
    return wan_online(r) + (p if num(p) else 0.0)


def load():
    nd = load_results.load_results(only_grid=False, filter_client=False)
    pu.add_baselines(nd)
    for by_d in nd.values():
        for rs in by_d.values():
            for r in rs:
                cs = r.get('client_storage_mb')
                r['client_mb'] = cs if num(cs) else r.get('client_storage_mb_reported', math.nan)
                r['wan_on'] = wan_online(r)
                r['wan_all'] = wan_amortized(r)
    return nd


def passes_filter(r):
    """the paper's client-storage filter (load_results.filter_client_storage), applied per table"""
    d, cs = r['dataset'], r.get('client_storage_mb')   # Tiptoe / Coeus: NaN, never filtered
    if d in g.CLIENT_FILTER_EXEMPT or (r['method'], d) in g.CLIENT_FILTER_EXEMPT_PAIRS or not num(cs):
        return True
    cap = g.EMBED_DB_MB.get(d)
    return cap is None or cs < g.MAX_CLIENT_FRACTION * cap


def usable(r):
    return (r.get('k') == K and num(r.get('mrr')) and fv.rkey(r['mrr']) >= fv.rkey(MIN_MRR)
            and num(r.get('wan_on')))


def method_runs(nd, method, d, filt, **fixed):
    rs = [r for r in nd.get(method, {}).get(d, []) if usable(r) and all(r.get(a) == b for a, b in fixed.items())]
    return [r for r in rs if passes_filter(r)] if filt else rs


def variant_runs(nd, key, d, filt):
    _, _, m, fixed = VAR[key]
    return method_runs(nd, m, d, filt, **fixed)


def pick(runs, t, key='wan_on'):
    """(run, flag): the lowest `key` among the runs matching t (frozen_values.matching); flag '*' = the +/-0.01
    fallback window, '' = +/-0.005. (None, None) when nothing matches."""
    cand, w = fv.matching(runs, t, 'mrr')
    if not cand:
        return None, None
    c = lambda r: r[key] if num(r.get(key)) else math.inf
    return min(cand, key=lambda r: (c(r), r.get(PICK_TIE, 0), -r['mrr'])), ('' if w == fv.TOL else '*')


# ------------------------------------------------------------------------------------------------ per-query

_LISTS = {}


def ranked_lists(run, key='mrr'):
    """{qid: [doc, ...]} behind run[key] (confidence.ranking_file), or None (folder noted for the rsync)"""
    path = os.path.join(ci.run_dir(run), ci.ranking_file(run, key))
    if path not in _LISTS:
        _LISTS[path] = json.load(open(path)) if os.path.exists(path) else None
    if _LISTS[path] is None:
        NEED_FILES[run.get('results_dir', '')].add(run['folder'])
    return _LISTS[path]


def fresh(run, rr):
    """False (and the folder queued for a fresh rsync) when the per-query file recomputes to another MRR@10 than
    metadata.json: a results file left over from an older run of the same folder"""
    if abs(float(np.mean(rr)) - run['mrr']) <= g.CI_MISMATCH_TOL:
        return True
    STALE.add(run['folder'])
    NEED_FILES[run.get('results_dir', '')].add(run['folder'])
    return False


def sidecar(run, qids):
    """(rr, recall) from <folder>/query_scores.json (written on hopper by ../query_stats.py), or None"""
    p = os.path.join(ci.run_dir(run), 'query_scores.json')
    if not os.path.exists(p):
        return None
    x = json.load(open(p))
    by = {q: (a, b) for q, a, b in zip(x['qids'], x['rr'], x['recall'])}
    if not all(q in by for q in qids):
        return None
    rr, rc = np.array([by[q][0] for q in qids]), np.array([by[q][1] for q in qids])
    return (rr, rc) if fresh(run, rr) else None


def per_query(run, qids, rel):
    """(rr, recall) arrays over qids (a query missing from the file scores 0, as main.go), from the sidecar
    query_scores.json or the ranking files; None when neither is here (or they are stale)"""
    sc = sidecar(run, qids)
    if sc is not None:
        return sc
    lr, lc = ranked_lists(run, 'mrr'), ranked_lists(run, 'recall')
    if lr is None or lc is None:
        return None
    rr = np.array([next((1.0 / (i + 1) for i, d in enumerate(lr.get(q, [])) if d in rel[q]), 0.0) for q in qids])
    rc = np.array([len(set(lc.get(q, [])) & rel[q]) / len(rel[q]) for q in qids])
    return (rr, rc) if fresh(run, rr) else None


def scored_qids(d):
    rel = ci.qrels(d) or {}
    return sorted(q for q, r in rel.items() if r), rel


def qs_meta(run):
    """the QS_* keys ../query_stats.py wrote into metadata.json on hopper, or {} (absent or stale)"""
    m = meta(run)
    if 'QS_MRR' not in m or m.get('QS_Stale') == 'true' or abs(float(m['QS_MRR']) - run['mrr']) > g.CI_MISMATCH_TOL:
        return {}
    return m


def mrr_ci(run):
    """(mean, lo, hi) of the run's MRR@10 over its queries (95% bootstrap): from metadata.json (query_stats.py), else
    from the per-query files; None without either"""
    m = qs_meta(run)
    if 'QS_MRR_CI95Lo' in m:
        return float(m['QS_MRR']), float(m['QS_MRR_CI95Lo']), float(m['QS_MRR_CI95Hi'])
    qids, rel = scored_qids(run['dataset'])
    if not qids:
        return None
    lr = ranked_lists(run, 'mrr')
    if lr is None:
        return None
    qs = [q for q in qids if str(q) in lr] if run['dataset'] != 'scifact' else qids   # msmarco qrels cover more
    rr = [next((1.0 / (i + 1) for i, d in enumerate(lr.get(q, [])) if d in rel[q]), 0.0) for q in qs]
    if not rr or not fresh(run, rr):
        return None
    return ci.interval(rr)


def paired_test(a, b, n=PERMUTATIONS, seed=0):
    """mean(a - b), its 95% bootstrap CI, and the two-sided p of a paired sign-flip randomization test"""
    diff = np.asarray(a) - np.asarray(b)
    obs = diff.mean()
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n, len(diff)))
    p = (np.sum(np.abs((signs * diff).mean(axis=1)) >= abs(obs) - 1e-12) + 1) / (n + 1)
    _, lo, hi = ci.interval(diff)
    return obs, lo, hi, p


# ------------------------------------------------------------------------------------------------- output

def f(x, dp=2, unit=''):
    return '--' if not num(x) else f'{x:,.{dp}f}{unit}'


def f_gb(x):
    if not num(x):
        return '--'
    return f'{x:,.0f}' if x >= 100 else f'{x:.1f}' if x >= 10 else f'{x:.2f}'


def f_s(x):
    return '--' if not num(x) else f'{x:.3f}' if x < 1 else f'{x:.2f}'


def bold(s, on):
    return f'\\textbf{{{s}}}' if on and s != '--' else s


def latex(caption, label, cols, header, body, notes=()):
    """booktabs table: header = list of LaTeX header lines, body = cell lists, ('group', text) or ('rule',)"""
    n = len(cols)
    out = ['\\begin{table}[t]', '\\centering', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
           '\\resizebox{\\linewidth}{!}{%', f'\\begin{{tabular}}{{{cols}}}', '\\toprule']
    out += [h if h.startswith('\\cmidrule') else h + ' \\\\' for h in header]
    out.append('\\midrule')
    for row in body:
        if row and row[0] == 'group':
            out.append(f'\\multicolumn{{{n}}}{{l}}{{\\emph{{{row[1]}}}}} \\\\')
        elif row and row[0] == 'rule':
            out.append('\\midrule')
        else:
            out.append(' & '.join(row) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
    out += [f'% {x}' for x in notes]
    return '\n'.join(out)


def section(title):
    print('\n' + '=' * 110 + f'\n{title}\n' + '=' * 110)


def best_idx(values, lower=True):
    vals = [(v, i) for i, v in enumerate(values) if num(v)]
    if not vals:
        return set()
    b = min(vals)[0] if lower else max(vals)[0]
    return {i for v, i in vals if math.isclose(v, b, rel_tol=1e-9)}


# ---------------------------------------------------------------------------------------- Piano bookkeeping

_META = {}


def meta(run):
    p = os.path.join(ci.run_dir(run), 'metadata.json')
    if p not in _META:
        _META[p] = json.load(open(p)) if os.path.exists(p) else {}
    return _META[p]


def queries_per_preproc(r):
    """queries served per full preprocessing by the DB that is re-preprocessed most often (NumQueries / its count,
    the first preprocessing included); None for a protocol without Piano hints. Tree's Stage 1 is one DB per tree
    level and its count is summed over them, so it is split evenly over the levels (approximate)."""
    n, m = r['num_queries'], r['method']
    if m == 'tree':
        levels = 1
        s1r = meta(r).get('Stage1Rounds')
        if s1r is not None:
            levels = max(1, round(float(s1r) / n))
        counts = [r.get('preproc_rounds_s1', math.nan) / levels, r.get('preproc_rounds_s2'), r.get('preproc_rounds_s3')]
    elif m == 'bins':
        counts = [r.get('preproc_count_bm25'), r.get('preproc_count_vec')]
    elif m == 'pacmann':
        counts = [r.get('preproc_count')]
    else:
        return None
    counts = [c for c in counts if num(c) and c > 0]
    return n / max(counts) if counts else None


_REAL = {}


def real_snapshot():
    if not _REAL and os.path.exists(REAL_TIMINGS):
        for line in open(REAL_TIMINGS):
            p = line.rstrip('\n').split('\t')
            if line.startswith(('#', 'folder')) or len(p) < 4:
                continue
            _REAL[p[0]] = (float(p[2]), float(p[3]))
    return _REAL


def real_timing(r):
    """(compute ms/query, preprocessing s): the run's own when it is a real run, else a real run of the same folder
    (REAL_TIMINGS snapshot, else REAL_DIRS), else (None, None) (folder noted)"""
    if r.get('source') == 'real' and num(r.get('total_time')):
        return r['total_time'] * 1000, r.get('preprocessing_time')
    if r['folder'] in real_snapshot():
        return real_snapshot()[r['folder']]
    for root in REAL_DIRS:
        p = os.path.join(root, r['folder'], 'metadata.json')
        if not os.path.exists(p):
            continue
        try:
            m = json.load(open(p))
        except ValueError:
            continue
        if str(m.get('Simulated', '')).lower() == 'true':
            continue
        lvl = logging.getLogger('load').level
        logging.getLogger('load').setLevel(logging.ERROR)
        try:
            run = load_results.PARSERS[r['method']](r['folder'], m)
        finally:
            logging.getLogger('load').setLevel(lvl)
        if run and num(run.get('total_time')):
            return run['total_time'] * 1000, run.get('preprocessing_time')
    if r['method'] in ('bins', 'tree', 'pacmann'):
        NEED_REAL.add((r['dataset'], r['folder']))
    return None, None


def detail(tag, r, flag=''):
    """one traceable line per picked config"""
    qp = queries_per_preproc(r)
    return (f"  {tag:<24} MRR {r['mrr']:.4f}{flag:<1} R {r.get('recall', math.nan):.4f}  WAN online {r['wan_on']:.3f}s "
            f"(+refreshes {r['wan_all']:.3f}s)  client {r['client_mb'] / 1024:.2f} GiB  DB {r['db_size_mb'] / 1024:.2f} GiB  "
            f"offline {r.get('preproc_kb', math.nan) / 1024:.1f} MB/q  q/preproc {f(qp, 0)}  rounds "
            f"{r.get('pir_rounds')}  {r['config']}  [{r['folder']}]")


# ------------------------------------------------------------------------------------------------- Table 1

def t1_row(label, r, flag, runs):
    if r is None:
        top = max(x['mrr'] for x in runs)
        return [label, f'\\multicolumn{{11}}{{l}}{{no config at this MRR@10 (best: {top:.3f})}}'], {}
    ms, prep = real_timing(r)
    dagger = '$^\\dagger$'
    qp = queries_per_preproc(r)
    if r['method'] == 'tiptoe':   # centroids up front, a single-use token per query
        off_gb, amort_mb, qcell = r['client_mb'] * 2 ** 20 / GB, r.get('token_kb', math.nan) / 1024, '1 (token)'
    elif r['method'] == 'coeus':
        off_gb, amort_mb, qcell = r['client_mb'] * 2 ** 20 / GB, 0.0, '$\\infty$'
    else:   # Piano: each full preprocessing streams the whole server DB
        off_gb, amort_mb = r['db_size_mb'] * 2 ** 20 / GB, r.get('preproc_kb', math.nan) / 1024
        qcell = '--' if qp is None else (f"$>${r['num_queries']:,}" if qp >= r['num_queries'] else f'{qp:,.0f}')
    online_kb = r.get('comm_kb_online', r.get('comm_kb'))
    vals = {'off': off_gb, 'client': r['client_mb'] * 2 ** 20 / GB, 'ram': r['db_size_mb'] * 2 ** 20 / GB,
            'amort': amort_mb, 'online': online_kb, 'rounds': r.get('pir_rounds'), 'wan': r['wan_on'], 'ms': ms}
    cells = [label, fv.r2(r['mrr'], 3) + flag, f_gb(off_gb), (f(prep, 1) + dagger) if num(prep) else '--',
             f_gb(vals['client']), f_gb(vals['ram']), qcell, f(amort_mb, 1), f(online_kb, 0),
             str(int(r['pir_rounds'])) if num(r.get('pir_rounds')) else '--', f_s(r['wan_on']),
             (f(ms, 1) + dagger) if num(ms) else '--']
    return cells, vals


def t1_pick(runs, t):
    """Table 1 / 1c pick: lowest T1_PICK at t, among the configs with a real run when T1_PREFER_REAL and any has one"""
    if T1_PREFER_REAL:
        real = [r for r in runs if r.get('source') == 'real' or r['folder'] in real_snapshot()]
        r, flag = pick(real, t, T1_PICK)
        if r is not None and (flag == '' or pick(runs, t, T1_PICK)[1] == '*'):   # never trade +/-0.005 for +/-0.01
            return r, flag
    return pick(runs, t, T1_PICK)


def table1(nd):
    section('TABLE 1 (item 1): symmetric cost table at one MRR@10 per block')
    print(f"pick: lowest {T1_PICK} among the configs at T (frozen_values.matching)"
          f"{', preferring configs with a real run' if T1_PREFER_REAL else ''}, no client-storage filter; "
          f"GB = {'GiB' if GB == 2 ** 30 else '1e9 B'}")
    cols = 'l' + 'r' * 11
    header = ['Protocol & MRR@10 & \\makecell{Offline\\\\download (GB)} & \\makecell{Preproc.\\\\time (s)} & '
              '\\makecell{Client\\\\storage (GB)} & \\makecell{Server\\\\storage (GB)} & \\makecell{Queries per\\\\preproc.} & '
              '\\makecell{Offline\\\\(MB/query)} & \\makecell{Online\\\\KB/query} & Rounds & WAN (s) & '
              '\\makecell{Compute\\\\ms/query}']
    for d, targets in T1_TARGETS.items():
        body, lines = [], []
        dm = dense_mrr(d)
        for t in targets:
            body.append(('group', f'MRR@10 = {t:.2f}' + (f' ({t / dm:.0%} of exact dense {dm:.3f})'.replace('%', '\\%')
                                                        if dm else '')))
            rows, vals = [], []
            for key, label, _, _ in VARIANTS:
                runs = variant_runs(nd, key, d, filt=False)
                if not runs:
                    continue
                r, flag = t1_pick(runs, t)
                cells, v = t1_row(label, r, flag or '', runs)
                rows.append(cells)
                vals.append(v)
                lines.append(detail(f'T={t:.2f} {key}', r, flag) if r else f'  T={t:.2f} {key:<18} no config at T')
            for col, idx in (('off', 2), ('client', 4), ('ram', 5), ('amort', 7), ('online', 8), ('rounds', 9),
                             ('wan', 10), ('ms', 11)):
                for i in best_idx([v.get(col) for v in vals]):
                    rows[i][idx] = bold(rows[i][idx], True)
            body += rows
            for prec, nb in (('float32', 4), ('int8', 1)):
                gb = embed_gb(d, nb)
                dq = dense_precision(d).get(prec, {}).get('MRR')
                body.append([f'Download all embeddings ({prec})',
                             f'{dq:.3f}' if dq else (f'{dm:.3f}' if dm else '--') + ('$^\\ddagger$' if nb == 1 else ''),
                             f_gb(gb), '--', f_gb(gb), f_gb(gb), '$\\infty$', '0', '0', '0', '0', '0'])
            body.append(('rule',))
        body = body[:-1]
        print(f'\n--- {DATASET_LABELS.get(d, d)} ({doc_count(d):,} docs, {EMBED_DIM}-d embeddings: '
              f'float32 {embed_gb(d, 4):.2f} GB, int8 {embed_gb(d, 1):.2f} GB)')
        print(latex(f'Cost of every protocol at matched MRR@10 on {DATASET_LABELS.get(d, d)}. Offline download = one '
                    'full preprocessing (Piano streams the whole server DB); queries per preproc. = queries served per '
                    'full preprocessing by the most-refreshed DB, measured over the run; offline MB/query = all '
                    'preprocessings amortized over the run\'s queries. WAN is the online phase. Best private value '
                    'per column in bold.', f'tab:cost-{d}', cols, header, body,
                    notes=['needs \\usepackage{booktabs,makecell}',
                           '* = MRR@10 matched within +/-0.01 (nothing within +/-0.005)',
                           'dagger = measured on a real run (simulated runs have no timings). Compute ms/query = '
                           'TotalAnswerTime / queries: the whole computation of answering (client + server, hint '
                           'refreshes included), no network time; preproc. time = the first preprocessing',
                           'server storage = the PIR databases the server holds; for the download rows, the embedding file',
                           'double dagger = float32 exact dense (int8 not measured yet: run_dense_precision.slurm)',
                           'Tiptoe: offline = its centroids; offline MB/query = its single-use per-query token']))
        print('\n'.join(lines))


# ------------------------------------------------------------------------------------------------ Table 1b

def cross_target(d):
    if d in CROSS_TARGETS:
        return CROSS_TARGETS[d]
    dm = dense_mrr(d)
    return round(CROSS_FRACTION * dm, 2) if dm else None


def table1b(nd):
    section(f'TABLE 1b (item 1 fallback): where client storage crosses the embedding file, at ~{CROSS_FRACTION:.0%} '
            'of exact dense')
    ds = [d for d in CROSS_DATASETS if cross_target(d)]
    header = ['& ' + ' & '.join(DATASET_LABELS.get(d, d) for d in ds),
              'MRR@10 target & ' + ' & '.join(f'{cross_target(d):.2f} ({cross_target(d) / dense_mrr(d):.0%})'
                                              .replace('%', '\\%') for d in ds)]
    body, lines = [('group', 'Client storage (GB)')], []
    picks = {}
    for key in CROSS_VARIANTS:
        row = [VAR[key][1]]
        for d in ds:
            runs = variant_runs(nd, key, d, filt=False)
            r, flag = pick(runs, cross_target(d), 'client_mb') if runs else (None, None)
            picks[(key, d)] = r
            if r is None:
                row.append('n/a' if runs else 'not run')
                continue
            gb = r['client_mb'] * 2 ** 20 / GB
            row.append(bold(f_gb(gb), gb < embed_gb(d, 1)) + (flag or ''))
            lines.append(detail(f'{d} {key}', r, flag))
        body.append(row)
    for prec, nb in (('float32', 4), ('int8', 1)):
        body.append([f'All embeddings ({prec})'] + [f_gb(embed_gb(d, nb)) for d in ds])
    body.append(('group', 'Offline download per full preprocessing = server DB (GB)'))
    for key in CROSS_VARIANTS:
        body.append([VAR[key][1]] + [f_gb(picks[(key, d)]['db_size_mb'] * 2 ** 20 / GB) if picks.get((key, d)) else '--'
                                     for d in ds])
    body.append(('group', 'Offline download amortized (MB/query)'))
    for key in CROSS_VARIANTS:
        body.append([VAR[key][1]] + [f(picks[(key, d)].get('preproc_kb', math.nan) / 1024, 1) if picks.get((key, d))
                                     else '--' for d in ds])
    print(latex('Client storage of the smallest-client config at about '
                f'{CROSS_FRACTION:.0%} of exact-dense MRR@10, against downloading every embedding. Bold: below the int8 '
                'embedding file.'.replace('%', '\\%'), 'tab:crossover', 'l' + 'r' * len(ds), header, body,
                notes=['* = MRR@10 matched within +/-0.01']))
    print('\n'.join(lines))


# ------------------------------------------------------------------------------------------------ Table 1c

_DP = {}


def dense_precision(d):
    """{precision: {'MRR', 'Recall', 'GB'}} from ../dense_precision.py's <d>_dense_precision.json, or {}"""
    if d not in _DP:
        _DP[d] = {}
        for root in DENSE_PRECISION_DIRS:
            p = os.path.join(root, f'{d}_dense_precision.json')
            if os.path.exists(p):
                _DP[d] = json.load(open(p))
                break
    return _DP[d]


def int8_estimate(r):
    """client / server DB / amortized offline download of the same config with every embedding stored as int8
    (EMBED_DIM x 4 B -> EMBED_DIM x 1 B), estimated from its float32 run. A Piano DB and its offline stream are
    entries x entry bytes, so an embedding-bearing DB shrinks by E'/E; the client keeps hints of entry size plus
    INT8_TAG_BYTES of tags each, so it shrinks by (E' + tags) / (E + tags), with E = one embedding (the conservative
    end: Tree's stage-3 and 1-round Bin's entries hold several). What holds embeddings:
      PILLAR-Bin 1-round: every entry is dpb embeddings     PILLAR-Bin 2-round: the embedding DB (_vec), not the ID DB
      PILLAR-Tree: stage 3 (blocks of embeddings)           PACMANN: each entry = embedding + 4-byte neighbour ids
    Online traffic shrinks too (a PIR answer is entry-sized) but is not estimated. Returns MB / KB values, or None."""
    e32, e8 = EMBED_DIM * 4, EMBED_DIM
    f_db, f_cl = e8 / e32, (e8 + INT8_TAG_BYTES) / (e32 + INT8_TAG_BYTES)
    m, kb = r['method'], r.get('preproc_kb', math.nan)
    if m == 'bins' and r.get('vec') == 1:
        dpb = r.get('dpb', 1)
        f_cl1 = (dpb * e8 + INT8_TAG_BYTES) / (dpb * e32 + INT8_TAG_BYTES)
        return {'client': r['client_mb'] * f_cl1, 'db': r['db_size_mb'] * f_db, 'offline_kb': kb * f_db}
    if m == 'bins':
        return {'client': r['client_storage_mb_bm25'] + r['client_storage_mb_vec'] * f_cl,
                'db': r['db_size_mb_bm25'] + r['db_size_mb_vec'] * f_db,
                'offline_kb': r.get('preproc_kb_bm25', 0) + r.get('preproc_kb_vec', 0) * f_db}
    if m == 'tree':
        levels = max(1, round(float(meta(r).get('Stage1Rounds', r['num_queries'])) / r['num_queries']))
        w = {x: r.get(f'preproc_rounds_{x}', 0) / (levels if x == 's1' else 1) * r[f'db_size_mb_{x}']
             for x in ('s1', 's2', 's3')}
        share3 = w['s3'] / sum(w.values()) if sum(w.values()) else 0   # stage 3's share of the offline stream
        return {'client': r['client_storage_mb'] - r['client_storage_mb_s3'] * (1 - f_cl),
                'db': r['db_size_mb'] - r['db_size_mb_s3'] * (1 - f_db),
                'offline_kb': kb * (1 - share3 * (1 - f_db))}
    if m == 'pacmann':
        n = doc_count(r['dataset'])
        e = r['db_size_mb'] * 2 ** 20 / n if n else math.nan   # embedding + neighbour ids
        if not num(e) or e <= e32:
            return None
        en = e - e32 + e8
        return {'client': r['client_mb'] * (en + INT8_TAG_BYTES) / (e + INT8_TAG_BYTES), 'db': r['db_size_mb'] * en / e,
                'offline_kb': kb * en / e}
    return None


def table1c(nd):
    section('TABLE 1c (item 1): the Table 1 picks with int8 embeddings (estimated), and server storage')
    header = ['Protocol & MRR@10 & \\makecell{Client (GB)\\\\float32} & \\makecell{Client (GB)\\\\int8} & '
              '\\makecell{Server (GB)\\\\float32} & \\makecell{Server (GB)\\\\int8} & '
              '\\makecell{Server vs.\\\\float32 file} & \\makecell{Offline int8\\\\(MB/query)}']
    for d, targets in T1_TARGETS.items():
        body, lines = [], []
        f32, i8 = embed_gb(d, 4), embed_gb(d, 1)
        dp = dense_precision(d)
        for t in targets:
            body.append(('group', f'MRR@10 = {t:.2f}'))
            for key, label, m, _ in VARIANTS:
                if m in ('tiptoe', 'coeus'):
                    continue
                runs = variant_runs(nd, key, d, filt=False)
                if not runs:
                    continue
                r, flag = t1_pick(runs, t)
                est = int8_estimate(r) if r else None
                if est is None:
                    body.append([label, '\\multicolumn{7}{l}{no config at this MRR@10}'])
                    continue
                c32, c8 = r['client_mb'] * 2 ** 20 / GB, est['client'] * 2 ** 20 / GB
                s32, s8 = r['db_size_mb'] * 2 ** 20 / GB, est['db'] * 2 ** 20 / GB
                body.append([label, fv.r2(r['mrr'], 3) + (flag or ''), f_gb(c32), bold(f_gb(c8), c8 < i8), f_gb(s32),
                             f_gb(s8), bold(f'{s32 / f32:.2f}$\\times$', s32 < f32), f(est['offline_kb'] / 1024, 1)])
                lines.append(f"  T={t:.2f} {key:<8} client {c32:.2f} -> {c8:.2f} GB, server {s32:.2f} -> {s8:.2f} GB "
                             f"({s32 / f32:.2f}x the float32 file), offline {r.get('preproc_kb', math.nan) / 1024:.1f} -> "
                             f"{est['offline_kb'] / 1024:.1f} MB/q  [{r['folder']}]")
            for prec, gb in (('float32', f32), ('int8', i8)):
                q = dp.get(prec, {}).get('MRR') or (dense_mrr(d) if prec == 'float32' else None)
                body.append([f'Download all embeddings ({prec})', f'{q:.3f}' if q else '--',
                             f_gb(gb) if prec == 'float32' else '--', f_gb(gb) if prec == 'int8' else '--',
                             f_gb(gb) if prec == 'float32' else '--', f_gb(gb) if prec == 'int8' else '--',
                             '1.00$\\times$' if prec == 'float32' else '0.25$\\times$', '0'])
            body.append(('rule',))
        body = body[:-1]
        print(f'\n--- {DATASET_LABELS.get(d, d)}: float32 file {f32:.2f} GB, int8 file {i8:.2f} GB'
              + (f"; exact dense MRR@10 float32 {dp['float32']['MRR']:.4f}, int8 {dp['int8']['MRR']:.4f}" if 'int8' in dp
                 else '; int8 exact-dense MRR@10 not measured yet (run_dense_precision.slurm)'))
        print(latex(f'Storage of the Table~\\ref{{tab:cost-{d}}} configs if every embedding were stored as int8 '
                    f'({DATASET_LABELS.get(d, d)}). The int8 columns are estimated from the float32 runs: Piano databases '
                    'and offline downloads scale with the entry size, hints with the entry size plus fixed tags. Bold '
                    'client: below the int8 embedding file; bold ratio: a server that stores less than the float32 '
                    'embedding file.', f'tab:int8-{d}', 'l' + 'r' * 7, header, body,
                    notes=['MRR@10 is measured at float32; int8 changes the final cosine re-rank of Bin / Tree by '
                           'about as much as it changes exact dense (the download rows)',
                           'PILLAR-Bin 2-round stores only the embeddings of documents in some bin (-vecPrune), '
                           'so its server can hold less than the full embedding file']))
        print('\n'.join(lines))


# ------------------------------------------------------------------------------------------------- Table 2

def table2(nd):
    d = T2_DATASET
    section(f'TABLE 2 (item 2): matched-quality latency on {DATASET_LABELS.get(d, d)}')
    print(f'pick: lowest online WAN at T (frozen_values.matching); client-storage filter '
          f'{"on" if T2_STORAGE_FILTER else "off"}; Tiptoe token {"in" if TIPTOE_TOKEN else "not in"} its WAN')
    header = ['& ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{MRR@10 = {t:.2f}}}' for t in T2_TARGETS),
              ' '.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(T2_TARGETS))),
              'Protocol & ' + ' & '.join('WAN s (rounds) & MRR@10 [95\\% CI]' for _ in T2_TARGETS)]
    rows, wans, lines, dropped = [], defaultdict(list), [], []
    keys = []
    for key in [v[0] for v in VARIANTS]:
        runs = variant_runs(nd, key, d, T2_STORAGE_FILTER)
        if not any(pick(runs, t)[0] for t in T2_TARGETS):
            if runs or variant_runs(nd, key, d, False):
                dropped.append(f'{VAR[key][1]}: no config at any of these MRR@10 values'
                               + (' with client storage below the embedding file' if T2_STORAGE_FILTER else ''))
            continue
        keys.append(key)
        cells = [VAR[key][1]]
        for t in T2_TARGETS:
            r, flag = pick(runs, t, 'wan_on')
            wans[t].append(r['wan_on'] if r else None)
            if r is None:
                cells += ['n/a', '--']
                continue
            c = mrr_ci(r)
            cells += [f"{f_s(r['wan_on'])} ({int(r['pir_rounds'])})", (f"{r['mrr']:.3f}{flag} [{c[1]:.3f}, {c[2]:.3f}]" if c
                                          else f"{r['mrr']:.3f}{flag} [CI: rsync]")]
            lines.append(detail(f'T={t:.2f} {key}', r, flag))
        rows.append(cells)
    for j, t in enumerate(T2_TARGETS):
        for i in best_idx(wans[t]):
            rows[i][1 + 2 * j] = bold(rows[i][1 + 2 * j], True)
    print(latex(f'Online WAN latency at matched MRR@10 on {DATASET_LABELS.get(d, d)} (all '
                f'{max(r["num_queries"] for r in nd["bins"][d]):,} dev queries), the fastest config of each protocol '
                'whose MRR@10 is within $\\pm$0.005 of the target. The interval is a 95\\% bootstrap CI of the achieved '
                'MRR@10 over queries. Fastest per target in bold.', 'tab:matched-latency',
                'l' + 'rr' * len(T2_TARGETS), header, rows,
                notes=['* = matched within +/-0.01 (nothing within +/-0.005)'] + dropped))
    print('\n'.join(lines))
    print('\nwho wins (lowest online WAN) at each target:')
    for t in T2_TARGETS:
        ws = [(w, k) for w, k in zip(wans[t], keys) if num(w)]
        if ws:
            w, k = min(ws)
            print(f'  {t:.2f}: {VAR[k][1]} {w:.3f}s' + ('' if k in PILLAR else '   <-- not PILLAR'))
    print('\nlatency CI: the simulator records run totals only, and every query of a config sends the same PIR traffic '
          '(fixed by its parameters, as PIR needs), so a bootstrap of WAN over queries has ~zero width; a real CI '
          'needs per-query timings from real runs on a real network.')


def scan(nd):
    d = T2_DATASET
    section(f'SCAN: lowest online WAN at every natural MRR@10 on {DATASET_LABELS.get(d, d)} (storage filter '
            f'{"on" if T2_STORAGE_FILTER else "off"}); ! = a PILLAR protocol wins')
    keys = [v[0] for v in VARIANTS if variant_runs(nd, v[0], d, T2_STORAGE_FILTER)]
    print('T      ' + ''.join(f'{k:>11}' for k in keys))
    t = 0.10
    while t <= 0.33:
        ws = []
        for k in keys:
            r, flag = pick(variant_runs(nd, k, d, T2_STORAGE_FILTER), t, 'wan_on')
            ws.append((r['wan_on'], flag) if r else (None, ''))
        bi = best_idx([w for w, _ in ws])
        mark = '!' if any(keys[i] in PILLAR for i in bi) else ' '
        print(f'{t:.3f}{mark} ' + ''.join(f'{(f"{w:.3f}{fl}" if w is not None else "--"):>11}' for w, fl in ws))
        t = round(t + 0.025, 3)
    for dd, targets in T1_TARGETS.items():
        dm = dense_mrr(dd)
        print(f'\n{DATASET_LABELS.get(dd, dd)}: smallest client (GB) at natural MRR@10 (exact dense {dm}); int8 file '
              f'{embed_gb(dd, 1):.2f} GB')
        t = 0.04
        top = max((r['mrr'] for k in VAR for r in variant_runs(nd, k, dd, False)), default=0)
        while t <= top + 0.005:
            cells = []
            for k in [v[0] for v in VARIANTS if v[0] not in ('tiptoe', 'coeus')]:
                runs = variant_runs(nd, k, dd, False)
                r, fl = pick(runs, t, 'client_mb') if runs else (None, '')
                cells.append(f"{k}:{r['client_mb'] / 1024:.1f}{fl}" if r else f'{k}:--')
            print(f'  {t:.3f} ({t / dm:.0%})  ' + '  '.join(cells))
            t = round(t + (0.01 if dm < 0.2 else 0.025), 3)


# ------------------------------------------------------------------------------------------------- Table 3

def select_on(runs_pq, idx):
    """C1..C5 (select_configs, the paper's rule) with MRR / Recall computed on the queries idx"""
    pool = [dict(r, mrr=float(rr[idx].mean()), recall=float(rc[idx].mean()), _orig=r) for r, (rr, rc) in runs_pq]
    lvl = logging.getLogger('select').level
    logging.getLogger('select').setLevel(logging.WARNING)
    try:
        picks = select_configs.select_with_reasons(pool, n=N_PICKS)
    finally:
        logging.getLogger('select').setLevel(lvl)
    return [x['_orig'] for _, x, _ in picks]


def best_on(runs_pq, idx):
    return max(runs_pq, key=lambda x: (x[1][0][idx].mean(), x[1][1][idx].mean(), -x[0]['wan_on']))


def table3(nd):
    d = T3_DATASET
    section(f'TABLE 3 (item 3): held-out selection and significance on {DATASET_LABELS.get(d, d)}')
    qids, rel = scored_qids(d)
    if not qids:
        print('no qrels found')
        return
    print(f'{len(qids)} scored queries (qrels {ci.qrels_path(d)})')
    pq = {}
    for m in T3_METHODS:
        runs = method_runs(nd, m, d, filt=True)
        have = [(r, x) for r in runs for x in [per_query(r, qids, rel)] if x is not None]
        pq[m] = have
        print(f'  {m}: {len(have)} of {len(runs)} configs have usable per-query files')
        if len(have) < len(runs):
            NOTES.append(f'Table 3: {m}/{d} selection only sees {len(have)} of {len(runs)} configs until the rsync '
                         'below is done')
    if not all(pq.values()):
        print('a protocol has no per-query files at all: rsync (see the end) and run again')
        return

    rng = random.Random(SPLIT_SEED)
    order = list(range(len(qids)))
    rng.shuffle(order)
    A, B = np.array(sorted(order[:len(order) // 2])), np.array(sorted(order[len(order) // 2:]))

    # C1..C5: picked on A, scored on B
    header = ['Protocol & ' + ' & '.join(f'C{i}' for i in range(1, N_PICKS + 1))]
    body, lines = [], []
    for m in T3_METHODS:
        picks = select_on(pq[m], A)
        lookup = {id(r): x for r, x in pq[m]}
        cells = [T3_LABELS[m]]
        for i, r in enumerate(picks, 1):
            rr, rc = lookup[id(r)]
            cells.append(f'{rr[A].mean():.3f} / {rr[B].mean():.3f}')
            lines.append(f'  {m} C{i}: tune MRR {rr[A].mean():.4f}  held-out MRR {rr[B].mean():.4f}  held-out R '
                         f'{rc[B].mean():.4f}  WAN {r["wan_on"]:.3f}s  {r["config"]}  [{r["folder"]}]')
        body.append(cells + ['--'] * (N_PICKS + 1 - len(cells)))
    print(latex(f'C1--C{N_PICKS} picked on one half of the {len(qids)} {DATASET_LABELS.get(d, d)} test queries '
                '(tuning MRR@10) and scored on the other half (held-out MRR@10).', 'tab:heldout-picks',
                'l' + 'r' * N_PICKS, header, body, notes=[f'split seed {SPLIT_SEED}: {len(A)} / {len(B)} queries']))
    print('\n'.join(lines))

    # best config, cross-fitted: picked on A -> scored on B, picked on B -> scored on A
    def crossfit(m, a, b):
        ra, rb = best_on(pq[m], a), best_on(pq[m], b)
        out = np.empty(len(qids))
        out[b], out[a] = ra[1][0][b], rb[1][0][a]
        return out, ra[0], rb[0]

    held, chosen = {}, {}
    for m in T3_METHODS:
        held[m], ra, rb = crossfit(m, A, B)
        chosen[m] = (ra, rb)
        full = max(pq[m], key=lambda x: (x[1][0].mean(), x[1][1].mean()))
        mean, lo, hi = ci.interval(held[m])
        print(f'  {m}: held-out MRR@10 {mean:.4f} [{lo:.4f}, {hi:.4f}]  (best on all queries, not held out: '
              f'{full[1][0].mean():.4f} {full[0]["config"]}); picked on A: {ra["config"]}, on B: {rb["config"]}')
    header = ['Comparison & $\\Delta$MRR@10 & 95\\% CI & $p$ & \\makecell{splits with\\\\$p<0.05$}']
    body = []
    for a, b in T3_PAIRS:
        diff, lo, hi, p = paired_test(held[a], held[b])
        ps = []
        for s in range(SPLITS):
            o = list(range(len(qids)))
            random.Random(1000 + s).shuffle(o)
            sa, sb = np.array(sorted(o[:len(o) // 2])), np.array(sorted(o[len(o) // 2:]))
            ps.append(paired_test(crossfit(a, sa, sb)[0], crossfit(b, sa, sb)[0], n=2000, seed=s)[3])
        body.append([f'{T3_LABELS[a]} $-$ {T3_LABELS[b]}', f'{diff:+.4f}', f'[{lo:+.4f}, {hi:+.4f}]',
                     f'{p:.3f}' if p >= 0.001 else '$<$0.001', f'{sum(x < 0.05 for x in ps)}/{SPLITS}'])
        print(f'  {a} vs {b}: diff {diff:+.4f} [{lo:+.4f}, {hi:+.4f}] p={p:.4f}; over {SPLITS} random splits: '
              f'median p {float(np.median(ps)):.3f}, p<0.05 in {sum(x < 0.05 for x in ps)}')
    print(latex(f'Held-out MRR@10 differences on {DATASET_LABELS.get(d, d)} ({len(qids)} test queries). Each protocol\'s '
                'best config is picked on one half and scored on the other, both ways, so every query is scored by a '
                f'config chosen without it. $p$: paired randomization test ({PERMUTATIONS:,} sign flips) on per-query '
                f'reciprocal rank; last column: the same over {SPLITS} random splits.', 'tab:heldout-test',
                'lrrrr', header, body))


# ------------------------------------------------------------------------------------------------- Table 5

def hypervolume(points, lo, hi, ref_y):
    """area dominated by (x = log WAN normalised to [0, 1] between lo and hi, y = MRR@10 / ref_y) up to (1, 0)"""
    pts = sorted((min(1.0, max(0.0, (math.log(w) - lo) / (hi - lo))), m / ref_y) for w, m in points)
    area, best, prev_x = 0.0, 0.0, None
    front = []
    for x, y in pts:
        if y > best:
            front.append((x, y))
            best = y
    for i, (x, y) in enumerate(front):
        nxt = front[i + 1][0] if i + 1 < len(front) else 1.0
        area += (nxt - x) * y
    return area


def table5(nd):
    section(f'TABLE 5 (item 5): hypervolume of each protocol\'s own frontier from {BUDGET} random configs '
            f'({RESAMPLES} draws)')
    for d in T5_DATASETS:
        runs = {m: method_runs(nd, m, d, filt=True) for m in T5_METHODS}
        runs = {m: rs for m, rs in runs.items() if rs}
        allw = [r['wan_on'] for rs in runs.values() for r in rs if r['wan_on'] > 0]
        lo, hi = math.log(min(allw)), math.log(max(allw))
        ref = max([dense_mrr(d) or 0] + [r['mrr'] for rs in runs.values() for r in rs])
        rng = random.Random(0)
        body, vals = [], []
        for m, rs in runs.items():
            pts = [(r['wan_on'], r['mrr']) for r in rs if r['wan_on'] > 0]
            full = hypervolume(pts, lo, hi, ref)
            if len(pts) <= BUDGET:
                hv = [full]
            else:
                hv = sorted(hypervolume(rng.sample(pts, BUDGET), lo, hi, ref) for _ in range(RESAMPLES))
            mean = sum(hv) / len(hv)
            q = (hv[int(0.025 * len(hv))], hv[min(len(hv) - 1, int(0.975 * len(hv)))])
            vals.append(mean)
            body.append([T5_LABELS[m], f'{len(pts)}', f'{min(len(pts), BUDGET)}', f'{mean:.3f}',
                         f'[{q[0]:.3f}, {q[1]:.3f}]' if len(hv) > 1 else '(all configs)', f'{full:.3f}'])
            print(f'  {d} {m}: {len(pts)} configs, HV@{BUDGET} {mean:.4f} [{q[0]:.4f}, {q[1]:.4f}], full grid {full:.4f}')
        for i in best_idx(vals, lower=False):
            body[i][3] = bold(body[i][3], True)
        print(latex(f'Hypervolume under each protocol\'s own (WAN, MRR@10) frontier on {DATASET_LABELS.get(d, d)}, '
                    f'from {BUDGET} configs drawn at random ({RESAMPLES:,} draws: mean and 95\\% interval). x = log '
                    f'online WAN scaled to [0, 1] over every protocol\'s configs ({math.exp(lo):.3f}--{math.exp(hi):.2f} '
                    f's), y = MRR@10 / {ref:.3f} (the higher of exact dense and the best config of any protocol); reference '
                    'point (slowest, 0). Higher is better.',
                    f'tab:hypervolume-{d}', 'lrrrrr',
                    ['Protocol & Configs & Budget & HV & 95\\% interval & HV (all configs)'], body,
                    notes=['a protocol with fewer configs than the budget uses all of them (no interval)']))


# ------------------------------------------------------------------------------------------------- Table 6

def read_ranks(d):
    """({qid: BM25 rank of the first gold doc, 0 = beyond the depth}, {qid: exact-dense Recall@10} or None, path)
    from <d>_bm25_gold_rank.tsv (cmd/plain_baselines -dump-ranks, or baselines.py --dump-ranks)"""
    for root in RANKS_DIRS:
        p = os.path.join(root, f'{d}_bm25_gold_rank.tsv')
        if os.path.exists(p):
            ranks, dense = {}, {}
            for line in open(p):
                parts = line.rstrip('\n').split('\t')
                if len(parts) >= 2 and parts[1].strip().lstrip('-').isdigit():
                    ranks[parts[0]] = int(parts[1])
                    if len(parts) >= 4 and parts[3] not in ('', 'nan', 'NaN'):
                        dense[parts[0]] = float(parts[3])
            return ranks, dense or None, p
    return None, None, None


def table6(nd):
    d = T6_DATASET
    section(f'TABLE 6 (item 6): Recall@10 by BM25 rank of the first gold passage, {DATASET_LABELS.get(d, d)}')
    ranks, dense, path = read_ranks(d)
    if ranks is None:
        print(f'no {d}_bm25_gold_rank.tsv in {RANKS_DIRS}: run baselines.py --dump-ranks (see the end)')
        NOTES.append(f'Table 6 needs each query\'s BM25 rank of its first gold passage. On hopper: EXTRA_ARGS='
                     f'"-dump-ranks baselines_out" bash run_plain_baselines.sh {d} ; then sbatch run_query_stats.slurm '
                     f'(writes the per-bucket Recall@10 into metadata.json); copy baselines_out/{d}_bm25_gold_rank.tsv '
                     f'into ../baselines_out/ here (exact dense\'s column comes from it)')
        return
    _, rel = scored_qids(d)
    picks = {}
    for m in T6_METHODS:
        runs = method_runs(nd, m, d, filt=True)
        if T6_PICK == 'best':
            picks[m] = max(runs, key=lambda r: (r['mrr'], r['recall'])) if runs else None
        else:
            picks[m] = pick(runs, T6_PICK, 'wan_on')[0]
        if picks[m]:
            print(detail(m, picks[m]))
    header = ['Bucket & Queries & ' + ' & '.join(T3_LABELS.get(m, m) for m in T6_METHODS) + ' & Exact dense']
    body = []
    for lo, hi, label in BUCKETS:
        if lo > 1000:
            qs = [q for q, rk in ranks.items() if (rk == 0 or rk > 1000) and rel.get(q)]
        else:
            qs = [q for q, rk in ranks.items() if lo <= rk <= hi and rel.get(q)]
        cells = [label, f'{len(qs):,}']
        tag = {1: '1to10', 11: '11to1000', 1001: 'Over1000'}[lo]
        for m in T6_METHODS:
            r = picks.get(m)
            mq = qs_meta(r) if r else {}
            if f'QS_RecallBM25Rank{tag}' in mq:     # computed on hopper (query_stats.py)
                cells.append(f"{float(mq[f'QS_RecallBM25Rank{tag}']):.3f}")
                continue
            ls = ranked_lists(r, 'recall') if r and mrr_ci(r) else None   # local lists (not stale)
            cells.append(f'{np.mean([len(set(ls.get(q, [])[:K]) & rel[q]) / len(rel[q]) for q in qs]):.3f}'
                         if ls and qs else '--')
        dq = [dense[q] for q in qs if dense and q in dense]
        cells.append(f'{np.mean(dq):.3f}' if dq else '--')
        body.append(cells)
    print(latex(f'Recall@10 by the BM25 rank of the first relevant passage ({DATASET_LABELS.get(d, d)}), each '
                'protocol at its best-MRR@10 config.' if T6_PICK == 'best' else
                f'Recall@10 by BM25 rank of the first relevant passage, each protocol at MRR@10 = {T6_PICK}.',
                'tab:lexical-buckets', 'l' + 'r' * (len(T6_METHODS) + 2), header, body,
                notes=[f'ranks: {path}; rank 0 in the file = not in the BM25 top depth (counted as >1000)']))


# ------------------------------------------------------------------------------------------------- the end

def missing():
    section('MISSING: what the data does not hold yet')
    for n in dict.fromkeys(NOTES):
        print(f'- {n}')
    if NEED_REAL:
        print(f'- compute ms/query and preprocessing time: simulated runs have none. Real runs of these {len(NEED_REAL)} '
              'configs fill the two Table 1 columns (REAL=1 run_me.sh, or the matching slurm grid with '
              'SIMULATE=0):')
        for d, fo in sorted(NEED_REAL):
            print(f'    {d:<16} {fo}')
    if STALE:
        print(f'- {len(STALE)} local per-query files are stale (they recompute to another MRR@10 than metadata.json, '
              'left over from an older run of the same folder): left out, and in the rsync list below')
    for rd, folders in NEED_FILES.items():
        if not folders:
            continue
        base = os.path.basename(os.path.normpath(rd))
        server = HOPPER_ROOT.get(base, '/scratch/dblackle/results_simulated/')
        os.makedirs(NEEDED_LIST_DIR, exist_ok=True)
        lst = os.path.join(NEEDED_LIST_DIR, f'reviewer_rsync_{base}.txt')
        with open(lst, 'w') as fh:
            for fo in sorted(folders):
                fh.write(f'{fo}/results_reRank.json\n{fo}/results.json\n')
        print(f'- per-query files of {len(folders)} configs are not local (Tables 2, 3 and 6 need them). Fetch, then '
              f'run again:\n    rsync -am --files-from={lst} hopper:{server} {rd}/')
    print('- item 4 (Tree ablation: random block assignment, BM25 final ranking, centroid-only, candidate-pool '
          'recall): no runs or code paths exist for these variants yet; the per-run metadata has no pre-rerank '
          'candidate-pool recall either')
    print('- item 7 (RAGAS context recall / precision on >= 1,000 queries): not computed; the rag_ragas_*.csv files '
          'hold faithfulness / answer relevancy only')


TABLES = {'1': table1, '1b': table1b, '1c': table1c, '2': table2, '3': table3, '5': table5, '6': table6}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', nargs='+', choices=list(TABLES), help='only these tables')
    ap.add_argument('--scan', action='store_true', help='also list who wins at every natural MRR@10')
    args = ap.parse_args()
    g.setup_logging()
    logging.getLogger('load').setLevel(logging.ERROR)
    nd = load()
    for name in args.table or TABLES:
        TABLES[name](nd)
    if args.scan:
        scan(nd)
    missing()


if __name__ == '__main__':
    main()
