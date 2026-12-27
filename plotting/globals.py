"""
Global settings and style for every paper figure. Change something here and
every plot follows. Always import as `import globals as g`.

Sizes are real inches/points. The PDFs are meant to be included at their
natural size (\\includegraphics{figures/x.pdf}, or width=<FIG_SIZE[0]>in), so
FONT_SIZE is the point size you see in the paper. If you shrink a figure in
LaTeX the fonts shrink with it, so change FIG_SIZE here instead.
"""

import logging
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Circle, Polygon

# ==========================================
# PATHS
# ==========================================

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_HERE, '..'))
RESULTS_DIR = os.environ.get('RESULTS_DIR', os.path.normpath(os.path.join(_REPO_ROOT, '..', 'results')))
# Several directories can be given separated by ':' (os.pathsep), e.g.:
#   RESULTS_DIR=/data/results:/data/tiptoe:/data/coeus python main.py

# Searched in addition to RESULTS_DIR for baseline outputs (relative to this file).
# Override with EXTRA_RESULTS_DIRS=a:b, or '' to read RESULTS_DIR only.
EXTRA_RESULTS_DIR = os.environ.get('EXTRA_RESULTS_DIRS', os.pathsep.join([
    '../../../../datasets/tiptoe',
    '../../../../datasets/coeus',
    '../../../../datasets/results',
]))
EXTRA_RESULTS_DIRS = [os.path.normpath(os.path.join(_HERE, d))
                      for d in EXTRA_RESULTS_DIR.split(os.pathsep) if d]

RESULTS_DIRS = [d for d in RESULTS_DIR.split(os.pathsep) if d]
EXTRA_METHODS = os.environ.get('EXTRA_METHODS', 'tiptoe coeus').split()

# Simulated runs (-simulate): same quality, bytes, LAN/WAN, and client storage as real runs, with server
# timings recorded as -1 (loaded as NaN).
_SIM_DEFAULT = os.path.normpath(os.path.join(_REPO_ROOT, '..', 'results_simulated'))
SIMULATED_RESULTS_DIR = os.environ.get('SIMULATED_RESULTS_DIR', _SIM_DEFAULT)
SIMULATED_RESULTS_DIRS = [d for d in SIMULATED_RESULTS_DIR.split(os.pathsep) if d]
FALLBACK_TO_SIMULATED = os.environ.get('FALLBACK_TO_SIMULATED', '1') != '0'
ONLY_SIMULATED = os.environ.get('ONLY_SIMULATED', '1') != '0'
# REAL_TIMINGS: copy timing keys (total_time, preprocessing_time, maintenance_time, rerank_time,
# graph_generation_time) from matching real runs in REAL_RESULTS_DIRS onto simulated runs.
REAL_TIMINGS = os.environ.get('REAL_TIMINGS', '1') != '0'
REAL_DATASETS = os.environ.get('REAL_DATASETS', '').split()
_REAL_DEFAULT = os.path.normpath(os.path.join(_REPO_ROOT, '..', 'results'))
REAL_RESULTS_DIRS = [d for d in os.environ.get('REAL_RESULTS_DIR', _REAL_DEFAULT).split(os.pathsep) if d]
RAGAS_FROM_SIMULATED = os.environ.get('RAGAS_FROM_SIMULATED', '1') != '0'
REAL_FALLBACK = os.environ.get('REAL_FALLBACK', '1') != '0'
GRID_METHODS = ('bins', 'pacmann', 'tree')
# Load vec0 client-storage sweep runs (bins_vec0_..._vb<B>_vr<R>_ib<I>) alongside regular PILLAR-Bin configs.
INCLUDE_VEC0_SWEEP = os.environ.get('INCLUDE_VEC0_SWEEP', '1') != '0'
# Methods left out of every client-storage comparison: their client_storage_mb is set to NaN at load time (the reported
# value stays in client_storage_mb_reported), so any plot or table with client storage on an axis skips them and every
# other metric keeps them. Tiptoe (centroids only: 0.001-17 MB; it downloads a 35-42 MB token per query instead) and
# Coeus (a 0.19 MB secret key; it sends 5-814 MB per query) dominate client storage outright, which hides the
# PILLAR vs PACMANN comparison. STORAGE_EXCLUDE_METHODS="" puts them back.
STORAGE_EXCLUDE_METHODS = os.environ.get('STORAGE_EXCLUDE_METHODS', 'tiptoe coeus').split()

# Runs of ANY method whose client storage is >= MAX_CLIENT_FRACTION x the dataset's embedding DB (EMBED_DB_MB) are
# dropped by load_results(): at that point the client might as well download the embeddings. The default (1.0) drops
# every run whose client keeps more than the whole embedding DB. FILTER_CLIENT_STORAGE=0 keeps every run (or pass
# filter_client=False); MAX_CLIENT_FRACTION=2/3 etc. moves the cut. Dropped runs are in load_results.DROPPED.
FILTER_CLIENT_STORAGE = os.environ.get('FILTER_CLIENT_STORAGE', '1') != '0'
# Datasets the filter never applies to (space-separated). SciFact by default: its embedding DB is 3.8 MB, so the
# filter dropped all but 6 of PILLAR-Bin's 2114 runs there while Tree / PACMANN (every run above it) were exempt.
# CLIENT_FILTER_EXEMPT="" applies the filter to SciFact too.
CLIENT_FILTER_EXEMPT = os.environ.get('CLIENT_FILTER_EXEMPT', 'scifact').split()
# (method, dataset) pairs the filter never applies to, on top of the whole datasets above. PILLAR-Tree on NQ by
# default: its smallest client (2.3 GB) is above NQ's 1.96 GB embedding file, so the filter would drop all 276 runs.
# CLIENT_FILTER_EXEMPT_PAIRS="tree:nq bins:fever" (method:dataset, space-separated); "" applies the filter to tree/nq too.
CLIENT_FILTER_EXEMPT_PAIRS = {tuple(p.split(':', 1)) for p in
                              os.environ.get('CLIENT_FILTER_EXEMPT_PAIRS', 'tree:nq').split() if ':' in p}
MAX_CLIENT_FRACTION = float(os.environ.get('MAX_CLIENT_FRACTION', 1.0))
# The filter used to keep every run of a method on a dataset when it would drop all of them. Off (strict) by default:
# a run at or above the embedding DB size is never loaded. KEEP_IF_ALL_DROPPED=1 brings the old safety net back.
KEEP_IF_ALL_DROPPED = os.environ.get('KEEP_IF_ALL_DROPPED', '0') == '1'
# Size (MB = 2^20 bytes, like DBSizeInBytesMB / ClientStorageMB) of <dataset>_corpus_embed_f32.npy
# (docs x 192 dims x float32 + .npy header).
EMBED_DB_MB = {
    'scifact': 3.8,
    'msmarco': 6475.9,
    'nq': 1964.0,
    'fever': 3967.2,
    'msmarco-v2-25m': 18310.5,
    'msmarco-v2-50m': 36621.1,
    'msmarco-v2': 101341.0,
}
# Piano's offline phase (hint refreshes: the client streams each PIR DB again every ~sqrt(n) ln n lookups) is NOT in
# TotalWANTime / TotalLANTime / TotalByteSent. INCLUDE_PREPROC=1 adds it to wan_time, lan_time and comm_kb at load time
# (load_results.include_preproc; the online-only values stay in wan_time_online / lan_time_online / comm_kb_online).
# Where it comes from: PreprocBytes / PreprocWANTime / PreprocLANTime (runs from 2026-11-16 on, every method), else for
# PILLAR-Tree the per-stage refresh counts every tree run records (Stage<N>TotalPreProc x Stage<N>DBSizeInBytesMB).
# Older PILLAR-Bin / PACMANN runs recorded no count: PREPROC_MISSING='drop' (default) leaves them out so no method is
# compared with its refreshes against one without; 'keep' keeps them online-only (and logs how many).
# Tiptoe: INCLUDE_PREPROC=1 also adds its per-query token's WAN / LAN (TiptoeOffline*Time); the token's bytes are
# always in its comm_kb. Coeus has no offline phase.
INCLUDE_PREPROC = os.environ.get('INCLUDE_PREPROC', '1') == '1'
PREPROC_MISSING = os.environ.get('PREPROC_MISSING', 'drop')
# SERVER_TIME_IN_NET (off by default since 2026-12-07; SERVER_TIME_IN_NET=1 turns it on for every plot): wan_time /
# lan_time also include the server's computation, so they are end-to-end latencies. main.py turns it on for one plot
# only (plot_pareto_vs_latency) with load_results.with_server_time(). Every run gets its per-query real answer time (TotalAnswerTime / NumQueries of the REAL run, so a real
# sweep with another query count than the simulated one still lines up) added to both; a simulated run without a real
# run that has TotalAnswerTime is dropped. Network-only values stay in wan_time_net / lan_time_net (and the
# _s1 / _vec split keys stay network-only). load_results.include_server_time. SERVER_TIME_IN_NET=0: network only.
SERVER_TIME_IN_NET = os.environ.get('SERVER_TIME_IN_NET', '0') == '1'
FIGURE_DIR = os.path.join(_HERE, 'figures')
WRITE_TEXT_FILES = os.environ.get('WRITE_TEXT_FILES', '0') == '1'   # off: only the PDFs land in FIGURE_DIR,
                        # tables are printed to the terminal but no .md / .csv is written (best_configs.py,
                        # plot_dataset_costs.py). WRITE_TEXT_FILES=1 python main.py, or set True here

# Paths to datasets and tree artifacts; override with DATASETS_ROOT / TREE_DATA_DIR.
DATASETS_ROOT = os.environ.get('DATASETS_ROOT', os.path.normpath(os.path.join(_REPO_ROOT, '..', 'datasets')))
TREE_DATA_DIR = os.environ.get('TREE_DATA_DIR', os.path.normpath(os.path.join(_REPO_ROOT, 'data')))
# The qrels each dataset's MRR / Recall were computed with (main.go GetDatasets, baselines/common.py), relative to
# DATASETS_ROOT. A dataset not listed uses the generic layout <dataset>/qrels/test.tsv (nq, fever, msmarco-v2, ...).
QRELS_FILES = {
    'msmarco':        'msmarco/qrels/qrels.dev.tsv',
    'scifact':        'scifact/qrels/test.tsv',
    'nq':             'nq/qrels/test.tsv',
    'fever':          'fever/qrels/test.tsv',
    'msmarco-v2':     'msmarco-v2/qrels/test.tsv',
    'msmarco-v2-25m': 'msmarco-v2-25m/qrels/test.tsv',
    'msmarco-v2-50m': 'msmarco-v2-50m/qrels/test.tsv',
}

# Confidence intervals of the quality metrics (confidence.py), over the queries: each run's MRR / Recall / RAGAS
# score is a mean of per-query scores (results_reRank.json + qrels, rag_ragas_*.csv), and the CI says how much that
# mean would move with another sample of queries. CI_METHOD 'bootstrap' (percentile, CI_BOOT resamples) or 't'
# (Student t on the per-query standard error).
CI_LEVEL = float(os.environ.get('CI_LEVEL', '0.95'))
CI_METHOD = os.environ.get('CI_METHOD', 'bootstrap')
CI_BOOT = int(os.environ.get('CI_BOOT', '2000'))
CI_SEED = 0
CI_MISMATCH_TOL = 5e-3   # recomputed mean vs metadata.json; bigger gaps are logged (wrong qrels, partial RAGAS CSV)

# RAGAS scores: runs scored on every query write faithfulness / answer_relevancy; runs scored only on the seeded
# 1000-query sample (rag-eval LIMIT=1000) write faithfulness_q1000 / answer_relevancy_q1000. With this on, a run
# with no full-set score falls back to its sample score (run['rag_sample'] = True); RAGAS_SAMPLE_FALLBACK=0 leaves it NaN.
RAGAS_SAMPLE_FALLBACK = os.environ.get('RAGAS_SAMPLE_FALLBACK', '1') != '0'
# Non-private baselines (baselines.py writes <dataset>_k<k>.json): searched in these folders
BASELINES_DIRS = [d for d in os.environ.get('BASELINES_DIRS', os.pathsep.join([
    os.path.join(_HERE, '../baselines_out'), os.path.join(_HERE, '../baselines'),
    os.path.join(DATASETS_ROOT, 'baselines')])).split(os.pathsep) if d]

LOG_LEVEL = logging.INFO   # logging.DEBUG also prints every folder as it is parsed

# ==========================================
# EXPERIMENT SETTINGS
# ==========================================

K_MAIN = 10      # k for the method comparison plots
K_ABLATION = 10    # k for the bins ablations (the dpb=1500 sweep only exists at k10 right now)

BINS_FIXED_DPB = 1500                                  # docs per bin when sweeping bin size
BINS_FIXED_BS = {'msmarco': 1000000, 'scifact': 5000}  # bin size when sweeping docs per bin; a dataset not
                        # listed uses the bin size with the most dpb values (pu.fixed_bs)

# ==========================================
# ORDER, NAMES, COLOURS (Okabe-Ito)
# ==========================================

# Additional private baselines (set to [] to omit from comparison plots).
EXTRA_BASELINES = ['coeus', 'tiptoe']

METHOD_ORDER = ['bins', 'tree', 'pacmann'] + EXTRA_BASELINES   # order of lines, bars and legend entries

METHOD_LABELS = {'bins': 'PILLAR-Bin', 'tree': 'PILLAR-Tree', 'pacmann': 'PACMANN',
                 'tiptoe': 'Tiptoe', 'coeus': 'Coeus'}
METHOD_COLORS = {'bins': '#009E73', 'tree': '#E69F00', 'pacmann': '#0072B2',
                 'coeus': '#111111', 'tiptoe': '#CC79A7'}
METHOD_MARKERS = {'bins': 's', 'tree': '^', 'pacmann': 'o', 'coeus': 'v', 'tiptoe': 'D'}
METHOD_HATCHES = {'bins': '///', 'tree': 'xxx', 'pacmann': '',
                  'coeus': '\\\\', 'tiptoe': '...'}   # greyscale-safe second channel

# Methods whose 'mrr' is read from MRRPreReRank instead of MRR: the local
# cosine rerank is part of our pipeline, not theirs, so they are compared on
# the list they actually return. 'mrr_pre_rerank' keeps the same value and the
# reranked number is still loaded as 'mrr_reranked' (see load_results.py)
MRR_FROM_PRE_RERANK = {'coeus', 'tiptoe'}

# Primary datasets for multi-dataset figures.
PAPER_DATASETS = ['msmarco', 'scifact', 'fever', 'nq', 'msmarco-v2-25m', 'msmarco-v2-50m']
# All supported datasets.
ALL_DATASETS = ['scifact', 'msmarco', 'nq', 'fever', 'msmarco-v2-25m', 'msmarco-v2-50m', 'msmarco-v2']
NEW_DATASETS = ['nq', 'fever', 'msmarco-v2-25m', 'msmarco-v2-50m', 'msmarco-v2']
# Named groups for DATASETS below
DATASET_GROUPS = {'paper': ['msmarco', 'scifact'], 'new': NEW_DATASETS, 'all': ALL_DATASETS,
                  'v2': ['msmarco-v2-25m', 'msmarco-v2-50m', 'msmarco-v2']}


def _parse_datasets(text):
    """'nq,fever' / 'nq fever' / 'new' / 'paper,nq' -> a list of dataset names, groups expanded, duplicates dropped."""
    out = []
    for item in re.split(r'[\s,]+', text.strip()):
        out += DATASET_GROUPS.get(item, [item] if item else [])
    return list(dict.fromkeys(out))


# Datasets looped over by plots and best_configs.py (override with DATASETS=paper|new|v2|all or comma list).
DATASETS = _parse_datasets(os.environ.get('DATASETS', 'all'))

DATASET_LABELS = {'msmarco': 'MS MARCO', 'scifact': 'SciFact', 'nq': 'NQ', 'fever': 'FEVER',
                  'msmarco-v2-25m': 'MS MARCO v2 (25M)',
                  'msmarco-v2-50m': 'MS MARCO v2 (50M)', 'msmarco-v2': 'MS MARCO v2'}
DATASET_COLORS = {'msmarco': '#CC79A7', 'scifact': '#F0E442', 'nq': '#56B4E9', 'fever': '#999999',
                  'msmarco-v2-25m': '#882255', 'msmarco-v2-50m': '#AA4499', 'msmarco-v2': '#332288'}
DATASET_MARKERS = {'msmarco': 'o', 'scifact': 's', 'nq': 'D', 'fever': 'v', 'msmarco-v2-25m': 'P',
                   'msmarco-v2-50m': 'X', 'msmarco-v2': '*'}

BASELINE_LINESTYLE = ':'   # dotted reference lines (e.g. PACMANN DB size)

# Tree PIR stages, used by the stacked latency bars.
STAGE_ORDER = ['s1', 's2', 's3']
STAGE_LABELS = {'s1': 'Stage 1', 's2': 'Stage 2', 's3': 'Stage 3'}
STAGE_COLORS = {'s1': '#0072B2', 's2': '#56B4E9', 's3': '#E69F00'}
STAGE_HATCHES = {'s1': '', 's2': '///', 's3': 'xxx'}

# Bins DB layouts, used wherever vec0 and vec1 are compared directly.
VEC_LABELS = {1: '1-stage (single DB)', 0: '2-stage (split DBs)'}
VEC_COLORS = {1: '#009E73', 0: '#D55E00'}
VEC_HATCHES = {1: '', 0: '///'}

# ==========================================
# METRICS
# ==========================================

# Run key (see load_results.py) -> axis label and which direction is better.
# 'better' is what keep_improving() uses. '{k}' is filled in by label().
METRICS = {
    'mrr':                {'label': 'MRR@{k}',            'better': 'higher'},
    'mrr_pre_rerank':     {'label': 'MRR@{k} (no rerank)', 'better': 'higher'},
    'recall':             {'label': 'Recall@{k}',         'better': 'higher'},
    'recall_pre_rerank':  {'label': 'Recall@{k} (no rerank)', 'better': 'higher'},
    'faithfulness':       {'label': 'Faithfulness',       'better': 'higher'},
    'answer_relevancy':   {'label': 'Relevancy',   'better': 'higher'},
    'lan_time':           {'label': 'LAN Latency (s)',    'better': 'lower'},
    'wan_time':           {'label': 'Latency (s)',    'better': 'lower'},
    'total_time':         {'label': 'Computation (s)',    'better': 'lower'},
    'rerank_time':        {'label': 'Rerank Time (s)',    'better': 'lower'},
    'comm_kb':            {'label': 'Comm (KB)', 'better': 'lower'},
    'db_size_mb':         {'label': 'DB Size (MB)',       'better': 'lower'},
    'client_storage_mb':  {'label': 'Client Storage (MB)', 'better': 'lower'},
    'bs':                 {'label': 'Hash Table Size (log)',           'better': 'lower'},
    'dpb':                {'label': 'Docs per Bin (log)',       'better': 'lower'},
    'maintenance_time': {'label': 'Preprocessing (s)', 'better': 'lower'},
    'preproc_rounds': {'label': 'Preproc. Rounds', 'better': 'lower'},
    'pir_rounds': {'label': 'PIR Rounds', 'better': 'lower'},
}


# Better-direction badge that add_arrow() puts after an axis label: a ring with
# an arrow pointing up the page (higher is better) or down (lower is better).
# Drawn as shapes, not a font glyph, so the arrow is always centred in the ring.
ARROW_SIZE = 0.75         # ring diameter, as a fraction of the label's font size
ARROW_RING_LW = 0.6       # ring line width, in points
ARROW_LENGTH = 0.65       # arrow length, as a fraction of the ring diameter
ARROW_SHAFT_LW = 0.9      # arrow shaft line width, in points
ARROW_HEAD = (0.3, 0.3)   # arrow head (length, width), as fractions of the ring diameter
ARROW_GAP = 2             # gap between the label and the ring, in points


def _metric_meta(key):
    base = key.replace('_bm25', '').replace('_vec', '')
    return METRICS.get(key, METRICS.get(base, {'label': key}))


def label(key, k=K_MAIN):
    """Axis label for a run key. Split keys ('lan_time_vec') fall back to the base key.
    Use add_arrow() on the resulting label to show the better direction."""
    text = _metric_meta(key)['label'].format(k=k)
    if key.endswith('_bm25'):
        text = 'BM25 DB ' + text
    elif key.endswith('_vec'):
        text = 'Vec DB ' + text
    return text


def add_arrow(text, key, axis):
    """Put a better-direction arrow just after an axis label.

    `text` is the Text that set_xlabel / set_ylabel / fig.supxlabel returns.
    The badge (see ARROW_*) is its own artist, positioned relative to the
    label's bbox at draw time so it follows the label wherever layout puts it.
    Does nothing for swept parameters with no 'better' direction."""
    better = _metric_meta(key).get('better')
    if not better:
        return None
    color = text.get_color()
    size = text.get_fontsize() * ARROW_SIZE   # DrawingArea units are points
    c = size / 2
    sign = 1 if better == 'higher' else -1
    tip = c + sign * size * ARROW_LENGTH / 2
    tail = c - sign * size * ARROW_LENGTH / 2
    head_len, head_w = size * ARROW_HEAD[0], size * ARROW_HEAD[1]
    base = tip - sign * head_len

    badge = DrawingArea(size, size, clip=False)
    badge.add_artist(Circle((c, c), c - ARROW_RING_LW / 2, fc='none', ec=color, lw=ARROW_RING_LW))
    badge.add_artist(Line2D([c, c], [tail, base + sign * 0.2], color=color, lw=ARROW_SHAFT_LW,
                            solid_capstyle='butt'))   # runs slightly into the head, so no gap
    badge.add_artist(Polygon([(c, tip), (c - head_w / 2, base), (c + head_w / 2, base)],
                             closed=True, fc=color, ec='none'))

    if axis == 'x':   # to the right of the label
        pos = dict(xy=(1, 0.5), xybox=(ARROW_GAP, 0), box_alignment=(0, 0.5))
    else:             # above the rotated label
        pos = dict(xy=(0.5, 1), xybox=(0, ARROW_GAP), box_alignment=(0.5, 0))
    arrow = AnnotationBbox(badge, xycoords=text, boxcoords='offset points',
                           frameon=False, pad=0, **pos)
    text.figure.add_artist(arrow)
    return arrow


# ==========================================
# SIZES AND FONTS
# ==========================================

FIG_SIZE = (1.5, 0.7)   # (width, height) in inches, sized for two-column paper figures

FONT_SIZE = 8          # axis labels and titles
TICK_SIZE = 8          # tick labels
LEGEND_SIZE = 8         # legend text
SUP_TITLE_SIZE = 12         # Larger font size for big titles
LINE_WIDTH = 1.0
MARKER_SIZE = 4.0

# Shared legend look. Position (loc / bbox_to_anchor / ncol) is set in each plot file.
LEGEND_STYLE = dict(frameon=False, fontsize=LEGEND_SIZE, handlelength=1.0,
                    handletextpad=0.25, columnspacing=0.9, borderaxespad=0.1)

# The method legend (pu.method_legend), used by every plot with a line or bar
# per method: under the figure, one line per row, each line centred
METHOD_LEGEND_ROWS = [['bins', 'tree'], ['pacmann'] + EXTRA_BASELINES]
METHOD_LEGEND_LABELS = {'bins': 'PILLAR-Bin (Ours)', 'tree': 'PILLAR-Tree (Ours)',
                        'pacmann': 'PACMANN', 'tiptoe': 'Tiptoe', 'coeus': 'Coeus'}
METHOD_LEGEND_STYLE = dict(fontsize=15, columnspacing=0.25,   # columnspacing in font-size units
                           borderpad=0, borderaxespad=0)      # no padding, so the lines sit close
METHOD_LEGEND_LINE_GAP = 2   # gap above each line (and under the figure), in points


def setup_style():
    """Call once before plotting."""
    plt.rcParams.update({
        'font.family':       'serif',
        'font.serif':        ['Times New Roman', 'Nimbus Roman', 'Liberation Serif', 'DejaVu Serif'],
        'mathtext.fontset':  'stix',
        'font.size':         FONT_SIZE,
        'axes.titlesize':    FONT_SIZE,
        'axes.labelsize':    FONT_SIZE,
        'xtick.labelsize':   TICK_SIZE,
        'ytick.labelsize':   TICK_SIZE,
        'legend.fontsize':   LEGEND_SIZE,
        'axes.spines.top':   False,
        'axes.spines.right': False,
        'axes.grid':         True,
        'axes.axisbelow':    True,
        'grid.color':        '#DDDDDD',
        'grid.linewidth':    0.6,
        'axes.titlepad':     4,
        'axes.labelpad':     2,
        'lines.linewidth':   LINE_WIDTH,
        'lines.markersize':  MARKER_SIZE,
        'hatch.linewidth':   0.6,
        'savefig.format':    'pdf',
        'savefig.bbox':      'tight',
        'savefig.pad_inches': 0.02,
        'pdf.fonttype':      42,   # embed TrueType so text stays selectable
    })


def setup_logging():
    logging.basicConfig(level=LOG_LEVEL, format='[%(levelname)s] %(name)s: %(message)s')
    for noisy in ('fontTools', 'matplotlib'):
        logging.getLogger(noisy).setLevel(logging.WARNING)   # PDF font subsetting spams INFO
