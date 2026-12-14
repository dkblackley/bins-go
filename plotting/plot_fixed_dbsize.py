"""
WAN latency against database size at a fixed fraction of exact dense's Recall@10: x = the dataset's size (documents:
MS MARCO V1 8.8M, MS MARCO v2 25M and 50M), y = each method's fastest WAN there, one line per method (PILLAR-Bin,
PILLAR-Tree, PACMANN).

    figures/fixed_dbsize_wan_time.pdf      (one PDF per ROWS entry; ROWS = ['wan_time', 'recall'] also draws the
                                            Recall@10 of the same picks)

On each dataset the target is T = FRACTION x the non-private exact dense Recall@10 (baselines.json 'Dense', the same
reference plot_fixed_fraction.py uses). RULE = 'match' (default): a config counts when its raw Recall@10 is within
T +/- TOL, or T +/- TOL_FALLBACK only for a method with nothing there (frozen_values.matching, the rule of every
fixed-score script); RULE = 'at_least': every config with Recall@10 >= T counts (plot_fixed_fraction.py's rule). Of
those, the lowest WAN is the method's point (ties to the higher Recall@10). At each size the method with the lowest
WAN is bigger, outlined and on top, as in plot_fixed_storage.py. The terminal gets the numbers and every pick's folder.

The look (CONFIG: POINTS AND LINES / LAYOUT) is plot_fixed_storage.py's, drawn with fixed_sweep.py's panel code.

    python plot_fixed_dbsize.py
or from main.py:
    plot_fixed_dbsize.make_plots(all_data)
"""

import os
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

import fixed_sweep
import frozen_values as fv
import globals as g
import load_results
import plot_dataset_costs as pdc
import plot_utils as pu
import working_rebuttal as wr

# ======================================================================
# CONFIG: WHAT IS PLOTTED
# ======================================================================

K = g.K_MAIN
DATASETS = ['msmarco', 'msmarco-v2-25m', 'msmarco-v2-50m']   # left to right (sorted by size)
METHODS = ['bins', 'tree', 'pacmann']
BINS_FILTER = {}
ROWS = ['wan_time']                  # y key of each figure; add 'recall' to also see the matched Recall@10
NEED = ['mrr', 'recall', 'wan_time']
MIN_MRR = 0.01                       # drop grid-search leftovers whose rounded-down MRR@10 is below this

SCORE = 'mrr'                     # 'recall' (Recall@10) or 'mrr' (MRR@10)
FRACTION = 0.7                      # of the reference's score
REFERENCE = 'Dense'                  # baselines.json key: 'Dense' (exact dense), 'BM25', 'HybridRRF'
RULE = 'at_least'                       # 'match': score within T +/- TOL (fallback TOL_FALLBACK); 'at_least': score >= T
TOL = fv.TOL
TOL_FALLBACK = fv.TOL_FALLBACK

# ======================================================================
# CONFIG: THE AXES
# ======================================================================

X_LABEL = 'Database Size'
X_CATEGORICAL = True     # True: the datasets evenly spaced; False: x proportional to the document count
X_PAD = 0.2              # x margin either side of the first / last dataset, in units of the gap between them
X_TICK_ROTATION = 0
X_TICK_LABELS = {'msmarco': 'V1 (8.8M)', 'msmarco-v2-25m': 'V2 (25M)', 'msmarco-v2-50m': 'V2 (50M)'}
                         # a dataset not listed: its document count, e.g. '138M'
X_TABLE = '{t:g}M docs'

TIME_FMT = fixed_sweep.time_fmt(s_from=0.1, dp=2)

AXES = {
    'wan_time': dict(label='WAN Latency', fmt=TIME_FMT, log=False),
    'lan_time': dict(label='LAN Latency', fmt=TIME_FMT, log=True),
    'mrr':      dict(fmt='%.2f'),
    'recall':   dict(fmt='%.2f'),
}
Y_TICKS = 4
Y_PAD = 0.3
Y_FIT = 'all'

# ======================================================================
# CONFIG: POINTS AND LINES (as plot_fixed_storage.py)
# ======================================================================

POINTS = 'picks'
CANDIDATE_X = 'target'
FADE_ALPHA = 0.25
FADE_SIZE = 0.5
DODGE = 0

MARKER = 'o'
PER_METHOD_MARKERS = False
MARKER_SIZE = 5
WIN_DP = 3
WIN_TIE_BREAK = 'wan_time'
WIN_SIZE = 1.3
WIN_EDGE = 0.9
WIN_ALPHA = 1.0
LOSE_SIZE = 1.0
LOSE_ALPHA = 1.0

LINES = True
LINE_WIDTH = g.LINE_WIDTH
LINE_STYLE = '-'
LINE_ALPHA = 1.0
LINE_ACROSS_GAPS = False

Z_FADED = 2
Z_LINES = 3
Z_LOSE = 4
Z_WIN = 5
STACK_ORDER = None
LOG_POINTS = False

# ======================================================================
# CONFIG: LAYOUT, TITLES, LEGEND, OUTPUT
# ======================================================================

PANEL_SIZE = (3.0, 1.8)
SUPTITLE = 'PPRAG Latency on Larger Databases'   # may use {ylabel}, {pct}, {ref}, {score}; None for none
SUPTITLE_YLABEL = {'wan_time': 'Latency'}
SUPTITLE_SIZE = 14
REF_NAME = {'Dense': 'Exact Dense', 'BM25': 'BM25', 'HybridRRF': 'Fused Hybrid'}
SCORE_LABEL = {'mrr': 'MRR@10', 'recall': 'Recall@10'}

X_LABEL_SIZE = 14
Y_LABEL_SIZE = g.FONT_SIZE
TICK_SIZE = 10
SHOW_ARROWS = True
LOG_SUFFIX = ' (log)'
GRID = True

LEGEND = True
LEGEND_ROWS = None           # None = g.METHOD_LEGEND_ROWS (Bin and Tree on the first line, PACMANN under them)
LEGEND_MARKER_SIZE = 6
LEGEND_STYLE = dict(handlelength=1.5, fontsize=12)

FIG_NAME = 'fixed_dbsize'
PRINT_TABLE = True
WRITE_FILES = g.WRITE_TEXT_FILES


# ======================================================================
# PICKS
# ======================================================================

def reference(d):
    v = (wr.nonprivate(d) or {}).get(REFERENCE)
    if not isinstance(v, dict):
        return None
    return v.get(SCORE_LABEL[SCORE], v.get('MRR' if SCORE == 'mrr' else 'Recall'))


def millions(d):
    n, _ = wr.doc_count(d)
    return n / 1e6 if n else None


def candidates(runs, t):
    """(the runs at score t, how they qualified)"""
    if RULE == 'at_least':
        return [r for r in runs if r[SCORE] >= t - 1e-9], '>='
    if RULE != 'match':
        raise ValueError(f"RULE must be 'match' or 'at_least', not {RULE!r}")
    cands, w = fv.matching(runs, t, SCORE, tol=TOL, fallback=TOL_FALLBACK)
    return cands, (f'±{w}' if w else '')


def pick(cands):
    return min(cands, key=lambda r: (r['wan_time'], -r[SCORE]))


def run_x(r):   # fixed_sweep's faint candidates (POINTS = 'fade') sit at their dataset's x anyway
    return None


def compute(nested_data):
    """[(dataset, x = million docs, T, {method: (pick or None, cands, window)})], datasets without a reference or
    size left out"""
    out = []
    for d in DATASETS:
        ref, x = reference(d), millions(d)
        if not pu.is_number(ref) or not x:
            pu.log.warning('%s: no %s %s reference or document count for %s, skipped', __name__, REFERENCE, SCORE, d)
            continue
        t = FRACTION * ref
        per_method = fixed_sweep.usable_runs(nested_data, sys.modules[__name__], d, NEED)
        picks = {}
        for m in METHODS:
            cands, w = candidates(per_method.get(m, []), t)
            picks[m] = (pick(cands) if cands else None, cands, w)
        out.append((d, x, t, picks))
    return out


# ======================================================================
# PLOT
# ======================================================================

def figure(res, y_key, name):
    cfg = sys.modules[__name__]
    methods = [m for m in METHODS if any(picks[m][0] is not None for _, _, _, picks in res)]
    xs = [x for _, x, _, _ in res]
    sw = {m: [(x, cands, p) for (_, x, _, picks) in res for p, cands, _ in [picks[m]]] for m in methods}

    fig, ax = plt.subplots(figsize=PANEL_SIZE, layout='constrained')
    if X_CATEGORICAL:
        idx = list(range(len(xs)))
        pos = lambda v: float(np.interp(v, xs, idx))
        ticks = idx
    else:
        pos = lambda v: v
        ticks = xs
    off, step = fixed_sweep.offsets(cfg, methods, ticks)
    ax.grid(GRID, which='major')
    ax.tick_params(labelsize=TICK_SIZE)
    vals = fixed_sweep.draw_panel(ax, cfg, sw, y_key, off, pos) if sw else []

    ax.set_xlim(ticks[0] - step * X_PAD, ticks[-1] + step * X_PAD)
    ax.xaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.xaxis.set_major_formatter(ticker.FixedFormatter([X_TICK_LABELS.get(d) or f'{x:g}M' for d, x, _, _ in res]))
    if X_TICK_ROTATION:
        ax.tick_params(axis='x', labelrotation=X_TICK_ROTATION)

    spec = fixed_sweep.axis_spec(cfg, y_key, None)
    y_log = pdc.apply_axis(ax, 'y', spec, pdc.fit_limits(spec, vals))
    fixed_sweep.snap_y_ticks(ax, cfg, spec, vals, y_log)
    if X_LABEL:
        ax.set_xlabel(X_LABEL, fontsize=X_LABEL_SIZE)
    text = ax.set_ylabel(spec['label'] + (LOG_SUFFIX if y_log else ''), fontsize=Y_LABEL_SIZE)
    if SHOW_ARROWS:
        g.add_arrow(text, y_key, 'y')
    if SUPTITLE:
        fig.suptitle(SUPTITLE.format(ylabel=SUPTITLE_YLABEL.get(y_key) or spec['label'], pct=round(FRACTION * 100),
                                     ref=REF_NAME.get(REFERENCE, REFERENCE), score=SCORE_LABEL[SCORE]),
                     fontsize=SUPTITLE_SIZE)
    if LEGEND:
        fixed_sweep.add_legend(fig, cfg, set(methods))
    return pu.save_figure(fig, name)


# ======================================================================
# TERMINAL
# ======================================================================

def table(res):
    rule = f'{SCORE_LABEL[SCORE]} >= T' if RULE == 'at_least' else f'{SCORE_LABEL[SCORE]} within T ± {TOL} (fallback ± {TOL_FALLBACK})'
    heads = [f"{X_TICK_LABELS.get(d) or X_TABLE.format(t=x)} (T={t:.3f})" for d, x, t, _ in res]
    out = [f'### lowest WAN at {round(FRACTION * 100)}% of {REFERENCE} {SCORE_LABEL[SCORE]} ({rule})', '',
           '| Method | ' + ' | '.join(heads) + ' |', '|---|' + '---|' * len(heads)]
    for m in METHODS:
        cells = []
        for _, _, _, picks in res:
            p, cands, w = picks[m]
            cells.append('n/a' if p is None else
                         f"{fixed_sweep.fmt_value('wan_time', p['wan_time'])}s "
                         f"({SCORE_LABEL[SCORE]} {p[SCORE]:.4f}, {len(cands)} cfg {w})")
        out.append(f'| {g.METHOD_LABELS.get(m, m)} | ' + ' | '.join(cells) + ' |')
    out += ['', 'n/a = no config of that method at the target.', '-' * 72]
    for d, x, t, picks in res:
        for m in METHODS:
            p = picks[m][0]
            out.append(f"{g.DATASET_LABELS.get(d, d):<20} {m:<8} "
                       + (f"{p['config']}  ({p['folder']})" if p is not None else 'none'))
    return '\n'.join(out)


# ======================================================================
# MAIN
# ======================================================================

def make_plots(nested_data, rows=None, name=None):
    rows, name = list(rows or ROWS), name or FIG_NAME
    res = compute(nested_data)
    if not res:
        pu.log.warning('%s: nothing to plot', __name__)
        return []
    paths = [figure(res, y, f'{name}_{y}') for y in rows]
    if PRINT_TABLE:
        text = table(res)
        print('\n' + text)
        if WRITE_FILES:
            path = os.path.join(g.FIGURE_DIR, f'{name}.md')
            with open(path, 'w') as fh:
                fh.write(text + '\n')
            pu.log.info('saved %s', path)
    return paths


if __name__ == '__main__':
    g.setup_logging()
    g.setup_style()
    make_plots(load_results.load_results(g.RESULTS_DIR, only_grid=False))   # every run, like the fixed-MRR scripts
