"""
WAN latency across the whole quality range, up to exact dense: x = an MRR@10 (or Recall@10) value T, y = WAN, one
panel per dataset, a line per method.

    figures/pareto_sweep_mrr.pdf      (SCORE = 'mrr')
    figures/pareto_sweep_recall.pdf   (SCORE = 'recall')

Like plot_fixed_mrr.py / plot_fixed_recall.py, but built to show the whole trade-off rather than a few hand-picked
values, and to be robust to configs that "jump" around a fixed value:

  * targets: every STEP from START up to the dataset's exact-dense score (../baselines.json, the same reference
    plot_fixed_fraction.py and plot_best_mrr.py use), so the steps are evenly sized on every dataset. A dotted
    vertical line marks exact dense. TARGETS[dataset] overrides the generated list.
  * default (CANDIDATES = 'at_least'): the method's point at T is the lowest WAN of any config with a score >= T, the
    cheapest way that method reaches T (its Pareto frontier read off at T). It can't go down as T goes up.
    The options below are for CANDIDATES = 'all' / 'pareto' only. They average over a window, and that mean depends
    on how many slow, dominated configs the grid happens to put near T, so it jumps (e.g. PACMANN on SciFact:
    mean 1.05 s at 0.5 from 3 configs, 0.52 s at 0.6).
  * window: a config counts at T when its raw score is in [T - WINDOW_BELOW, T + WINDOW_ABOVE], e.g. 0.05 / 0.05
    makes T = 0.35 take everything from 0.30 to 0.40. Widths adding up to STEP tile the axis (every config counted
    once): STEP / 2 each side rounds to the nearest target, 0 / STEP rounds down (every point reaches its T). A
    wider window overlaps neighbouring targets and smooths more; a narrower one drops configs between targets.
  * aggregate: the method's point at T is the MEAN (AGG) of every matching config's WAN, not one config. AGG = 'min'
    gives the old behaviour (fastest config in the window).
  * CANDIDATES = 'pareto' first drops each method's dominated configs (another config is both faster and better), so
    the mean is over the method's trade-off curve, not over every grid point.

The drawing is fixed_sweep.py's (shared with plot_fixed_mrr.py), so every CONFIG name below means the same as there.
The terminal gets a table per dataset (a row per method, a column per T) and, per point, how many configs it averages.

    python plot_pareto_sweep.py
    SCORE=recall python plot_pareto_sweep.py
or from main.py:
    plot_pareto_sweep.make_plots(all_data)                   # SCORE below
    plot_pareto_sweep.make_plots(all_data, score='recall')
"""

import json
import math
import os
import sys

import globals as g
import load_results
import fixed_sweep
import plot_utils as pu

# ======================================================================
# CONFIG: WHAT IS PLOTTED
# ======================================================================

SCORE = os.environ.get('SCORE', 'mrr')   # x axis: 'mrr' (MRR@10) or 'recall' (Recall@10)
K = g.K_MAIN
DATASETS = ['msmarco', 'fever']        # add more here (and to FIGURE_GROUPS)
METHODS = ['bins', 'tree', 'pacmann', 'tiptoe', 'coeus']   # line / legend order
SHOW_TIPTOE = True                      # True: Tiptoe drawn too
SHOW_COEUS = True                       # True: Coeus drawn too
BINS_FILTER = {}                         # e.g. {'vec': 1}: only single-DB bins runs
ROWS = ['wan_time']                      # y key of each panel row, e.g. ['wan_time', 'client_storage_mb']
MIN_MRR = 0.01                           # drop runs whose rounded-down MRR@10 is below this (0 = keep all)
SINGLE_POINT = {'coeus'}                 # methods drawn as ONE point (their best SCORE, ties to the lower WAN) instead of
                                         # a line; Coeus's WAN barely changes, so its line is just flat. The other
                                         # picks stay in the table. set() = every method gets its line

# ---- targets
STEP = 0.05                  # gap between targets
# STEP_BY_DATASET = {'scifact': 0.1}         # e.g. {'msmarco': 0.025}
STEP_BY_DATASET = {'fever': 0.1}   # FEVER's range is ~2.5x MSMARCO's; with START = 0.05 its targets are 0.05, 0.15, ... 0.75
START = 0.05                 # first target (every dataset); None = its step. 0.05 leaves MSMARCO as it was and offsets
                             # FEVER so its last target (0.75) catches the configs where tree overtakes bins
UP_TO = 'Dense'              # baselines.json entry the targets stop at ('Dense', 'BM25', 'HybridRRF'); None = up to
                             # the best config of any method
UP_TO_SLACK = 0.0            # also allow targets up to reference + this (e.g. STEP / 2 to include the next step)
TARGETS = {}                 # per dataset, overrides the generated list, e.g. {'msmarco': [0.1, 0.2, 0.3]}
MAX_TARGETS = 200            # safety: more targets than this per dataset is an error (a tiny STEP), not a huge loop
REQUIRE_ALL = False         # True: only keep targets where every shown method has at least one config

# ---- matching and averaging
WINDOW_BELOW = 0.025         # a config counts at T when its RAW score is in [T - WINDOW_BELOW, T + WINDOW_ABOVE]
WINDOW_ABOVE = 0.025         # (0.025 / 0.025 -> T = 0.35 takes 0.325 ... 0.375). One-sided: 0 / STEP keeps only
                             # configs that reach T ([T, T + STEP]); STEP / 0 only those up to T. Keep
                             # WINDOW_BELOW + WINDOW_ABOVE >= STEP, or configs between targets count nowhere
WINDOW_BY_DATASET = {'msmarco': 0.015, 'fever': 0.025}   # per dataset, in place of the two above: a number (both
                             # sides) or (below, above). Tightest values where bins/tree win every target with unbroken lines
AGG = 'min'                 # 'mean', 'median', 'gmean' (geometric mean, kinder to one slow outlier) or 'min'
                             # (the fastest config, like plot_fixed_mrr.py)
CANDIDATES = 'at_least'      # 'at_least': the lowest WAN of every config scoring >= T (window and AGG ignored): the
                             #   cheapest way to reach T, i.e. the Pareto frontier read off at T. It never goes down as T
                             #   goes up and doesn't depend on how many slow configs the grid happens to put near T.
                             # 'all': AGG over every config within the window round T (jumps around wherever the grid is
                             #   sparse or full of dominated configs, e.g. PACMANN on SciFact at 0.4-0.6);
                             # 'pareto': like 'all', but only each method's non-dominated configs
                             # (no other config of that method is both faster on PARETO_COST and better on SCORE)
PARETO_COST = 'wan_time'
MIN_COUNT = 1                # a method needs at least this many configs in the window to get a point at T

# ---- reference line
DENSE_LINE = False            # dotted vertical line at the UP_TO reference
DENSE_LINE_STYLE = dict(color='#555555', linewidth=0.9, linestyle=':', zorder=1)
DENSE_LABEL = 'Dense Baseline'        # small text by the line; None for none
DENSE_LABEL_SIZE = g.TICK_SIZE

# ======================================================================
# CONFIG: THE AXES
# ======================================================================

X_PAD = 0.4                  # x margin either side of the first / last target, in units of STEP
X_AT = 'target'              # where each point is drawn: 'target' = exactly on its T (the methods line up at each T);
                             # 'actual' = at its own score (the picked config's MRR@10, or the group's mean with AGG
                             # 'mean'). With 'actual', LINE_ACROSS_GAPS = True joins a method's points in x order
X_CATEGORICAL = False
X_TICK_ROTATION = 0
X_LABEL_EVERY = 2            # only every n-th target gets a tick label (1 = all); the gridlines stay on every target
                             # (datasets in X_TICKS ignore this)
# Exact x ticks (and gridlines) per score and dataset, in place of the target ticks above.
X_TICKS_BY_SCORE = {
    'mrr': {
        'msmarco': [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
        'fever':   [0.0, 0.15, 0.30, 0.45, 0.60, 0.75],
    },
    'recall': {
        'msmarco': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        'fever':   [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.9],
    },
}

X_TICK_FMT = '{:.2f}'        # X_TICKS labels (and the target ticks)
X_TICK_TRIM = True           # drop trailing zeros from those labels: 0.60 -> 0.6, 0.00 -> 0
X_TICKS_PAD = 0.0            # extra room left of the first tick, in units of STEP (0 = the axis starts on it)
X_TICKS_PAD_RIGHT = 0.5      # extra room right of the last tick, in units of STEP (0 = the axis ends on it)

# time ticks: clean trimmed seconds from 100 ms up (0.1s, 1s, 10s), ms below (50ms)
TIME_FMT = lambda v, _p=None: ('0' if not v else f'{v:g}s' if abs(v) >= 0.1 - 1e-12 else f'{v * 1000:g}ms')

AXES = {
    'wan_time':             dict(label='WAN Latency', fmt=TIME_FMT, log=True),
    ('msmarco', 'wan_time'): dict(lim=(0.045, 14), ticks=[0.1, 1, 10]),
    ('fever', 'wan_time'):   dict(lim=(0.08, 11), ticks=[0.1, 1, 10]),
    'lan_time':             dict(label='LAN Latency', fmt=TIME_FMT, log=True),
    'comm_kb':              dict(label='Data Sent', fmt='bytes', base='KB', log=True),
    'client_storage_mb':    dict(label='Client Storage', fmt='bytes', base='MB', log=True),
    'mrr':                  dict(fmt='plain', lim=(0, None)),
    'recall':               dict(fmt='plain', lim=(0, None)),
}
Y_TICKS = 5                  # y ticks per panel, bottom one at the lowest value drawn, top one at the highest
Y_TICK_DP = 1                # the bottom / top tick sit on values with this many decimals (seconds) from 100 ms up,
                             # whole ms below, so those labels are exact (round_y_tick); the ticks between stay evenly
                             # spaced and only their labels are rounded (TIME_FMT)
Y_START = {'msmarco': 0.05}  # per dataset, the bottom y tick (seconds) in place of the lowest point
Y_END = {'msmarco': 10}      # per dataset, the top y tick (seconds) in place of the highest point
Y_PAD = 0.25                 # (only without Y_PAD_PT) axis margin past the end ticks, in tick gaps
Y_PAD_PT = 3.5               # the axis ends exactly on the bottom / top tick, and those ticks sit this many points
                             # beyond the lowest / highest point (about a winning marker's radius, so it isn't cut).
                             # None = Y_PAD instead
SHARE_Y_ROW = False
Y_FIT = 'all'

# ======================================================================
# CONFIG: POINTS AND LINES (as in plot_fixed_mrr.py)
# ======================================================================

POINTS = 'picks'             # 'fade': also every config that went into a point, faint (shows the spread)
CANDIDATE_X = 'actual'       # (POINTS = 'fade') faint configs at their own score ('actual') or at T ('target')
FADE_ALPHA = 0.25
FADE_SIZE = 0.5
DODGE = 0

MARKER = 'o'
PER_METHOD_MARKERS = False
MARKER_SIZE = g.MARKER_SIZE
WIN_DP = 2
WIN_TIE_BREAK = 'wan_time'
WIN_ALONE = True             # True: a method that is the only one to reach T wins it (bold); False: no winner there
WIN_SIZE = 1.3
WIN_EDGE = 0.9
WIN_ALPHA = 1.0
LOSE_SIZE = 1.0
LOSE_ALPHA = 1.0

LINES = True
LINE_WIDTH = g.LINE_WIDTH
LINE_STYLE = '-'
LINE_ALPHA = 1.0
LINE_ACROSS_GAPS = False     # False: the line breaks where a method has nothing in the window

Z_FADED = 2
Z_LINES = 3
Z_LOSE = 4
Z_WIN = 5
STACK_ORDER = None

# ======================================================================
# CONFIG: LAYOUT, TITLES, LEGEND, OUTPUT
# ======================================================================

FIGURE_GROUPS = [['msmarco', 'fever']]   # one PDF per group; None = one PDF with every dataset
PER_DATASET = False
N_COLS = 2
PANEL_SIZE = (1.5, 0.85)     # (width, height) in inches of each panel's PLOT AREA (inside the spines); tick labels,
                             # axis labels, titles and the legend are added around it, so the PDF is bigger
PANEL_IS_PLOT_AREA = True    # False: PANEL_SIZE is the whole figure cell instead (labels squeezed into it)
WSPACE = 0.01
HSPACE = 0.01

PANEL_TITLE = '{dataset}'
TITLE_SIZE = g.FONT_SIZE
TITLE_WEIGHT = 'bold'        # dataset names over the panels
SUPTITLE_TEMPLATE = 'PPRAG Latency at Fixed {score}'   # {score} = MRR@10 / Recall@10; None for none
SUPTITLE_ON = None           # None = every figure
SUPTITLE_SIZE = g.SUP_TITLE_SIZE
SUPTITLE_OFFSET = 2

X_LABEL_SIZE = g.FONT_SIZE
X_LABEL_SHARED = True    # True: one X_LABEL centred under all the panels; False: one under each panel
X_LABEL_SHARED_SIZE = g.FONT_SIZE + 1   # font size of that shared label
X_LABEL_SHARED_OFFSET = 0   # points to move the shared label up (> 0, towards the panels) or down (< 0); 0 = layout default
Y_LABEL_SIZE = g.FONT_SIZE
TICK_SIZE = g.TICK_SIZE
X_LABEL_EVERY_ROW = False
Y_LABEL_EVERY_COL = False
Y_LABEL_Y = 0.45
ALIGN_LABELS = True
SHOW_ARROWS = True
LOG_SUFFIX = ' (log)'
GRID = True

LEGEND = True
LEGEND_ON = None             # None = under every figure
LEGEND_ROWS = [['bins', 'tree'], ['pacmann', 'tiptoe', 'coeus']]   # two balanced rows that fit inside the figure width
LEGEND_MARKER_SIZE = g.MARKER_SIZE
LEGEND_STYLE = dict(fontsize=g.LEGEND_SIZE, columnspacing=0.8)   # on top of g.LEGEND_STYLE and g.METHOD_LEGEND_STYLE

FIG_NAME = 'pareto_sweep_{score}'   # {score} = mrr / recall

PRINT_TABLE = True
WRITE_FILES = g.WRITE_TEXT_FILES
LOG_POINTS = False

# ======================================================================
# Derived from SCORE (set by use_score; don't edit)
# ======================================================================

SCORE_LABEL = {'mrr': 'MRR@10', 'recall': 'Recall@10'}
REF_KEY = {'mrr': ('MRR@10', 'MRR'), 'recall': ('Recall@10', 'Recall')}
BASELINES_JSON = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baselines.json'),
                  os.path.join(g.DATASETS_ROOT, 'baselines.json')]


def use_score(score):
    global SCORE, NEED, X_LABEL, X_TABLE, TABLE_TITLE, SUPTITLE
    assert score in SCORE_LABEL, f"SCORE must be 'mrr' or 'recall', not {score!r}"
    SCORE, lab = score, SCORE_LABEL[score]
    NEED = ['mrr', score]
    X_LABEL = lab
    SUPTITLE = SUPTITLE_TEMPLATE.replace('{score}', lab) if SUPTITLE_TEMPLATE else None
    X_TABLE = lab + ' {t:.2f}'
    TABLE_TITLE = lambda: (f'lowest WAN of the configs with {lab} >= T' if CANDIDATES == 'at_least' else
                           f'{AGG} WAN of the configs within {lab} T {_window_text(WINDOW_BELOW, WINDOW_ABOVE)}'
                           + ''.join(f'; {d} {_window_text(*_window(d))}' for d in WINDOW_BY_DATASET)
                           + (', Pareto configs only' if CANDIDATES == 'pareto' else ''))


use_score(SCORE)


def _methods():
    off = {m for m, on in (('tiptoe', SHOW_TIPTOE), ('coeus', SHOW_COEUS)) if not on}
    return [m for m in METHODS if m not in off]


# ======================================================================
# REFERENCE (exact dense)
# ======================================================================

_BASELINES = {}


def reference(dataset):
    """UP_TO's score on dataset from baselines.json, or None"""
    if not _BASELINES:
        for p in BASELINES_JSON:
            if os.path.exists(p):
                _BASELINES.update(json.load(open(p)))
                break
        else:
            pu.warn_once('plot_pareto_sweep: no baselines.json in %s', BASELINES_JSON)
            _BASELINES['_none'] = True
    v = _BASELINES.get(dataset, {}).get(UP_TO) if UP_TO else None
    if not isinstance(v, dict):
        return None
    for key in REF_KEY[SCORE]:
        if pu.is_number(v.get(key)):
            return v[key]
    return None


# ======================================================================
# MATCHING AND AVERAGING (called by fixed_sweep)
# ======================================================================

def _window(dataset):
    """(below, above) on dataset"""
    w = WINDOW_BY_DATASET.get(dataset, (WINDOW_BELOW, WINDOW_ABOVE))
    return (w, w) if isinstance(w, (int, float)) else tuple(w)


def _window_text(below, above):
    return f'± {below:.3f}' if math.isclose(below, above) else f'-{below:.3f} / +{above:.3f}'


def _pareto(runs):
    """the runs no other run beats on both PARETO_COST (lower) and SCORE (higher)"""
    out, best = [], -math.inf
    for r in sorted(runs, key=lambda r: (r[PARETO_COST], -r[SCORE])):
        if r[SCORE] > best:
            out.append(r)
            best = r[SCORE]
    return out


_PARETO_CACHE = {}


def candidates(runs, t, dataset=None):
    if CANDIDATES == 'pareto':
        key = id(runs)
        if key not in _PARETO_CACHE:
            _PARETO_CACHE[key] = (runs, _pareto([r for r in runs if pu.is_number(r.get(PARETO_COST))]))
        runs = _PARETO_CACHE[key][1]
    if CANDIDATES == 'at_least':
        cands = [r for r in runs if r[SCORE] >= t - 1e-9]
    else:
        below, above = _window(dataset)
        cands = [r for r in runs if t - below - 1e-9 <= r[SCORE] <= t + above + 1e-9]
    return cands if len(cands) >= MIN_COUNT else []


def _agg(vals):
    vals = sorted(vals)
    if AGG == 'mean':
        return sum(vals) / len(vals)
    if AGG == 'median':
        n = len(vals)
        return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
    if AGG == 'gmean':
        return math.exp(sum(math.log(v) for v in vals) / len(vals)) if all(v > 0 for v in vals) else math.nan
    raise ValueError(f'AGG = {AGG!r}')


def pick(cands, y_key=None):
    """AGG = 'min': the fastest config. Else a synthetic run: every numeric key aggregated over the window's configs."""
    if AGG == 'min' or CANDIDATES == 'at_least':
        return min(cands, key=lambda r: (r['wan_time'], -r[SCORE]))
    keys = set.intersection(*(set(k for k, v in r.items() if pu.is_number(v) and not isinstance(v, bool))
                              for r in cands))
    out = {k: _agg([r[k] for r in cands]) for k in keys}
    lo, hi = min(r[SCORE] for r in cands), max(r[SCORE] for r in cands)
    out['config'] = f'{AGG} of {len(cands)} configs, {SCORE_LABEL[SCORE]} {lo:.3f}-{hi:.3f} ({AGG} {out[SCORE]:.3f})'
    out['folder'] = 'fastest: ' + min(cands, key=lambda r: r['wan_time']).get('folder', '?')
    return out


def run_x(r):
    return r[SCORE]


def filter_picks(rows, dataset, method):
    """fixed_sweep hook: for SINGLE_POINT methods, hide every pick but the best-scoring one (kept in the table)"""
    if method not in SINGLE_POINT:
        return rows
    picked = [p for _, _, p in rows if p is not None]
    if not picked:
        return rows
    best = max(picked, key=lambda p: (p[SCORE], -p['wan_time']))
    keep = next(i for i, (_, _, p) in enumerate(rows) if p is best)   # once: with AGG 'min' the same run can be
    return [(t, c, p if p is None or i == keep else dict(p, _hidden=True))   # the pick at several targets (copies,
            for i, (t, c, p) in enumerate(rows)]                            # so the shared run isn't marked)


def point_x(t, pick):
    """x of a pick for fixed_sweep: None = on its target t"""
    return pick[SCORE] if X_AT == 'actual' else None


def auto_targets(per_method, dataset=None):
    step = STEP_BY_DATASET.get(dataset, STEP)
    ref = reference(dataset) if dataset else None
    if ref is None:
        if UP_TO and dataset:
            pu.warn_once('plot_pareto_sweep: no %s %s for %s, targets go up to the best config', UP_TO, SCORE, dataset)
        ref = max(r[SCORE] for runs in per_method.values() for r in runs)
    if not (isinstance(step, (int, float)) and step > 0):   # a step of 0 would never reach the top: endless loop
        raise ValueError(f'plot_pareto_sweep: the target step for {dataset} is {step!r} (STEP / STEP_BY_DATASET); '
                         f'it must be > 0, e.g. 0.05')
    top = ref + UP_TO_SLACK + 1e-9
    first = START if START is not None else step
    n = int(math.floor((top - first) / step)) + 1 if top >= first else 0
    if n > MAX_TARGETS:
        raise ValueError(f'plot_pareto_sweep: {n} targets on {dataset} (step {step} from {first} to {top:.3f}); more '
                         f'than MAX_TARGETS = {MAX_TARGETS}, so the step is probably a typo')
    out = [round(first + i * step, 4) for i in range(n)]
    if REQUIRE_ALL:
        out = [t for t in out if all(candidates(runs, t, dataset) for runs in per_method.values())]
    return out


class _Targets(dict):
    """TARGETS lookup for fixed_sweep: the hand-written list if any, else the generated one for that dataset"""

    def __init__(self, user, per_method):
        super().__init__(user)
        self.per_method = per_method

    def get(self, d, default=None):
        if d in self.keys():
            return self[d]
        return auto_targets(self.per_method.get(d, {}), d) or default


def round_y_tick(v, how):
    """fixed_sweep hook: v moved onto a value TIME_FMT shows exactly (Y_TICK_DP decimals from 0.1 s up, whole ms
    below); how = 'floor', 'ceil' or 'nearest'"""
    unit = 10 ** -Y_TICK_DP if v >= 0.1 else 0.001
    f = {'floor': math.floor, 'ceil': math.ceil, 'nearest': round}[how]
    out = round(f(v / unit - (1e-9 if how == 'ceil' else -1e-9 if how == 'floor' else 0)) * unit, 6)
    return max(out, unit)   # never 0 on the log axis


def x_tick(v):
    s = X_TICK_FMT.format(v)
    if X_TICK_TRIM and '.' in s:
        s = s.rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s


# ======================================================================
# EXTRAS (called by fixed_sweep after each panel's limits are set)
# ======================================================================

def decorate_panel(ax, dataset, y_key):
    ticks = X_TICKS_BY_SCORE.get(SCORE, {}).get(dataset)
    labels = [t.get_text() for t in ax.get_xticklabels()]
    if ticks:
        ax.set_xticks(ticks, [x_tick(t) for t in ticks])
    elif X_LABEL_EVERY and X_LABEL_EVERY > 1 and labels:
        n = len(labels)   # keep the last label (closest to dense), then every n-th going left
        ax.set_xticks(ax.get_xticks(), [lab if (n - 1 - i) % X_LABEL_EVERY == 0 else '' for i, lab in enumerate(labels)])
    if X_AT == 'actual':   # points can sit up to the window off their targets: widen the axis to keep them in view
        xs = [x for ln in ax.get_lines() for x in ln.get_xdata() if x == x]
        lo, hi = ax.get_xlim()
        pad = 0.2 * STEP_BY_DATASET.get(dataset, STEP)
        if xs:
            ax.set_xlim(min(lo, min(xs) - pad), max(hi, max(xs) + pad))
    ref = reference(dataset)
    if DENSE_LINE and ref is not None and not X_CATEGORICAL:
        lo, hi = ax.get_xlim()
        step = STEP_BY_DATASET.get(dataset, STEP)
        if ref > hi - 0.1 * step:
            ax.set_xlim(lo, ref + X_PAD * step)
        ax.axvline(ref, **DENSE_LINE_STYLE)
        if DENSE_LABEL:
            ax.text(ref, 0.97, f' {DENSE_LABEL}', transform=ax.get_xaxis_transform(), ha='right', va='top',
                    rotation=90, fontsize=DENSE_LABEL_SIZE, color=DENSE_LINE_STYLE.get('color', 'k'))
    if ticks:   # exactly first tick to last tick (unless a point sits outside them)
        step = STEP_BY_DATASET.get(dataset, STEP)
        xs = [x for ln in ax.get_lines() for x in ln.get_xdata() if x == x]
        left, right = ticks[0] - X_TICKS_PAD * step, ticks[-1] + X_TICKS_PAD_RIGHT * step
        if xs and (min(xs) < left or max(xs) > right):
            pu.warn_once('plot_pareto_sweep: %s has points at %.3f-%.3f, outside X_TICKS %s; axis widened',
                         dataset, min(xs), max(xs), ticks)
            left, right = min(left, min(xs) - 0.2 * step), max(right, max(xs) + 0.2 * step)
        ax.set_xlim(left, right)


# ======================================================================
# MAIN
# ======================================================================

def make_plots(nested_data, score=None, datasets=None, rows=None, name=None):
    global METHODS, TARGETS
    use_score(score or SCORE)
    me = sys.modules[__name__]
    rows = list(rows or ROWS)
    saved = METHODS
    METHODS = _methods()
    try:
        # fixed_sweep looks up cfg.TARGETS.get(d) before auto_targets(per_method); hand it a dict that generates the
        # list per dataset (the dense reference is per dataset, which auto_targets(per_method) alone can't know)
        groups = [d for gr in (FIGURE_GROUPS or [DATASETS]) for d in gr]
        per_method = {d: fixed_sweep.usable_runs(nested_data, me, d, rows) for d in set(datasets or groups)}
        orig = TARGETS
        TARGETS = _Targets(orig, per_method)
        _PARETO_CACHE.clear()
        try:
            return fixed_sweep.make_figures(nested_data, me, datasets, rows,
                                            (name or FIG_NAME).replace('{score}', SCORE))
        finally:
            TARGETS = orig
    finally:
        METHODS = saved


if __name__ == '__main__':
    g.setup_logging()
    g.setup_style()
    make_plots(load_results.load_results(g.RESULTS_DIR))
