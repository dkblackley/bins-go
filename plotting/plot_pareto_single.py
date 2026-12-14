"""
One panel of plot_pareto_vs_latency.py as a figure of its own, with its own
title, axis labels and legend, for use by itself:

    figures/pareto_<dataset>_<y>_vs_<x>.pdf   (FIG_NAME)

The data and the axes come from plot_pareto_vs_latency.py (imported as pv), so
this figure always matches the same panel of the comparison figure: the same
picks (pv.BEST_N, ranked by pv.SELECT_COST, pv.METHOD_FILTERS), the same methods (pv.SHOW_TIPTOE /
pv.SHOW_COEUS), the same log WAN-latency axis (pv.X_LOG_AXES / pv.X_AXES /
pv.LOG_X) and its label (pv.SUP_X_LABELS + pv.X_LOG_SUFFIX), and the same y
ranges and tick steps (pv.Y_LIMS / pv.Y_TICK_STEPS / pv.Y_GROW, through
pv.y_range). Change those there. What is set here is the look of a figure
this size: markers, error bars, fonts, the legend layout.

Each method brings its BEST_N configs and every one of them gets a marker in
its method's colour (g.METHOD_COLORS). A point is on a frontier when nothing
else in the same pool is at least as good on BOTH axes and strictly better on
one, 'better' following g.METRICS (highest MRR, lowest latency, ...). The only
line drawn by default is the GLOBAL_FRONTIER over all methods pooled. Turn
METHOD_LINES on to also join each method's own frontier, or set POINTS to
'frontier' to drop the configs that frontier rejects. Every point drawn is
logged with its folder, so

    python load_results.py <folder>

shows the full run behind it.
"""

import math
import re

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

import confidence as ci
import globals as g
import load_results
import plot_pareto_vs_latency as pv   # the comparison figure: runs, picks, axes (see the docstring)
import plot_utils as pu


# ==========================================
# WHAT IS PLOTTED
# ==========================================

DATASETS = pv.DATASETS or g.DATASETS   # one figure per dataset per entry of PAIRS, as the comparison
DATASET = DATASETS[0] if DATASETS else 'msmarco'
PAIRS = [               # (x key, y key): one figure each, run keys from load_results.py
    ('wan_time', 'answer_relevancy'),   # the paper figure (only runs with RAGAS scores have it)
    ('wan_time', 'faithfulness'),
    ('wan_time', 'mrr'),
    ('wan_time', 'recall'),
    # ('client_storage_mb', 'mrr'),
    # ('comm_kb', 'mrr'),
]
X_KEY, Y_KEY = PAIRS[0]  # the pair used when one isn't passed
K = pv.K
SERVER_TIME_IN_WAN = True
    #pv.SERVER_TIME_IN_WAN)   # True: WAN latency = network + the real server computation
                        # (load_results.with_server_time, on a copy, so other plots stay network-only), as the
                        # comparison figure draws it; runs with no real server time are dropped. False:
                        # network only. Applied in make_plots, so it holds from main.py too
# Which runs: pv.BEST_N, pv.SELECT_COST, pv.METHOD_FILTERS, pv.SHOW_TIPTOE, pv.SHOW_COEUS

FIG_NAME = 'pareto_{dataset}_{y}_vs_{x}'   # figures/<this>.pdf, so one dataset or one pair of
                                           # metrics at a time doesn't overwrite the last figure

# ==========================================
# PER-KEY / PER-DATASET AXES
# ==========================================
# AXES[key] sets up a run key wherever it is plotted (x or y), AXES[(dataset, key)] for one dataset only,
# winning over the plain key. Options: lim, step, ticks, fmt, log, units, base, label (as the X_* / Y_*
# globals below, which are the fallbacks; ticks is an exact list of tick positions). The x axes are taken
# from plot_pareto_vs_latency.py (X_LOG_AXES, X_AXES, LOG_X), so change them there. A score on the y axis
# with no lim from here or Y_LIM gets pv.y_range's (Y_LIMS / Y_TICK_STEPS, or round ticks around the data).
AXES = {
    'client_storage_mb': dict(log=True, units='bytes', base='MB', label='Client Storage'),
    'comm_kb':           dict(log=True, units='bytes', base='KB', label='Data Sent'),
    'db_size_mb':        dict(log=True, units='bytes', base='MB'),
    'lan_time':          dict(log=True, units='seconds', base='s'),
    pv.X_KEY:            dict(log=pv.LOG_X),   # datasets in neither table below, as the comparison draws them
    **{(d, x): dict(lim=(lo, hi), step=step, fmt='%.1f', log=False)
       for (d, x), (lo, hi, step) in pv.X_AXES.items()},
    **{(d, x): dict(lim=(lo, hi), ticks=tuple(ticks), log=True)
       for (d, x), (lo, hi, ticks) in pv.X_LOG_AXES.items()},
}

# ==========================================
# THE AXES (two globals per axis, x then y)
# ==========================================

AUTO = 'auto'           # a format left at AUTO is trim_tick on a plain axis and
                        # matplotlib's own on a log or rescaled-unit axis

X_LIM = None            # (lo, hi) in the units shown on the axis, or None to fit the data. Both ends
Y_LIM = None            # are whole multiples of the step below, so each one lands on a labelled tick
                        # rather than sitting between two of them. Per dataset: AXES above

X_STEP = None           # gap between ticks, or None for about N_TICKS auto-placed ticks
Y_STEP = None

X_FMT = AUTO            # tick label format: AUTO, a format string ('%.1f'), a function
Y_FMT = AUTO            # (value, pos) -> str, or None for matplotlib's default

X_LOG = False           # True for a log axis (values spanning several orders of magnitude)
Y_LOG = False

X_UNITS = None          # 'bytes' or 'seconds': rescale to the most readable unit in UNITS
Y_UNITS = None          # (e.g. KB -> MB -> GB) and put it in the axis label
X_BASE = None           # the unit the run key is stored in, e.g. 'KB' for comm_kb, 's' for wan_time
Y_BASE = None

X_LABEL = None          # axis label instead of pv's (SUP_X_LABELS, 'WAN Latency (s)', + ' (log)')
Y_LABEL = None          # axis label instead of g.label(key)

# ready-made pairs, swap any of the above for these:
#   X_KEY='wan_time',  X_UNITS='seconds', X_BASE='s', X_LOG=True,  Y_KEY='mrr'
#   X_KEY='comm_kb',   X_UNITS='bytes',   X_BASE='KB', X_LOG=True, Y_KEY='mrr'
#   X_KEY='wan_time',  X_UNITS='seconds', X_BASE='s', Y_KEY='pir_rounds', Y_STEP=2, Y_FMT='%.0f'

# ==========================================
# THE POINTS AND THE LINES
# ==========================================

POINTS = 'fade'          # which of a method's runs get a marker:
                        #   'all'       every run in the pool, i.e. all BEST_N picks
                        #   'frontier'  only the runs on the frontier (POINTS_AGAINST)
                        #   'fade'      the frontier solid, the rest faint
POINTS_AGAINST = 'global'   # which frontier 'frontier'/'fade' judge a run against:
                        #   'global'  the pooled frontier, i.e. the black line that is actually
                        #             drawn, so a run is solid exactly when it sits on that line
                        #   'method'  that method's own frontier, which also keeps runs the line
                        #             skips because another method dominates them
DOMINATED_ALPHA = pv.DOMINATED_ALPHA  # 'fade' only
DOMINATED_SIZE = pv.DOMINATED_SIZE    # 'fade' only: marker size of those points, as a fraction of MARKER_SIZE
DOMINATED_OPAQUE = True # 'fade' only: True paints the faded points and their bars in the method's
                        # colour already mixed with white at DOMINATED_ALPHA, drawn opaque, so a bar is
                        # exactly the colour of its marker (with real alpha the bar shows through the
                        # marker as a darker line). The catch: they then hide what is behind them
                        # (gridlines, the frontier line) instead of letting it show through
DOMINATED_BELOW = True  # 'fade' only: the faded points and their bars go under the frontier line
                        # (zorder DOMINATED_Z, the line is at 1, the gridlines at 0.5), so the line
                        # is never hidden by a point that isn't on it
DOMINATED_Z = 0.6       # bars at this zorder, faded markers just above (nudged by Y_ON_TOP, kept under 1)

GLOBAL_FRONTIER = True  # the frontier over ALL methods pooled together, i.e. the best anyone
                        # achieves at each trade-off. Every point on it is already drawn in its
                        # own method's colour, so the line only says which of them survive the
                        # comparison across methods
GLOBAL_COLOR = '#000000'
GLOBAL_LINESTYLE = '-'
GLOBAL_WIDTH = g.LINE_WIDTH+1
GLOBAL_LABEL = 'Pareto Frontier'

METHOD_LINES = False    # also join each method's own frontier, one line per method. False leaves
                        # the global line as the only line, with every config a scatter point
STEP = False            # True draws a line as a staircase (what is actually attainable between
                        # two configs) instead of joining the points straight
LINE_WIDTH = g.LINE_WIDTH+2

MARKER = 'o'            # every point's shape: the panel is one dataset and one metric pair, so
                        # colour alone carries the method. Set it per method with g.METHOD_MARKERS
                        # if you would rather the shapes told them apart too (see marker_for)
PER_METHOD_MARKERS = False   # True takes each method's shape from g.METHOD_MARKERS instead
MARKER_SIZE = g.MARKER_SIZE+1         # in points: big enough to read the shape, not just the colour
MARKER_EDGE = 0         # white ring around a marker, in points (0 = none), so two methods
                        # landing on the same spot stay apart
FRONTIER_EDGE = pv.FRONTIER_EDGE   # black outline around the points on the global frontier, in points
                        # (0 = none), as in plot_pareto_vs_latency.py. Their error bars get the same
                        # outline, joined to the marker's into one shape (see draw_outlined)
FRONTIER_EDGE_COLOR = '#000000'
CI = True               # error bars: the confidence interval of each point's mean over the queries
                        # (confidence.py; level / method are g.CI_LEVEL / g.CI_METHOD, 95% bootstrap).
                        # Needs the per-query files in the run's folder: results*.json for MRR / Recall,
                        # rag_ragas_*.csv for RAGAS. A point without them is drawn without a bar
CI_METRICS = pv.CI_METRICS   # the keys that get a bar, on whichever axis they are plotted (the cost
                        # axes are measured, not sampled). Add 'mrr' / 'recall' for bars on those too
CI_POINTS = 'all'       # which markers get a bar: 'solid' (the frontier ones when POINTS is 'fade'),
                        # or 'all' (the faded ones too, in their marker's faded colour, no outline)
DOMINATED_CI_SCALE = 1.0   # bar width and cap size of the faded points' bars, as a fraction of
                        # CI_WIDTH / CI_CAPSIZE (raise it for wider bars)
CI_WIDTH = pv.CI_WIDTH  # bar line width, in points
CI_CAPSIZE = pv.CI_CAPSIZE   # cap width, in points (0 = no caps)
CI_ALPHA = pv.CI_ALPHA  # bars of points off the global frontier; the outlined ones are opaque,
                        # since the outline underneath would show through and darken them
CI_OUTLINE = FRONTIER_EDGE   # black edge either side of the bars of points OFF the global frontier
CI_OUTLINE_COLOR = FRONTIER_EDGE_COLOR   # (0 = none); on-frontier bars always take FRONTIER_EDGE

Y_ON_TOP = True         # where markers overlap, the one higher up the y axis is drawn on top: each
                        # marker's zorder gets a nudge (under Y_ON_TOP_NUDGE) from its y within the panel
Y_ON_TOP_NUDGE = 0.4    # kept under 0.5, so markers stay between the CI bars (1.5) and anything at 2.5+

SAME_POINT_TOL = 1e-6   # two frontier points closer than this (relative to the spread of the
                        # data) are the same point: one marker, and no line drawn between them

# ==========================================
# THE FIGURE
# ==========================================

FIG_SIZE = [g.FIG_SIZE[0]*1.5, g.FIG_SIZE[1]]   # (width, height) in inches of the PLOT itself, the box inside the axes
                        # lines, the same as one panel of the comparison. The title, axis labels, tick
                        # labels and legend go around it, and the saved PDF (savefig.bbox 'tight') grows
                        # to hold them, so the plot keeps this size whatever the labels are

TITLE = '{dataset} Pareto Frontier'   # '{dataset}' becomes g.DATASET_LABELS[DATASET]. None for no title, e.g.
                        # when the LaTeX caption already says which dataset it is
TITLE_SIZE = g.SUP_TITLE_SIZE
TITLE_PAD = None        # gap between the title and the top of the plot, in points; None takes
                        # g.setup_style's axes.titlepad

X_LABEL_SIZE = g.FONT_SIZE + 4       # metric name under the panel
Y_LABEL_SIZE = g.FONT_SIZE + 4       # metric name to the left of it
LABEL_PAD = None        # gap between an axis name and its tick labels, in points; None takes
                        # g.setup_style's axes.labelpad
TICK_SIZE = g.TICK_SIZE          # tick labels (the numbers)
Y_LABEL_Y = 0.34        # height of the y axis name up the plot (0 = bottom, 1 = top), under the middle
                        # so the arrow above it stays inside the plot

SHOW_ARROWS = True      # add the better-direction arrow to each axis label, as in the grids

LEGEND = True
LEGEND_ROWS = [['bins', 'tree'], ['pacmann', 'coeus', 'tiptoe', 'global']]
# one centred legend line per row, under the figure, in place of pu.method_legend's
# g.METHOD_LEGEND_ROWS. An entry is a method (labelled from g.METHOD_LEGEND_LABELS) or
# 'global' (the GLOBAL_FRONTIER line). An entry nothing was drawn for is skipped and an
# empty line disappears, so 'global' costs nothing when GLOBAL_FRONTIER is off
LEGEND_MARKER_SIZE = pv.LEGEND_MARKER_SIZE   # markers in the legend
LEGEND_STYLE = pv.LEGEND_STYLE   # on top of g.LEGEND_STYLE / g.METHOD_LEGEND_STYLE, as the comparison
                                 # (its fontsize, g.LEGEND_SIZE, replaces METHOD_LEGEND_STYLE's 15)
TICK_DP = pv.Y_TICK_DP   # decimal places on an axis left at AUTO, as the comparison
N_TICKS = 6             # roughly how many ticks an auto-placed (step None) axis gets
LOG_TICK_SUBS = (1.0, 2.0, 5.0)   # label these points in each decade: ..., 2, 5, 10, 20, ...
PAD = 0.05              # margin around an auto-fitted axis, as a fraction of its range
                        # (of the log range on a log axis)

UNITS = {               # smallest to largest, each as a multiple of the first
    'bytes':   {'B': 1, 'KB': 1024, 'MB': 1024 ** 2, 'GB': 1024 ** 3, 'TB': 1024 ** 4},
    'seconds': {'µs': 1e-6, 'ms': 1e-3, 's': 1, 'min': 60},
}


# ==========================================
# THE FRONTIER
# ==========================================

def better_sign(key):
    """+1 when higher is better for this metric, -1 when lower is."""
    return -1 if g.METRICS.get(key, {}).get('better') == 'lower' else 1


def dominance(x_key, y_key):
    """The 'a is better than b' test for one pair of axes, each in its own better direction."""
    sx, sy = better_sign(x_key), better_sign(y_key)

    def dominates(a, b):
        return (sx * a[x_key] >= sx * b[x_key] and sy * a[y_key] >= sy * b[y_key]
                and (sx * a[x_key] > sx * b[x_key] or sy * a[y_key] > sy * b[y_key]))

    return dominates


def on_frontier(runs, pool, x_key, y_key):
    """
    The ids of the runs nothing in `pool` beats, i.e. the ones sitting on `pool`'s
    frontier. `pool` is what the run is judged against (its own method's runs, or
    every method pooled), which is the part frontier() can't answer: that returns
    one method's line, while a point is only on the drawn envelope if no other
    method dominates it. Runs landing on the same point are all kept here, unlike
    in frontier(), where the duplicate would only redraw a marker already there.
    """
    dominates = dominance(x_key, y_key)
    return {id(r) for r in runs if not any(dominates(o, r) for o in pool if o is not r)}


def frontier(runs, x_key=None, y_key=None, name=''):
    """
    The non-dominated runs, sorted by x. A run is dominated when another is at
    least as good on both axes (each in its own better direction) and strictly
    better on one. Runs landing on the same point (within SAME_POINT_TOL of the
    spread of the data) are kept once, so they draw one marker and no line is
    drawn from a point to itself.
    """
    x_key, y_key = x_key or X_KEY, y_key or Y_KEY
    good = [r for r in runs if pu.is_number(r.get(x_key)) and pu.is_number(r.get(y_key))]
    if runs and len(good) < len(runs):
        pu.warn_once("%s: %d of %d runs are missing %s or %s (NaN), dropped",
                     name, len(runs) - len(good), len(runs), x_key, y_key)
    dominates = dominance(x_key, y_key)

    front = [r for r in good if not any(dominates(o, r) for o in good if o is not r)]
    front.sort(key=lambda r: r[x_key])

    def spread(key):
        values = [r[key] for r in good]
        return (max(values) - min(values)) or abs(max(values)) or 1.0

    tol_x, tol_y = spread(x_key) * SAME_POINT_TOL, spread(y_key) * SAME_POINT_TOL
    kept = []   # the frontier is sorted, so a repeat of a point sits next to it
    for run in front:
        if kept and (abs(run[x_key] - kept[-1][x_key]) <= tol_x
                     and abs(run[y_key] - kept[-1][y_key]) <= tol_y):
            pu.log.debug("%s: %s is the same point as %s, drawn once",
                         name, run['folder'], kept[-1]['folder'])
            continue
        kept.append(run)
    pu.log.debug("%s: %d of %d runs on the %s/%s frontier", name, len(kept), len(good), x_key, y_key)
    return kept


def step_style(x_key):
    """
    Which staircase joins two frontier points. When lower x is better a point
    covers everything to its right ('steps-post'), when higher x is better it
    covers everything to its left ('steps-pre').
    """
    return 'steps-post' if better_sign(x_key) < 0 else 'steps-pre'


# ==========================================
# AXES
# ==========================================

def trim_tick(value, _pos=None):
    """Tick label rounded to TICK_DP decimals with trailing zeros dropped, so a
    0.05 step prints 0.6, 0.65, 0.7 rather than 0.60, 0.65, 0.70 (or 0.6, 0.7, 0.7)."""
    text = f'{value:.{TICK_DP}f}'
    if '.' in text:
        text = text.rstrip('0').rstrip('.')
    return '0' if text in ('', '-', '-0') else text


def axis_spec(key, lim, step, fmt, log, units, base, label, ticks=None):
    """
    One axis' globals as the dict the drawing code reads, with an AUTO format
    resolved: trimmed decimals on a plain axis (right for MRR / Recall / RAGAS
    scores), matplotlib's own on a log or rescaled-unit axis, where there is no
    natural number of decimals.
    """
    if fmt == AUTO:
        fmt = None if (log or units) else trim_tick
    return dict(key=key, lim=lim, step=step, fmt=fmt, log=log,
                units=units, base=base, label=label, ticks=ticks)


def _spec(key, dataset, fallback):
    """One axis: the X_* / Y_* fallbacks, then AXES[key], then AXES[(dataset, key)]."""
    opts = dict(zip(('lim', 'step', 'fmt', 'log', 'units', 'base', 'label'), fallback), ticks=None)
    opts.update(AXES.get(key, {}))
    opts.update(AXES.get((dataset, key), {}))
    return axis_spec(key, opts['lim'], opts['step'], opts['fmt'], opts['log'],
                     opts['units'], opts['base'], opts['label'], opts['ticks'])


def x_spec(key=None, dataset=DATASET):
    """The x axis; its label defaults to the comparison's latency label ('WAN Latency (s)')."""
    key = key or X_KEY
    spec = _spec(key, dataset, (X_LIM, X_STEP, X_FMT, X_LOG, X_UNITS, X_BASE, X_LABEL))
    if not spec['label']:
        spec['label'] = pv.SUP_X_LABELS.get(key, pv.x_label(key))
    return spec


def y_spec(key=None, dataset=DATASET):
    return _spec(key or Y_KEY, dataset, (Y_LIM, Y_STEP, Y_FMT, Y_LOG, Y_UNITS, Y_BASE, Y_LABEL))


def pick_unit(values, units, base):
    """
    (unit name, multiplier) that shows `values` (stored in `base`) most readably:
    the largest unit the biggest value still reaches at least 1 of, so
    2,500,000 KB comes out as 2.4 GB rather than 2441 MB.
    """
    table = UNITS[units]
    top = max((abs(v) * table[base] for v in values if pu.is_number(v)), default=0)
    name = next(iter(table))
    for candidate, size in table.items():
        if top >= size:
            name = candidate
    return name, table[base] / table[name]


def scale_for(spec, values):
    """(multiplier, axis label) for one axis, rescaling to a readable unit when asked."""
    label = spec['label'] or g.label(spec['key'], K)
    if not spec['units']:
        return 1.0, label
    unit, scale = pick_unit(values, spec['units'], spec['base'])
    label = re.sub(r'\s*\([^)]*\)$', '', label)   # drop the stored unit, '(s)'
    return scale, f'{label} ({unit})'


def decimal_tick(value, _pos=None):
    """Tick label as a plain decimal ('0.02'), not scientific notation ('2 x 10^-2')."""
    return f'{value:g}'


def setup_axis(ax, which, spec, values):
    """Scale, limits, ticks and tick labels for one axis; `values` is everything drawn on it."""
    axis = ax.xaxis if which == 'x' else ax.yaxis
    set_scale = ax.set_xscale if which == 'x' else ax.set_yscale
    set_lim = ax.set_xlim if which == 'x' else ax.set_ylim

    if spec['log']:
        set_scale('log')
        axis.set_minor_locator(ticker.NullLocator())   # set_scale brings the minor ticks back

    if spec['lim']:
        set_lim(*spec['lim'])
    elif values:
        lo, hi = min(values), max(values)
        if spec['log']:
            if lo > 0:   # a zero or negative value has no place on a log axis; leaving
                         # the limits alone lets matplotlib drop it and autoscale
                pad = (hi / lo) ** PAD if hi > lo else 1.5
                set_lim(lo / pad, hi * pad)
        else:
            pad = (hi - lo) * PAD or (abs(hi) or 1) * PAD
            set_lim(lo - pad, hi + pad)

    if spec['ticks']:
        axis.set_major_locator(ticker.FixedLocator(spec['ticks']))
    elif spec['step'] and spec['lim'] and not spec['log']:
        # ticks counted from the bottom of the range (lo, lo + step, ...), not from 0 as MultipleLocator
        # would, as plot_pareto_vs_latency.py does; rounded so float noise neither drops the top tick
        # nor shows in the label
        lo, hi = spec['lim']
        n = math.floor((hi - lo) / spec['step'] + 1e-6)
        axis.set_major_locator(ticker.FixedLocator([round(lo + i * spec['step'], 10) for i in range(n + 1)]))
    elif spec['step']:
        axis.set_major_locator(ticker.MultipleLocator(spec['step']))
    elif spec['log']:
        axis.set_major_locator(ticker.LogLocator(base=10, subs=LOG_TICK_SUBS))
    else:
        axis.set_major_locator(ticker.MaxNLocator(nbins=N_TICKS))

    if callable(spec['fmt']):
        axis.set_major_formatter(ticker.FuncFormatter(spec['fmt']))
    elif spec['fmt']:
        axis.set_major_formatter(ticker.FormatStrFormatter(spec['fmt']))
    elif spec['log']:
        axis.set_major_formatter(ticker.FuncFormatter(decimal_tick))


# ==========================================
# DRAWING
# ==========================================

def marker_for(method):
    """The shape of one method's points: MARKER for everyone, unless PER_METHOD_MARKERS."""
    return g.METHOD_MARKERS[method] if PER_METHOD_MARKERS else MARKER


def faded_color(method):
    """The method's colour as a faded point shows it: mixed with white at DOMINATED_ALPHA."""
    return tuple(DOMINATED_ALPHA * c + (1 - DOMINATED_ALPHA) for c in to_rgb(g.METHOD_COLORS[method]))


def marker_style(method, size=MARKER_SIZE, color=None):
    """Marker keywords for a point in one method's colour (or `color`), with a white ring."""
    color = color or g.METHOD_COLORS[method]
    return dict(marker=marker_for(method), markersize=size, markerfacecolor=color,
                markeredgecolor='white' if MARKER_EDGE else color,
                markeredgewidth=MARKER_EDGE, zorder=2)


def draw_panel(ax, per_method, dataset=DATASET, x_key=None, y_key=None):
    """
    The one panel: a marker per config in its method's colour (POINTS), the
    frontier over all methods pooled as one black line (GLOBAL_FRONTIER) and,
    if METHOD_LINES is on, each method's own frontier as a line of its own. The
    legend is set by the caller.
    """
    xspec, yspec = x_spec(x_key, dataset), y_spec(y_key, dataset)
    x_key, y_key = xspec['key'], yspec['key']

    def usable(runs):
        return [r for r in runs if pu.is_number(r.get(x_key)) and pu.is_number(r.get(y_key))]

    pooled = [r for runs in per_method.values() for r in usable(runs)]

    ci_keys = [key for key in (x_key, y_key) if CI and key in CI_METRICS]
    if ci_keys:
        ci.add_ci(pooled, ci_keys)
        ci.report_missing()

    shown, faded, fronts = {}, {}, {}
    for method in g.METHOD_ORDER:
        name = f'{method}/{dataset}'
        runs = usable(per_method.get(method, []))
        if not runs:
            pu.warn_once("pareto_single: %s has no run with both %s and %s", name, x_key, y_key)
            continue
        fronts[method] = frontier(runs, x_key, y_key, name=name)   # the METHOD_LINES line
        on_front = on_frontier(runs, pooled if POINTS_AGAINST == 'global' else runs, x_key, y_key)
        shown[method] = runs if POINTS == 'all' else [r for r in runs if id(r) in on_front]
        faded[method] = [r for r in runs if id(r) not in on_front] if POINTS == 'fade' else []
        for run in shown[method] + faded[method]:
            pu.log.info("%-9s %-8s %-8s %s=%-10.4g %s=%-10.4g %s%s",
                        'frontier' if id(run) in on_front else 'faded' if POINTS == 'fade' else 'point',
                        method, dataset, x_key, run[x_key], y_key, run[y_key], run['folder'], ci.ci_text(run, ci_keys))

    every = [r for runs in shown.values() for r in runs]
    every += [r for runs in faded.values() for r in runs]

    def all_runs(key):
        """Every value of `key` in the figure, so the unit is picked over the whole panel."""
        return [r[key] for runs in per_method.values() for r in runs if pu.is_number(r.get(key))]

    xscale, xlabel = scale_for(xspec, all_runs(x_key))
    yscale, ylabel = scale_for(yspec, all_runs(y_key))
    if xspec['log'] and not X_LABEL:
        xlabel += pv.X_LOG_SUFFIX   # 'WAN Latency (s) (log)', as under the comparison
    if not (yspec['lim'] or yspec['log'] or yspec['units']):
        # a score: the comparison's range and ticks for this panel (Y_LIMS / Y_TICK_STEPS / Y_GROW)
        lo, hi, step = pv.y_range(dataset, y_key, [r[y_key] for r in pooled],
                                  pv.Y_TICK_STEPS.get((dataset, y_key), pv.Y_TICK_STEP))
        yspec = {**yspec, 'lim': (lo, hi), 'step': step}

    def draw(runs, **kwargs):
        return ax.plot([r[x_key] * xscale for r in runs], [r[y_key] * yscale for r in runs],
                       **kwargs)

    def draw_ci(runs, color, alpha=CI_ALPHA, scale=1.0, outline=CI_OUTLINE, zorder=1.5):
        ci.errorbars(ax, runs, x_key, y_key, ci_keys, color, xscale, yscale,
                     width=CI_WIDTH * scale, capsize=CI_CAPSIZE * scale, alpha=alpha,
                     outline=outline, outline_color=CI_OUTLINE_COLOR, zorder=zorder)

    y_lo = min((r[y_key] for r in pooled), default=0.0)
    y_span = max((r[y_key] for r in pooled), default=0.0) - y_lo

    def nudge(run):
        """Y_ON_TOP's zorder nudge for one run: 0 at the panel's lowest y, Y_ON_TOP_NUDGE at its highest."""
        return Y_ON_TOP_NUDGE * (run[y_key] - y_lo) / y_span if Y_ON_TOP and y_span else 0.0

    def draw_markers(runs, method, size=MARKER_SIZE, color=None, base_z=None, nudge_scale=1.0, **kwargs):
        """The runs' markers: one line, or with Y_ON_TOP one marker each, nudged up in
        zorder by its y, so where two overlap the higher one is on top."""
        style = marker_style(method, size, color)
        if base_z is not None:
            style['zorder'] = base_z
        if not Y_ON_TOP:
            draw(runs, linestyle='none', **style, **kwargs)
            return
        for run in runs:
            draw([run], linestyle='none', **{**style, 'zorder': style['zorder'] + nudge_scale * nudge(run)}, **kwargs)

    def draw_outlined(run, method):
        """
        One point on the global frontier, its marker and error bars outlined as a
        single shape (as in plot_pareto_vs_latency.py): first a black silhouette
        (bars and caps FRONTIER_EDGE wider, marker FRONTIER_EDGE bigger), then the
        coloured bars and marker on top, so the outline wraps both with no black
        ring cutting across where the bar leaves the point.
        """
        color, edge, z = g.METHOD_COLORS[method], FRONTIER_EDGE, 2 + nudge(run)
        for layer, (paint, grow) in enumerate(((FRONTIER_EDGE_COLOR, edge), (color, 0.0))):
            zorder = z + layer * 1e-9   # the colour just over its own outline, under any point above
            if ci_keys:
                ci.errorbars(ax, [run], x_key, y_key, ci_keys, paint, xscale, yscale,
                             width=CI_WIDTH + 2 * grow, capsize=CI_CAPSIZE + grow if CI_CAPSIZE else 0,
                             alpha=1.0, zorder=zorder)
            draw([run], linestyle='none', marker=marker_for(method),
                 markersize=MARKER_SIZE + (edge if grow else -edge),
                 markerfacecolor=paint, markeredgewidth=0, zorder=zorder)

    global_front = on_frontier(pooled, pooled, x_key, y_key) if FRONTIER_EDGE else set()

    if GLOBAL_FRONTIER:
        front = frontier(pooled, x_key, y_key, name=f'all/{dataset}')
        for run in front:
            pu.log.info("%-12s %-8s %-8s %s=%-10.4g %s=%-10.4g %s", 'global', 'all',
                        dataset, x_key, run[x_key], y_key, run[y_key], run['folder'])
        if len(front) > 1:   # a single point is already drawn in its method's colour
            draw(front, color=GLOBAL_COLOR, linewidth=GLOBAL_WIDTH, linestyle=GLOBAL_LINESTYLE,
                 marker='', drawstyle=step_style(x_key) if STEP else 'default',
                 zorder=1)    # under the method markers, which are its own points

    for method, runs in shown.items():
        color = g.METHOD_COLORS[method]
        if faded[method]:
            if CI_POINTS == 'all':
                draw_ci(faded[method], faded_color(method) if DOMINATED_OPAQUE else color,
                        alpha=1.0 if DOMINATED_OPAQUE else DOMINATED_ALPHA,
                        scale=DOMINATED_CI_SCALE, outline=0,
                        zorder=DOMINATED_Z if DOMINATED_BELOW else 1.5)
            draw_markers(faded[method], method, MARKER_SIZE * DOMINATED_SIZE,
                         **(dict(base_z=DOMINATED_Z + 0.05,   # from just over the bars to under 0.95
                                 nudge_scale=(0.9 - DOMINATED_Z) / max(Y_ON_TOP_NUDGE, 1e-9))
                            if DOMINATED_BELOW else {}),
                         **(dict(color=faded_color(method)) if DOMINATED_OPAQUE else dict(alpha=DOMINATED_ALPHA)))
        outlined = [r for r in runs if id(r) in global_front]
        plain = [r for r in runs if id(r) not in global_front]
        draw_ci(plain, color)
        # the line and the markers are drawn separately: the line follows the
        # method's frontier, the markers cover every config POINTS asks for, and
        # a frontier down to one point would only draw a stub of a line
        if METHOD_LINES and len(fronts[method]) > 1:
            draw(fronts[method], color=color, linewidth=LINE_WIDTH, linestyle='-', marker='',
                 drawstyle=step_style(x_key) if STEP else 'default', zorder=2)
        draw_markers(plain, method)
        for run in outlined:
            draw_outlined(run, method)

    for which, spec, key, scale in (('x', xspec, x_key, xscale), ('y', yspec, y_key, yscale)):
        outside = [r[key] * scale for r in every
                   if spec['lim'] and not spec['lim'][0] <= r[key] * scale <= spec['lim'][1]]
        if outside:
            pu.warn_once("pareto_single: %s/%s has %d point(s) outside the %s axis (%g, %g), e.g. %g",
                         dataset, key, len(outside), which, *spec['lim'], outside[0])
    setup_axis(ax, 'x', xspec, [r[x_key] * xscale for r in every] + ci.extent(every, x_key, xscale))
    setup_axis(ax, 'y', yspec, [r[y_key] * yscale for r in every] + ci.extent(every, y_key, yscale))
    ax.tick_params(labelsize=TICK_SIZE)
    ax.grid(True, which='major')

    x_text = ax.set_xlabel(xlabel, fontsize=X_LABEL_SIZE, labelpad=LABEL_PAD)
    y_text = ax.set_ylabel(ylabel, fontsize=Y_LABEL_SIZE, labelpad=LABEL_PAD, y=Y_LABEL_Y)
    if SHOW_ARROWS:
        g.add_arrow(x_text, x_key, 'x')
        g.add_arrow(y_text, y_key, 'y')
    return set(shown)   # the methods with a point, for the legend


def legend_handle(entry, drawn=None):
    """
    The legend line for one LEGEND_ROWS entry, or None when that entry was not
    drawn. A method is its colour as a line when METHOD_LINES draws lines, and
    as a plain marker otherwise.
    """
    if entry in g.METHOD_ORDER and (drawn is None or entry in drawn):
        color = g.METHOD_COLORS[entry]
        shape = dict(marker='') if METHOD_LINES else dict(
            marker=marker_for(entry), markersize=LEGEND_MARKER_SIZE,
            markerfacecolor=color, markeredgecolor=color, linestyle='none')
        return Line2D([], [], color=color, linewidth=LINE_WIDTH,
                      label=g.METHOD_LEGEND_LABELS[entry], **shape)
    if entry == 'global' and GLOBAL_FRONTIER:
        return Line2D([], [], color=GLOBAL_COLOR, linewidth=GLOBAL_WIDTH,
                      linestyle=GLOBAL_LINESTYLE, marker='', label=GLOBAL_LABEL)
    pu.log.debug("pareto_single: legend entry %r was not drawn, left out", entry)
    return None


def combined_legend(fig, drawn=None):
    """
    LEGEND_ROWS centred under the figure, one line per row ('Bin  Tree', then
    'PACMANN  Pareto Frontier'). Same layout as pu.method_legend, which can't
    be used here because the frontier entry has to share a line with a method
    one: each line is its own legend, placed under the one before, since one
    legend can't centre a lone entry.
    """
    style = {**g.LEGEND_STYLE, **g.METHOD_LEGEND_STYLE, **LEGEND_STYLE}
    gap = g.METHOD_LEGEND_LINE_GAP / 72 / fig.get_figheight()   # points -> figure fraction

    fig.draw_without_rendering()   # lay out the figure so each line knows where to go
    top = fig.get_tightbbox().y0 / fig.get_figheight()   # bottom of the axes, labels, ...
    legends = []
    for row in LEGEND_ROWS:
        handles = [h for h in (legend_handle(entry, drawn) for entry in row) if h is not None]
        if not handles:
            continue
        legend = fig.legend(handles, [h.get_label() for h in handles],
                            loc='upper center', bbox_to_anchor=(0.5, top - gap),
                            ncol=len(handles), **style)
        legends.append(legend)
        fig.draw_without_rendering()
        top = legend.get_window_extent().transformed(fig.transFigure.inverted()).y0
    return legends


def plot_pareto_single(nested_data, dataset=DATASET, x_key=None, y_key=None):
    x_key, y_key = x_key or X_KEY, y_key or Y_KEY
    per_method = pv.method_runs(nested_data, dataset)   # the same BEST_N picks as the comparison figure
    if not any(pu.is_number(r.get(x_key)) and pu.is_number(r.get(y_key))
               for runs in per_method.values() for r in runs):
        pu.log.warning("pareto_single: no %s run has both %s and %s, no figure", dataset, x_key, y_key)
        return None
    # the axes fill the whole figure, so the plot box is exactly FIG_SIZE; everything around it
    # (labels, ticks, title, legend) sits outside the figure and the tight save takes it in
    fig = plt.figure(figsize=FIG_SIZE)
    ax = fig.add_axes((0, 0, 1, 1))

    drawn = draw_panel(ax, per_method, dataset, x_key, y_key)
    if TITLE:
        ax.set_title(TITLE.format(dataset=g.DATASET_LABELS.get(dataset, dataset)),
                     fontsize=TITLE_SIZE, pad=TITLE_PAD)
    if LEGEND:
        combined_legend(fig, drawn)   # the methods drawn and the global frontier (LEGEND_ROWS)

    return pu.save_figure(fig, FIG_NAME.format(dataset=dataset, x=x_key, y=y_key))


def make_plots(nested_data, datasets=None, pairs=None):
    """One figure per dataset (default DATASETS) per (x, y) pair (default PAIRS)."""
    if SERVER_TIME_IN_WAN:   # a no-op on data that already has it
        nested_data = load_results.with_server_time(nested_data)
    return [plot_pareto_single(nested_data, d, x, y)
            for d in (datasets or DATASETS) for x, y in (pairs or PAIRS)]


if __name__ == '__main__':
    g.setup_logging()
    g.setup_style()
    make_plots(load_results.load_results())