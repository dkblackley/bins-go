"""
plot_metric_vs_latency.py with Pareto frontiers in place of the lines: one 2x2
figure per dataset, one panel per entry of Y_KEYS (MRR@10, recall, relevancy,
faithfulness) against latency, sharing one latency label under the figure

    figures/pareto_comparison_<dataset>.pdf

The look matches plot_pareto_single.py: each method brings its BEST_N configs,
every one gets a marker in its method's colour, and the only line drawn by
default is the GLOBAL_FRONTIER over all methods pooled: the configs nothing
else beats on BOTH axes at once, i.e. the best anyone achieves at each latency,
made of whichever method wins in each region. The runs off that line are drawn
faint (POINTS = 'fade'). Turn METHOD_LINES on to also join each method's own
frontier.

'Better' follows g.METRICS (highest MRR, lowest latency, ...), so swapping X_KEY
or a Y_KEYS entry for something where lower is better needs no other change.
Every point drawn is logged with its folder, so

    python load_results.py <folder>

shows the full run behind it.
"""

import math

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.transforms as transforms
from matplotlib.lines import Line2D

import confidence as ci
import globals as g
import load_results
import plot_utils as pu
import select_configs as sc

X_KEY = 'wan_time'   # x axis of every panel, swap for 'total_time' (computation) or 'lan_time'
Y_KEYS = ['mrr', 'recall', 'answer_relevancy', 'faithfulness']   # left to right, then top to bottom
K = g.K_MAIN
DATASETS = ['msmarco', 'fever']   # the main-paper pair, one figure each. None follows g.DATASETS
                                  # (the DATASETS env variable) like the other scripts

TITLE = 'PPRAG Comparison - {dataset}'
# '{dataset}' becomes g.DATASET_LABELS[dataset]. None for no title, e.g. when
# the LaTeX caption already says which dataset it is

BEST_N = 5              # configs per method, picked by select_configs.py exactly as
                        # plot_metric_vs_latency.py picks them (None = every config in the sweep)
SELECT_COST = 'wan_time'   # what select_configs.py ranks the BEST_N picks by (cheaper is better):
                        #   'wan_time'         the plotted WAN latency, i.e. with g.INCLUDE_PREPROC on the
                        #                      offline phase amortized per query (the default)
                        #   'wan_time_online'  online WAN only, what the picks were ranked by before 2026-12-01
                        #                      (RAGAS exists for those picks too).
                        #                      Methods with no online-only value (Coeus: no offline phase,
                        #                      or INCLUDE_PREPROC off) fall back to 'wan_time'
SHOW_TIPTOE = True      # False leaves Tiptoe out entirely: no points, not in the global frontier, not in the legend
SHOW_COEUS = True       # same for Coeus
METHOD_FILTERS = {}     # method -> fixed run keys, e.g. {'bins': {'vec': 1}} to only use single-DB bins runs
LOG_X = True            # False: a linear x axis, from X_AXES where it has the (dataset, x key), else fitted
                        # to the data. True: X_LOG_AXES first, then X_AXES (e.g. scifact stays linear)
SERVER_TIME_IN_WAN = True   # running this file on its own: WAN = network + real server computation
                            # (load_results.with_server_time). From main.py, the switch above the call there decides

Y_LIM = None            # fallback for any (dataset, metric) not listed in Y_LIMS: None fits the data
                        # (what the new datasets get), or a (lo, hi) for every unlisted panel
Y_LIMS = {              # per-(dataset, metric) ranges, so each plot fills its axes. Ends and steps
                        # are picked so every tick is exact at Y_TICK_DP decimals (0.125 would print 0.12),
                        # and the error bars of the outlined points fit inside. msmarco / fever: 5 ticks
                        # (4 steps) holding the whole frontier, bars included, and a point of every method
    ('msmarco', 'mrr'): (0.12, 0.36),
    ('scifact', 'mrr'): (0.55, 0.7),
    ('msmarco', 'recall'): (0.2, 0.6),
    ('scifact', 'recall'): (0.74, 0.86),
    ('msmarco', 'answer_relevancy'): (0.6, 0.84),
    ('scifact', 'answer_relevancy'): (0.525, 0.75),
    ('msmarco', 'faithfulness'): (0.75, 0.95),
    ('scifact', 'faithfulness'): (0.55, 0.76),
    ('fever', 'mrr'): (0.3, 0.9),
    ('fever', 'recall'): (0.35, 0.95),
    ('fever', 'answer_relevancy'): (0.4, 0.8),
    ('fever', 'faithfulness'): (0.75, 0.9),
}
Y_TICK_STEP = 0.1       # one gridline and one label every 0.1
Y_TICK_STEPS = {
('msmarco', 'mrr'): 0.06,
('scifact', 'mrr'): 0.05,
('scifact', 'recall'): 0.04,
('msmarco', 'recall'): 0.1,
('msmarco', 'faithfulness'): 0.05,
('msmarco', 'answer_relevancy'): 0.06,
('scifact', 'answer_relevancy'): 0.075,
('scifact', 'faithfulness'): 0.07,
('fever', 'mrr'): 0.15,
('fever', 'recall'): 0.15,
('fever', 'answer_relevancy'): 0.1,
('fever', 'faithfulness'): 0.05,
}       # per-(dataset, metric) steps, overriding Y_TICK_STEP
Y_GROW = False           # widen a Y_LIMS range (by whole tick steps) when a point would fall outside
                        # it, e.g. a baseline below the range picked for our methods. Logged when it happens
Y_TICK_DP = 2           # decimals on the y tick labels, trailing zeros dropped (trim_tick)

# ==========================================
# THE POINTS AND THE LINES
# ==========================================

POINTS = 'fade'         # which of a method's runs get a marker:
                        #   'all'       every run in the pool, i.e. all BEST_N picks
                        #   'frontier'  only the runs on the frontier (POINTS_AGAINST)
                        #   'fade'      the frontier solid, the rest faint
POINTS_AGAINST = 'global'   # which frontier 'frontier'/'fade' judge a run against:
                        #   'global'  the pooled frontier, i.e. the black line that is actually
                        #             drawn, so a run is solid exactly when it sits on that line
                        #   'method'  that method's own frontier, which also keeps runs the line
                        #             skips because another method dominates them
DOMINATED_ALPHA = 0.45  # 'fade' only
DOMINATED_SIZE = 0.75   # 'fade' only: marker size of those points, as a fraction of MARKER_SIZE

GLOBAL_FRONTIER = True  # the frontier over ALL methods pooled together, i.e. the best anyone
                        # achieves at each latency. Every point on it is already drawn in its
                        # own method's colour, so the line only says which of them survive the
                        # comparison across methods
GLOBAL_COLOR = '#000000'
GLOBAL_LINESTYLE = '-'
GLOBAL_WIDTH = g.LINE_WIDTH
GLOBAL_LABEL = 'Pareto Frontier'

METHOD_LINES = False    # also join each method's own frontier, one line per method. False leaves
                        # the global line as the only line, with every config a scatter point
STEP = False            # True draws a line as a staircase (what is actually attainable between
                        # two configs) instead of joining the points straight
LINE_WIDTH = g.LINE_WIDTH

MARKER = 'o'            # every point's shape: colour alone carries the method
PER_METHOD_MARKERS = False   # True takes each method's shape from g.METHOD_MARKERS instead
MARKER_SIZE = g.MARKER_SIZE         # in points: big enough to read the shape, not just the colour
MARKER_EDGE = 0         # white ring around a marker, in points (0 = none), so two methods
                        # landing on the same spot stay apart
FRONTIER_EDGE = 0.6     # black outline around the points on the global frontier, in points
                        # (0 = none), as in plot_pareto_grid.py. Their error bars get the same
                        # outline, joined to the marker's into one shape (see draw_outlined)
FRONTIER_EDGE_COLOR = '#000000'
CI = True               # error bars: the confidence interval of each point's mean over the queries
                        # (confidence.py; level / method are g.CI_LEVEL / g.CI_METHOD, 95% bootstrap).
                        # Needs the per-query files in the run's folder: results*.json for MRR / Recall,
                        # rag_ragas_*.csv for RAGAS. A point without them is drawn without a bar
CI_METRICS = ('faithfulness', 'answer_relevancy')   # the y keys that get a bar
CI_POINTS = 'solid'     # which markers get a bar: 'solid' (the frontier ones when POINTS is 'fade'),
                        # or 'all' (the faded ones too)
CI_WIDTH = 0.35          # bar line width, in points
CI_CAPSIZE = 1          # cap width, in points (0 = no caps)
CI_ALPHA = 0.9          # bars of points off the global frontier; the outlined ones are opaque,
                        # since the outline underneath would show through and darken them
CI_OUTLINE = FRONTIER_EDGE   # black edge either side of the bars of points OFF the global frontier
CI_OUTLINE_COLOR = FRONTIER_EDGE_COLOR   # (0 = none); on-frontier bars always take FRONTIER_EDGE
CI_IN_RANGE = False     # True lets Y_GROW widen a panel's range to fit the bar ends too, not just the
                        # points (with fixed Y_LIMS a bar past the edge is otherwise cut off)

METHOD_ON_TOP = True    # where markers of different methods overlap, they stack in legend order: the
                        # first legend entry (Bin) on top, then Tree, PACMANN, ... down to the last.
                        # Applies to every marker, faded or outlined, and an outlined point's bars
Y_ON_TOP = True         # where markers overlap, the one higher up the y axis is drawn on top: each
                        # marker's zorder gets a nudge from its y within the panel. With METHOD_ON_TOP
                        # this only orders the markers of one method among themselves
FADED_ON_TOP = False    # POINTS = 'fade': False draws every solid (frontier) marker over every faded
                        # (dominated) one, whatever the methods. True puts the faded ones on top instead.
                        # METHOD_ON_TOP / Y_ON_TOP then order the markers within each of the two groups
Z_SPAN = 0.45           # all of the zorder room those two take, above the base of 2: kept under 0.5, so
                        # markers stay between the CI bars (1.5) and anything at 2.5+. An outlined
                        # frontier point and its bars move up together

SAME_POINT_TOL = 1e-6   # two frontier points closer than this (relative to the spread of the
                        # data) are the same point: one marker, and no line drawn between them

# ==========================================
# THE FIGURE
# ==========================================

EVEN_LOG_X_TICKS = {    # x keys on a log axis with exactly this many ticks, evenly spaced
    'total_time': 4,    # from the smallest to the largest value plotted
    'comm_kb': 4,
}
EVEN_LOG_X_PAD = 0.0   # room either side of the outer ticks, as a fraction of the log range

MAIN_WAN_AXIS = (0.3, 12.0, (0.3, 1, 3, 12))   # amortized WAN (g.INCLUDE_PREPROC). Like the y axes, the axis
                                               # starts and ends on a labelled tick. Every 1/2/5 tick would
                                               # crowd a half-width panel
X_LOG_AXES = {          # (dataset, x key) -> (lo, hi, ticks): a log x axis with these limits and
    # ('msmarco', 'wan_time'): (0.1, 11.0, (0.1, 0.5, 2, 11)),   # exactly these ticks. Log, as the configs span ~2 decades
    # ('msmarco', 'wan_time'): MAIN_WAN_AXIS,   # exactly these ticks. Log, as the configs span ~2 decades
    # ('msmarco', 'wan_time'): (0.25, 25.0, (0.25, 1, 5, 25)),   # whole Pareto frontier (0.66 .. 10.87 s), no Coeus
    # ('msmarco', 'wan_time'): (0.25, 256.0, (0.25, 1, 4, 16, 64, 256)),   # 6 ticks, x4 each: the whole frontier
    #                                                            # (0.66 .. 15.4 s) and every method, Coeus' cheapest at 111.9 s
    # ('msmarco', 'wan_time'): (0.5, 16.0, (0.5, 1, 2, 4, 8, 16)),   # 6 ticks, x2 each: frontier tops out at
    #                                                            # 15.4 s, so its last marker is cut off at 16
    ('msmarco', 'wan_time'): (0.5, 20.0, (0.5, 1, 2, 5, 10, 20)),   # 6 ticks, 1/2/5: the whole frontier
    #                                                            # (0.66 .. 15.4 s) with room at the top, no Coeus
    # ('msmarco', 'wan_time'): (0.6, 150.0, (0.6, 4, 25, 150)),  # every method has a point (Coeus' cheapest is 111.9 s)
    # ('fever', 'wan_time'): (0.1, 11.0, (0.1, 0.5, 2, 11)),   # and the cheap end would be squashed on a
    ('fever', 'wan_time'): (0.1, 30.0, (0.1, 0.3, 1, 3, 10, 30)),   # 6 ticks: the whole frontier (0.229 .. 13.9 s)
    #                                                            # and every method, Coeus' cheapest at 18.98 s
    # ('fever', 'wan_time'): (0.1, 100.0, (0.1, 1, 10, 100)),    # whole Pareto frontier (0.229 .. 552.9 s: the top is
    #                                                            # Coeus on answer relevancy, then Tree at 13.9 s on recall)
    # ('fever', 'wan_time'): (0.2, 25.0, (0.2, 1, 5, 25)),       # every method has a point (Coeus' cheapest is 18.98 s);
    #                                                            # loses the 552.9 s Coeus frontier point
}                                             # linear axis. FEVER starts lower: its cheapest Bin (0.221 s,
                                              # on the frontier) would be cut off at 0.3. A log axis can't
                                              # start at 0

X_AXES = {              # (dataset, x key) -> (lo, hi, step): a plain (not log) x axis with these
    ('scifact', 'wan_time'): (0.0, 0.6, 0.2),   # limits and a tick every step. With LOG_X on, only for what
                                                # X_LOG_AXES leaves out; with it off, for everything listed.
                                                # Anything in neither falls back to EVEN_LOG_X_TICKS / LOG_X
    ('msmarco', 'wan_time'): (0.0, 20.0, 4.0),  # LOG_X off: 6 ticks, the whole frontier (0.66 .. 15.4 s), no Coeus
    ('fever', 'wan_time'): (0.0, 20.0, 4.0),    # LOG_X off: 6 ticks, the whole frontier (0.229 .. 13.9 s) and
                                                # Coeus' cheapest (18.98 s), as on the log axis
}

X_LABELS = {                           # overrides g.label()
    'comm_kb': 'Bytes Sent',           # the ticks carry the unit (KB/MB/GB)
    'total_time': 'Computation (ms)',  # ticks are drawn in ms (ms_tick), the data stays in s
}

GRID_FIG_SIZE = (2.0 * g.FIG_SIZE[0], 1.5 * g.FIG_SIZE[1])
# (width, height) in inches for one dataset's figure: two single plots wide,
# plus room for a title, the latency label and the legend

PANEL_GAP = -0.05   # space between the left and right panels, as a fraction of the figure width (matplotlib's default is 0.02)
ROW_GAP = -0.05    # space between the top and bottom panels, as a fraction of the figure height

X_TICK_SUBS = (1.0, 2.0, 5.0)   # label these points in each decade: ..., 0.02, 0.05, 0.1, 0.2, ...

TICK_SIZE = g.TICK_SIZE   # tick labels in this figure only (g.TICK_SIZE is 12 everywhere else)

Y_LABEL_Y = (0.42, 0.2)   # height of each metric name up its own panel, one per row (top, bottom),
                           # 0 = bottom of the panel, 1 = top (raise a number to move that row's labels up)
Y_LABEL_PAD = 2            # gap between the metric name and the y tick labels, in points
Y_LABEL_X = -0.3          # x of every metric name, as a fraction of its panel's width (0 = the
                           # y axis, negative = left of it). Pinned rather than left to Y_LABEL_PAD
                           # because matplotlib places the label off the widest tick label, so a
                           # panel with wider ticks ('0.96' vs '0.3') would sit further out than
                           # the rest. None restores the automatic placement from Y_LABEL_PAD.

X_LABEL_SIZE = g.FONT_SIZE + 2   # Because it is just one single label, make it bigger
SUP_X_LABELS = {'wan_time': 'WAN Latency (s)'}   # its text per x key; others fall back to x_label()
X_LOG_SUFFIX = ' (log)'          # added to it when the x axis is on a log scale

LEGEND_ROWS = None
# one centred legend line per row, under the figure. None takes g.METHOD_LEGEND_ROWS
# and adds 'global' (the GLOBAL_FRONTIER line) to the last row, or to a row of its own
# when that row already holds LEGEND_ROW_MAX entries. An entry is a method (labelled
# from g.METHOD_LEGEND_LABELS) or 'global'. Methods with no point in the figure (e.g.
# a baseline only run on one dataset) are left out, as is 'global' while it is off
LEGEND_ROW_MAX = 3
LEGEND_MARKER_SIZE = g.MARKER_SIZE          # markers in the legend, where they need less room
LEGEND_STYLE = dict(handlelength=0.75, fontsize=g.LEGEND_SIZE)   # on top of g.LEGEND_STYLE /
                                                     # g.METHOD_LEGEND_STYLE

# ==========================================
# ROW MODE: every dataset in one figure
# ==========================================

ROW_MODE = True         # True: ONE figure, figures/pareto_comparison_rows.pdf, a row per dataset (its name
                        # rotated down the far left) and a column per ROW_Y_KEYS metric (its name as the
                        # y label, see ROW_Y_LABELS), one ROW_TITLE, one latency label, one legend. Each
                        # row keeps its own x ticks, as the datasets have different latency axes.
                        # False: the 2x2 figure per dataset above
ROW_Y_KEYS = ['mrr', 'recall', 'answer_relevancy', 'faithfulness']   # the columns, left to right
ROW_Y_LABELS = 'per_axis'          # where the metric names go, rotated on the y side:
                                 #   'shared'    one big label per column, centred on the whole column
                                 #               (spanning every row)
                                 #   'per_axis'  a smaller label on every panel's own y axis
ROW_Y_LABEL_SIZE = {'shared': g.FONT_SIZE + 1, 'per_axis': g.FONT_SIZE}   # their font size, per ROW_Y_LABELS
ROW_PER_AXIS_LABEL_Y = 0.42      # 'per_axis' only: height of each label up its panel (0 = bottom, 1 = top),
                                 # a little under the middle so the arrow above it stays inside the panel
ROW_PER_AXIS_LABEL_YS = {'faithfulness': 0.35}   # per-metric overrides of ROW_PER_AXIS_LABEL_Y: 'Faithfulness'
                                 # is the longest name, so it sits higher to keep clear of the bottom
ROW_TITLE = 'PPRAG Comparison'   # None for no title
ROW_TITLE_PAD = 0.02              # space between the bottom of ROW_TITLE and the top of the plots, in inches
                                 # (the figure grows by it, so the panels keep their size)
ROW_TITLE_SIZE = g.SUP_TITLE_SIZE
ROW_PANEL_SIZE = (g.FIG_SIZE[0], g.FIG_SIZE[1])     # (width, height) of one panel's cell, in inches, tick labels and y label
                                 # included; the title, latency label and legend are added on top of that
ROW_PANEL_GAP = -1.0             # space between columns, as a fraction of the figure width
ROW_ROW_GAP = -1.0              # space between rows, as a fraction of the figure height
ROW_TICK_SIZE = g.TICK_SIZE               # tick labels in row mode
ROW_DATASET_STRIP = 0.05          # width of the strip down the left that holds the dataset names, in inches
ROW_DATASET_SIZE = g.FONT_SIZE            # the dataset names
ROW_DATASET_WEIGHT = 'bold'      # 'normal' for regular Times New Roman
ROW_LEGEND_ROWS = [['bins', 'tree', 'pacmann', 'coeus', 'tiptoe', 'global']]           # legend lines in row mode, LEGEND_ROWS-style; None takes g.METHOD_LEGEND_ROWS
                                 # ('Bin  Tree', then 'PACMANN  Coeus  Tiptoe') and adds the frontier to
                                 # the last line, unless that line already holds ROW_LEGEND_ROW_MAX entries
ROW_LEGEND_ROW_MAX = 4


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
    every method pooled). Runs landing on the same point are all kept here, unlike
    in frontier(), where the duplicate would only redraw a marker already there.
    """
    dominates = dominance(x_key, y_key)
    return {id(r) for r in runs if not any(dominates(o, r) for o in pool if o is not r)}


def frontier(runs, x_key, y_key, name=''):
    """
    The non-dominated runs, sorted by x. A run is dominated when another is at
    least as good on both axes (each in its own better direction) and strictly
    better on one. Runs landing on the same point (within SAME_POINT_TOL of the
    spread of the data) are kept once, so they draw one marker and no line is
    drawn from a point to itself.
    """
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
# TICKS (as in plot_metric_vs_latency.py)
# ==========================================

def decimal_tick(value, _pos=None):
    """Tick label as a plain decimal ('0.02'), not scientific notation ('2 x 10^-2')."""
    return f'{value:g}'


def trim_tick(value, _pos=None):
    """Tick label rounded to Y_TICK_DP decimals with trailing zeros dropped, so a
    0.05 step prints 0.6, 0.65, 0.7 rather than 0.60, 0.65, 0.70 (or 0.6, 0.7, 0.7)."""
    text = f'{value:.{Y_TICK_DP}f}'
    if '.' in text:
        text = text.rstrip('0').rstrip('.')
    return '0' if text in ('', '-', '-0') else text


def round_short(value):
    """Whole number from 1 up (2.6 -> 3), one significant figure below (0.39 -> 0.4, 0.042 -> 0.04)."""
    return round(value) if value >= 1 else float(f'{value:.1g}')


BYTE_UNITS = ['KB', 'MB', 'GB']
BYTE_UNIT_UP = 100   # move to the next unit from here, so 400 KB shows as 0.4 MB


def byte_unit(kb):
    """(value, unit index) for a value in KB, in whichever unit keeps it under BYTE_UNIT_UP."""
    for i in range(len(BYTE_UNITS)):
        if abs(kb) < BYTE_UNIT_UP or i == len(BYTE_UNITS) - 1:
            return kb, i
        kb /= 1024


def bytes_tick(kb, _pos=None):
    """Tick label for a value in KB: '0.4MB', '3MB', '12KB'."""
    value, i = byte_unit(kb)
    return f'{round_short(value):g}{BYTE_UNITS[i]}'


def round_bytes(kb):
    """kb moved to the value its bytes_tick label shows, so the label is exact."""
    value, i = byte_unit(kb)
    return round_short(value) * 1024 ** i


def ms_tick(seconds, _pos=None):
    """Tick label for a value in seconds, shown in ms: 0.00042 -> '0.4'."""
    return f'{round_short(seconds * 1000):g}'


def round_ms(seconds):
    """seconds moved to the value its ms_tick label shows, so the label is exact."""
    return round_short(seconds * 1000) / 1000


TICK_STYLES = {   # x key -> (rounder, formatter) for even_log_ticks
    'comm_kb': (round_bytes, bytes_tick),
    'total_time': (round_ms, ms_tick),
}


def even_log_ticks(ax, x_key, xs):
    """
    Log x axis with EVEN_LOG_X_TICKS[x_key] ticks spread evenly (in log space)
    from min(xs) to max(xs), each nudged to the value its label shows.
    """
    xs = [x for x in xs if x > 0]
    if not xs:
        return
    lo, hi, n = min(xs), max(xs), EVEN_LOG_X_TICKS[x_key]
    step = (hi / lo) ** (1 / (n - 1)) if hi > lo else 1
    rounder, formatter = TICK_STYLES.get(x_key, (round_short, decimal_tick))
    ticks = sorted({rounder(lo * step ** i) for i in range(n)})

    pad = (hi / lo) ** EVEN_LOG_X_PAD if hi > lo else 1.5
    ax.set_xscale('log')
    ax.set_xlim(min(lo, ticks[0]) / pad, max(hi, ticks[-1]) * pad)
    ax.xaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(formatter))
    ax.xaxis.set_minor_locator(ticker.NullLocator())


def x_label(x_key):
    return X_LABELS.get(x_key, g.label(x_key))


# ==========================================
# DRAWING
# ==========================================

def method_runs(nested_data, dataset, best_n=BEST_N):
    """{method: runs} for one dataset, cut down to the best_n picks per method when best_n is set."""
    hidden = {m for m, show in (('tiptoe', SHOW_TIPTOE), ('coeus', SHOW_COEUS)) if not show}
    per_method = {}
    for method in g.METHOD_ORDER:
        if method in hidden:
            continue
        fixed = METHOD_FILTERS.get(method, {})
        runs = pu.get_runs(nested_data, method, dataset, k=K, **fixed)
        if best_n:
            cost = SELECT_COST if runs and all(pu.is_number(r.get(SELECT_COST)) for r in runs) else 'wan_time'
            if cost != SELECT_COST:
                pu.log.debug("%s/%s: no %s on every run, BEST_N picked by wan_time", method, dataset, SELECT_COST)
            runs = sc.select_configs(runs, n=best_n, cost_key=cost, name=f'{method}/{dataset}')
        per_method[method] = runs
    return per_method


def marker_for(method):
    """The shape of one method's points: MARKER for everyone, unless PER_METHOD_MARKERS."""
    return g.METHOD_MARKERS[method] if PER_METHOD_MARKERS else MARKER


def marker_style(method, size=MARKER_SIZE):
    """Marker keywords for a point in one method's colour, with a white ring."""
    color = g.METHOD_COLORS[method]
    return dict(marker=marker_for(method), markersize=size, markerfacecolor=color,
                markeredgecolor='white' if MARKER_EDGE else color,
                markeredgewidth=MARKER_EDGE, zorder=2)


def draw_panel(ax, runs_by_method, dataset, y_key, x_key=X_KEY, tick_size=TICK_SIZE + 2):
    """
    One panel: a marker per config in its method's colour (POINTS), the
    frontier over all methods pooled as one black line (GLOBAL_FRONTIER) and,
    if METHOD_LINES is on, each method's own frontier as a line of its own.
    Returns the methods that got at least one point, for the legend. Labels,
    titles and the legend are set by the caller.
    """
    ax.grid(True, which='major')
    ax.tick_params(labelsize=tick_size)

    def usable(runs):
        return [r for r in runs if pu.is_number(r.get(x_key)) and pu.is_number(r.get(y_key))]

    pooled = [r for runs in runs_by_method.values() for r in usable(runs)]

    def draw(runs, **kwargs):
        return ax.plot([r[x_key] for r in runs], [r[y_key] for r in runs], **kwargs)

    ci_keys = [key for key in (x_key, y_key) if CI and key in CI_METRICS]
    if ci_keys:
        ci.add_ci(pooled, ci_keys)
        ci.report_missing()

    def draw_ci(runs, color, alpha=CI_ALPHA):
        ci.errorbars(ax, runs, x_key, y_key, ci_keys, color,
                     width=CI_WIDTH, capsize=CI_CAPSIZE, alpha=alpha,
                     outline=CI_OUTLINE, outline_color=CI_OUTLINE_COLOR)

    y_lo = min((r[y_key] for r in pooled), default=0.0)
    y_span = max((r[y_key] for r in pooled), default=0.0) - y_lo

    layers = method_layers(runs_by_method)   # method -> 0 (bottom) .. n - 1 (top)
    band = Z_SPAN / 2 if POINTS == 'fade' else Z_SPAN   # faded and solid markers get a band each
    slot = band / max(len(layers), 1) if METHOD_ON_TOP else band   # one method's share of a band

    def nudge(run, method, faded=False):
        """How far above the base zorder of 2 one run's marker sits: the band of its group
        (FADED_ON_TOP: faded over solid, or under), its method's slot in that band
        (METHOD_ON_TOP), plus Y_ON_TOP's nudge from its y within that slot (0 at the panel's
        lowest y, most of the slot at its highest, so it never reaches the next method's)."""
        z = band if POINTS == 'fade' and faded == FADED_ON_TOP else 0.0
        if METHOD_ON_TOP:
            z += layers[method] * slot
        if Y_ON_TOP and y_span:
            z += 0.9 * slot * (run[y_key] - y_lo) / y_span
        return z

    def draw_markers(runs, method, size=MARKER_SIZE, faded=False, **kwargs):
        """The runs' markers: one line, or with Y_ON_TOP one marker each, nudged up in
        zorder by its y, so where two overlap the higher one is on top."""
        style = marker_style(method, size)
        if not Y_ON_TOP and not METHOD_ON_TOP and POINTS != 'fade':
            draw(runs, linestyle='none', **style, **kwargs)
            return
        for run in runs:
            draw([run], linestyle='none', **{**style, 'zorder': style['zorder'] + nudge(run, method, faded)}, **kwargs)

    def draw_outlined(run, method):
        """
        One point on the global frontier, its marker and error bars outlined as a
        single shape: first a black silhouette (the bars FRONTIER_EDGE wider on
        each side, the caps FRONTIER_EDGE longer, the marker FRONTIER_EDGE bigger),
        then the coloured bars and marker on top of it. The coloured bar runs
        straight into the coloured marker, so the outline wraps both with no
        black ring cutting across where the bar leaves the point, and it is clear
        which bars belong to which point. The visible outline is FRONTIER_EDGE
        wide all round, as a marker edge of that width would be.
        """
        color, edge, z = g.METHOD_COLORS[method], FRONTIER_EDGE, 2 + nudge(run, method)
        for layer, (paint, grow) in enumerate(((FRONTIER_EDGE_COLOR, edge), (color, 0.0))):
            zorder = z + layer * 1e-9   # the colour just over its own outline, under any point above
            if ci_keys:
                ci.errorbars(ax, [run], x_key, y_key, ci_keys, paint, width=CI_WIDTH + 2 * grow,
                             capsize=CI_CAPSIZE + grow if CI_CAPSIZE else 0, alpha=1.0, zorder=zorder)
            draw([run], linestyle='none', marker=marker_for(method),
                 markersize=MARKER_SIZE + (edge if grow else -edge),
                 markerfacecolor=paint, markeredgewidth=0, zorder=zorder)

    global_front = on_frontier(pooled, pooled, x_key, y_key) if FRONTIER_EDGE else set()

    if GLOBAL_FRONTIER:
        front = frontier(pooled, x_key, y_key, name=f'all/{dataset}')
        for run in front:
            pu.log.info("%-9s %-8s %-8s %-18s %s=%-10.4g %s=%-10.4g %s", 'global', 'all',
                        dataset, y_key, x_key, run[x_key], y_key, run[y_key], run['folder'])
        if len(front) > 1:   # a single point is already drawn in its method's colour
            draw(front, color=GLOBAL_COLOR, linewidth=GLOBAL_WIDTH, linestyle=GLOBAL_LINESTYLE,
                 marker='', drawstyle=step_style(x_key) if STEP else 'default',
                 zorder=1)   # under the method markers, which are its own points

    plotted, drawn, barred = [], set(), []   # barred: the runs given an error bar
    for method, runs in runs_by_method.items():
        name = f'{method}/{dataset}'
        good = usable(runs)
        if not good:
            pu.warn_once("pareto_comparison: %s has no run with both %s and %s",
                         name, x_key, y_key)
            continue
        front = frontier(good, x_key, y_key, name=name)   # the METHOD_LINES line
        on_front = on_frontier(good, pooled if POINTS_AGAINST == 'global' else good, x_key, y_key)
        shown = good if POINTS == 'all' else [r for r in good if id(r) in on_front]
        faded = [r for r in good if id(r) not in on_front] if POINTS == 'fade' else []
        plotted += [r[x_key] for r in shown] + [r[x_key] for r in faded]
        drawn.add(method)
        for run in shown + faded:
            pu.log.info("%-9s %-8s %-8s %-18s %s=%-10.4g %s=%-10.4g %s%s",
                        'frontier' if id(run) in on_front else 'faded' if POINTS == 'fade' else 'point',
                        method, dataset, y_key, x_key, run[x_key], y_key, run[y_key], run['folder'],
                        ci.ci_text(run, ci_keys))

        color = g.METHOD_COLORS[method]
        if faded:
            if CI_POINTS == 'all':
                draw_ci(faded, color, alpha=CI_ALPHA * DOMINATED_ALPHA)
            draw_markers(faded, method, MARKER_SIZE * DOMINATED_SIZE, faded=True, alpha=DOMINATED_ALPHA)
        outlined = [r for r in shown if id(r) in global_front]
        plain = [r for r in shown if id(r) not in global_front]
        draw_ci(plain, color)
        barred += shown + (faded if CI_POINTS == 'all' else [])
        # the line and the markers are drawn separately: the line follows the
        # method's frontier, the markers cover every config POINTS asks for, and
        # a frontier down to one point would only draw a stub of a line
        if METHOD_LINES and len(front) > 1:
            draw(front, color=g.METHOD_COLORS[method], linewidth=LINE_WIDTH, marker='',
                 drawstyle=step_style(x_key) if STEP else 'default', zorder=2)
        draw_markers(plain, method)   # the legend is built by hand (legend_handle), so no label here
        for run in outlined:
            draw_outlined(run, method)

    def warn_outside(lo, hi):
        outside = [x for x in plotted if not lo <= x <= hi]
        if outside:
            pu.warn_once("pareto_comparison: %s/%s has %d point(s) outside the x axis (%g, %g), e.g. %g",
                         dataset, x_key, len(outside), lo, hi, outside[0])

    if LOG_X and (dataset, x_key) in X_LOG_AXES:
        lo, hi, ticks = X_LOG_AXES[(dataset, x_key)]
        ax.set_xscale('log')
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(ticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(decimal_tick))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        warn_outside(lo, hi)
    elif (dataset, x_key) in X_AXES:
        lo, hi, step = X_AXES[(dataset, x_key)]
        ax.set_xlim(lo, hi)
        n = math.floor((hi - lo) / step + 1e-6)   # counted from lo, rounded as on the y axis
        ax.xaxis.set_major_locator(ticker.FixedLocator([round(lo + i * step, 10) for i in range(n + 1)]))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(decimal_tick))   # 0, 4, 8 / 0, 0.2, 0.4
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        warn_outside(lo, hi)
    elif LOG_X and x_key in EVEN_LOG_X_TICKS:
        even_log_ticks(ax, x_key, plotted)
    elif LOG_X:
        ax.set_xscale('log')
        ax.autoscale_view()
        lo, hi = ax.get_xlim()
        # over ~2 decades the 1/2/5 ticks crowd (and LogLocator's auto numticks then drops every tick), so
        # label the powers of ten only
        subs = X_TICK_SUBS if lo > 0 and hi / lo < 150 else (1.0,)
        ax.xaxis.set_major_locator(ticker.LogLocator(base=10, subs=subs, numticks=20))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(decimal_tick))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        # set_xscale resets the tick locators, so the minor ticks new_figure()
        # switched off come back (labelled 2x10^-2, 3x10^-2, ... on top of each
        # other on a narrow range) unless they are switched off again here

    ys = [r[y_key] for r in pooled]
    if CI_IN_RANGE:
        ys += ci.extent(barred, y_key)
    lo, hi, step = y_range(dataset, y_key, ys,
                           Y_TICK_STEPS.get((dataset, y_key), Y_TICK_STEP))
    ax.set_ylim(lo, hi)
    # ticks counted from the bottom of the range (lo, lo + step, ...), not from 0 as MultipleLocator would;
    # rounded so float noise (0.2 + 3 * 0.15 = 0.6499999...) neither drops the top tick nor shows in the label
    n = math.floor((hi - lo) / step + 1e-6)
    ax.yaxis.set_major_locator(ticker.FixedLocator([round(lo + i * step, 10) for i in range(n + 1)]))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(trim_tick))
    return drawn


def method_layers(runs_by_method):
    """
    {method: layer} for METHOD_ON_TOP, 0 the bottom: the reverse of the legend order
    (LEGEND_ROWS, or ROW_LEGEND_ROWS in ROW_MODE, read row by row), so the first legend
    entry is drawn on top. Methods not in the legend go under all of them, in g.METHOD_ORDER.
    """
    rows = legend_rows(set(g.METHOD_ORDER), *((ROW_LEGEND_ROWS, ROW_LEGEND_ROW_MAX) if ROW_MODE
                                             else (LEGEND_ROWS, LEGEND_ROW_MAX)))
    order = [e for row in rows for e in row if e in g.METHOD_ORDER]
    order += [m for m in g.METHOD_ORDER if m not in order]
    order = [m for m in order if m in runs_by_method]   # top first
    return {m: len(order) - 1 - i for i, m in enumerate(order)}


def y_range(dataset, y_key, ys, step):
    """
    (lo, hi, step) for this panel: Y_LIMS and the tick step, unless Y_GROW and a
    value falls outside, in which case the range is widened to the next tick past
    it and the step doubled until there are no more ticks than Y_LIMS gave.
    """
    lim = Y_LIMS.get((dataset, y_key), Y_LIM)
    if lim is None:   # nothing picked for this dataset: about 5 round ticks around the data
        lo, hi = pu.fit_range(ys)
        step = nice_step((hi - lo) / 3)
        return math.floor(lo / step) * step, math.ceil(hi / step) * step, step
    lo, hi = lim
    if not Y_GROW or not ys:
        return lo, hi, step
    max_ticks = round((hi - lo) / step) + 1
    while True:
        eps = step * 1e-6   # so float noise (0.2 / 0.1 = 2.0000000000000004) never widens a range
        new_lo = lo if min(ys) >= lo - eps else math.floor(min(ys) / step + eps) * step
        new_hi = hi if max(ys) <= hi + eps else math.ceil(max(ys) / step - eps) * step
        if (new_hi - new_lo) / step + 1 <= max_ticks + 1 + eps:   # allow one extra tick
            break
        step *= 2
    if (new_lo, new_hi) != (lo, hi):
        pu.warn_once("pareto_comparison: %s/%s y range widened from (%g, %g) to (%g, %g), tick "
                     "every %g, to fit every point; set Y_LIMS/Y_TICK_STEPS to choose it yourself",
                     dataset, y_key, lo, hi, round(new_lo, 6), round(new_hi, 6), round(step, 6))
    return new_lo, new_hi, step


def nice_step(size):
    """The 1 / 2 / 2.5 / 5 x 10^n at or above `size`."""
    if not size > 0:
        return 0.1
    power = 10 ** math.floor(math.log10(size))
    return next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= size * (1 - 1e-9))


def legend_rows(drawn, rows=LEGEND_ROWS, row_max=LEGEND_ROW_MAX):
    """`rows` (LEGEND_ROWS), or the default built from g.METHOD_LEGEND_ROWS with 'global' added to
    the last row (or a row of its own once that holds row_max entries), without the methods not
    in `drawn`."""
    if rows is None:
        listed = {m for row in g.METHOD_LEGEND_ROWS for m in row}
        rows = list(g.METHOD_LEGEND_ROWS) + [[m for m in g.METHOD_ORDER if m not in listed]]
        rows = [[m for m in row if m in drawn] for row in rows]
        rows = [row for row in rows if row]
        if rows and len(rows[-1]) < row_max:
            rows[-1].append('global')
        else:
            rows.append(['global'])
    return [[e for e in row if e == 'global' or e in drawn] for row in rows]


def legend_handle(entry):
    """
    The legend line for one LEGEND_ROWS entry, or None when that entry was not
    drawn. A method is its colour as a line when METHOD_LINES draws lines, and
    as a plain marker otherwise.
    """
    if entry in g.METHOD_ORDER:
        color = g.METHOD_COLORS[entry]
        shape = dict(marker='') if METHOD_LINES else dict(
            marker=marker_for(entry), markersize=LEGEND_MARKER_SIZE,
            markerfacecolor=color, markeredgecolor=color, linestyle='none')
        return Line2D([], [], color=color, linewidth=LINE_WIDTH,
                      label=g.METHOD_LEGEND_LABELS[entry], **shape)
    if entry == 'global' and GLOBAL_FRONTIER:
        return Line2D([], [], color=GLOBAL_COLOR, linewidth=GLOBAL_WIDTH,
                      linestyle=GLOBAL_LINESTYLE, marker='', label=GLOBAL_LABEL)
    pu.warn_once("pareto_comparison: legend entry %r was not drawn, left out", entry)
    return None


def combined_legend(fig, drawn, rows=None):
    """
    legend_rows() centred under the figure, one line per row ('Bin  Tree', then
    'PACMANN  Coeus  Tiptoe  Pareto Frontier'). `drawn` is the methods with a point. Same layout as pu.method_legend, which can't
    be used here because the frontier entry has to share a line with a method
    one: each line is its own legend, placed under the one before, since one
    legend can't centre a lone entry.
    """
    style = {**g.LEGEND_STYLE, **g.METHOD_LEGEND_STYLE, **LEGEND_STYLE}
    gap = g.METHOD_LEGEND_LINE_GAP / 72 / fig.get_figheight()   # points -> figure fraction

    fig.draw_without_rendering()   # lay out the figure so each line knows where to go
    top = fig.get_tightbbox().y0 / fig.get_figheight()   # bottom of the axes, labels, ...
    legends = []
    for row in rows if rows is not None else legend_rows(drawn):
        handles = [h for h in (legend_handle(entry) for entry in row) if h is not None]
        if not handles:
            continue
        legend = fig.legend(handles, [h.get_label() for h in handles],
                            loc='upper center', bbox_to_anchor=(0.5, top - gap),
                            ncol=len(handles), **style)
        legends.append(legend)
        fig.draw_without_rendering()
        top = legend.get_window_extent().transformed(fig.transFigure.inverted()).y0
    return legends


def plot_rows(nested_data, datasets, x_key=X_KEY):
    """
    ROW_MODE: one figure, a row per dataset and a ROW_Y_KEYS column per metric. The metric
    names are the y labels (ROW_Y_LABELS: one per column or one per panel), the dataset names
    run down a strip on the far left, every row keeps its own x tick labels, and the title,
    latency label and legend appear once.

    Each column is its own subfigure, so its supylabel can be centred on the whole column;
    the dataset names sit in a narrow subfigure of their own, each one pinned (by a blended
    transform) to the vertical middle of its row, so it follows wherever the layout puts it.
    """
    rows = []   # (dataset, {method: runs})
    for dataset in datasets:
        runs = method_runs(nested_data, dataset)
        if not any(pu.metrics_with_data(runs, x_key, [y]) for y in ROW_Y_KEYS):
            pu.log.warning("pareto_comparison_rows: %s has no run with %s and any of %s, row left out",
                           dataset, x_key, ROW_Y_KEYS)
            continue
        rows.append((dataset, runs))
    if not rows:
        pu.log.warning("pareto_comparison_rows: no dataset to draw, no figure")
        return

    if ROW_Y_LABELS not in ROW_Y_LABEL_SIZE:
        raise ValueError(f"ROW_Y_LABELS is {ROW_Y_LABELS!r}, expected one of {list(ROW_Y_LABEL_SIZE)}")
    n_rows, n_cols = len(rows), len(ROW_Y_KEYS)
    height = n_rows * ROW_PANEL_SIZE[1] + 0.3   # + the x label; row_title() adds the title's room
    fig = plt.figure(figsize=(ROW_DATASET_STRIP + n_cols * ROW_PANEL_SIZE[0], height), layout='constrained')
    fig.get_layout_engine().set(hspace=ROW_ROW_GAP)
    strip, *columns = fig.subfigures(1, n_cols + 1, wspace=ROW_PANEL_GAP,
                                     width_ratios=[ROW_DATASET_STRIP] + [ROW_PANEL_SIZE[0]] * n_cols)
    # one column of panels per subfigure; no sharex: each dataset has its own latency axis
    axes = list(zip(*(col.subplots(n_rows, 1, squeeze=False)[:, 0] for col in columns)))   # axes[row][col]

    drawn, shared = set(), []
    label_size = ROW_Y_LABEL_SIZE[ROW_Y_LABELS]
    for c, (col, y_key) in enumerate(zip(columns, ROW_Y_KEYS)):
        for r, (dataset, runs) in enumerate(rows):
            ax = axes[r][c]
            if not pu.metrics_with_data(runs, x_key, [y_key]):
                pu.warn_once("pareto_comparison_rows: %s has no run with %s, panel left empty", dataset, y_key)
                ax.set_axis_off()
                continue
            drawn |= draw_panel(ax, runs, dataset, y_key, x_key, tick_size=ROW_TICK_SIZE)
            if ROW_Y_LABELS == 'per_axis':
                g.add_arrow(ax.set_ylabel(g.label(y_key, K), fontsize=label_size,
                                          y=ROW_PER_AXIS_LABEL_YS.get(y_key, ROW_PER_AXIS_LABEL_Y)),
                            y_key, 'y')
        if ROW_Y_LABELS == 'shared':   # one per column, centred on its panels in center_supylabels
            shared.append(col.supylabel(g.label(y_key, K), fontsize=label_size))
            g.add_arrow(shared[-1], y_key, 'y')
        else:
            col.align_ylabels([axes[r][c] for r in range(n_rows)])

    for r, (dataset, _) in enumerate(rows):   # x: middle of the strip, y: middle of the row's panels
        where = transforms.blended_transform_factory(strip.transSubfigure, axes[r][0].transAxes)
        fig.text(0.1, 0.5, g.DATASET_LABELS.get(dataset, dataset), transform=where,
                        rotation=90, ha='left', va='center',   # at the outer edge, away from the y labels
                        fontsize=ROW_DATASET_SIZE, fontweight=ROW_DATASET_WEIGHT)
        # its room is the strip (ROW_DATASET_STRIP): constrained layout ignores figure texts, but
        # savefig's tight crop counts it, so it is never cut off at the edge

    log = axes[-1][0].get_xscale() == 'log'
    text = SUP_X_LABELS.get(x_key, x_label(x_key)) + (X_LOG_SUFFIX if log else '')
    g.add_arrow(fig.supxlabel(text, fontsize=X_LABEL_SIZE), x_key, 'x')
    if ROW_TITLE:
        row_title(fig, ROW_TITLE)

    combined_legend(fig, drawn, legend_rows(drawn, ROW_LEGEND_ROWS, ROW_LEGEND_ROW_MAX))
    center_supylabels(fig, columns, axes, shared)
    pu.save_figure(fig, 'pareto_comparison_rows')


TITLE_EDGE = 0.04   # inches between the top of the figure and the title (constrained layout's own h_pad)


def row_title(fig, title):
    """
    The title at the top, ROW_TITLE_PAD above the plots. Constrained layout reserves a fixed gap
    under a suptitle it places itself, but leaves one given an explicit y alone, so the title gets
    a y: the figure grows by the title's height plus the pad, and the layout is told (rect) to keep
    the panels out of that band. The title stays "in layout" so savefig's tight crop keeps it.
    """
    text = fig.suptitle(title, fontsize=ROW_TITLE_SIZE, va='top', y=1.0)   # y given: not auto-placed
    title_h = text.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi
    band = TITLE_EDGE + title_h + ROW_TITLE_PAD
    height = fig.get_figheight() + band
    fig.set_figheight(height)
    text.set_y(1 - TITLE_EDGE / height)
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - band / height))


def center_supylabels(fig, columns, axes, labels):
    """
    Move each column's shared y label (a supylabel, which sits at the middle of its whole
    subfigure, x tick labels included) to the middle of the column's plot area: halfway
    between the top of the first panel and the bottom of the last. Constrained layout only
    sets a supylabel's x, so the y set here survives the layout pass on save.
    """
    if not labels:
        return
    fig.draw_without_rendering()
    for c, (col, text) in enumerate(zip(columns, labels)):
        to_col = col.transSubfigure.inverted()
        top = to_col.transform(axes[0][c].get_window_extent().p1)[1]
        bottom = to_col.transform(axes[-1][c].get_window_extent().p0)[1]
        text.set_y((top + bottom) / 2)


def plot_dataset(nested_data, dataset, x_key=X_KEY):
    """
    The 2x2 figure for one dataset, a Y_KEYS metric per panel, all sharing the
    latency axis, labelled once per column under the bottom row. One legend
    below everything.
    """
    runs = method_runs(nested_data, dataset)
    y_keys = [y for y in Y_KEYS if pu.metrics_with_data(runs, x_key, [y])]
    if len(y_keys) < len(Y_KEYS):
        pu.warn_once("pareto_comparison/%s: no run has %s, panel(s) left out", dataset,
                     ', '.join(y for y in Y_KEYS if y not in y_keys))
    if not y_keys:
        pu.log.warning("pareto_comparison/%s: no run has %s and any of %s, no figure", dataset, x_key, Y_KEYS)
        return None
    n_rows = -(-len(y_keys) // 2)
    fig = plt.figure(figsize=(GRID_FIG_SIZE[0], GRID_FIG_SIZE[1]),
                     layout='constrained')
    fig.get_layout_engine().set(wspace=PANEL_GAP, hspace=ROW_GAP)
    axes = fig.subplots(n_rows, 2, sharex=True, squeeze=False)   # sharex: only the bottom row labels its ticks
    for ax in axes.flat[len(y_keys):]:
        ax.set_axis_off()

    drawn = set()
    for i, (ax, y_key) in enumerate(zip(axes.flat, y_keys)):
        drawn |= draw_panel(ax, runs, dataset, y_key, x_key)
        row = i // axes.shape[1]   # the top row's labels sit higher than the bottom row's
        label_y = Y_LABEL_Y[min(row, len(Y_LABEL_Y) - 1)] if n_rows > 1 else 0.3
        text = ax.set_ylabel(g.label(y_key, K), y=label_y, labelpad=Y_LABEL_PAD)
        if Y_LABEL_X is not None:   # same x in every panel, whatever its tick labels are
            ax.yaxis.set_label_coords(Y_LABEL_X, label_y)
        g.add_arrow(text, y_key, 'y')
    log = axes[-1][0].get_xscale() == 'log'   # the scale the axis really got (X_LOG_AXES, LOG_X, ...)
    text = SUP_X_LABELS.get(x_key, x_label(x_key)) + (X_LOG_SUFFIX if log else '')
    g.add_arrow(fig.supxlabel(text, fontsize=X_LABEL_SIZE), x_key, 'x')   # one label centred under both columns

    if TITLE:
        fig.suptitle(TITLE.format(dataset=g.DATASET_LABELS.get(dataset, dataset)), fontsize=g.SUP_TITLE_SIZE)

    combined_legend(fig, drawn)   # the methods drawn and the global frontier

    pu.save_figure(fig, f'pareto_comparison_{dataset}')


def make_plots(nested_data, datasets=None):
    """
    one figure per dataset (or, with ROW_MODE, one figure with a row each): `datasets`, else DATASETS,
    else g.DATASETS (the DATASETS env variable).
    """
    datasets = datasets or DATASETS or g.DATASETS
    if ROW_MODE:
        plot_rows(nested_data, datasets)
    else:
        for dataset in datasets:
            plot_dataset(nested_data, dataset)


if __name__ == '__main__':
    g.setup_logging()
    g.setup_style()
    data = load_results.load_results()
    make_plots(load_results.with_server_time(data) if SERVER_TIME_IN_WAN else data)