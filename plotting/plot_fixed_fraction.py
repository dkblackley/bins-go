"""
One cost metric (METRIC, e.g. WAN) of every private method at fixed fractions of the non-private reference's score:
50 / 70 / 90 / 95 % of exact dense's MRR@10 (SCORE = 'mrr') or Recall@10 (SCORE = 'recall').

    figures/fixed_fraction_<score>_<metric>_<d1>_<d2>...pdf   one per FIGURE_GROUPS entry, a panel per dataset: a group
                                                              of bars per fraction, a bar per method, best outlined

The reference is the same number plot_best_mrr.py draws as its dotted line: baselines.json's REFERENCE entry
('Dense' = exact dense), its MRR@10 or Recall@10. At fraction f the target is T = f x reference, and a config counts
when its raw score is at least T (RULE = 'at_least', the default), or, with RULE = 'match', within T +/- TOL
(frozen_values.matching; T +/- TOL_FALLBACK only for a method with nothing there). Of those, the one with the best
METRIC (lowest WAN / storage / ...) is the method's pick; ties go to the higher score. A method with no such config
is n/a. With 'at_least' a higher fraction can never give a lower METRIC (its configs are a subset of the lower one's).

The terminal gets, per dataset and fraction, every stat of each pick (MRR, Recall, WAN, LAN, comm, storage, config,
folder), then a LaTeX table per dataset (method rows, fraction columns, METRIC cells, best in bold) to paste.

    python plot_fixed_fraction.py
    SCORE=recall METRIC=client_storage_mb python plot_fixed_fraction.py
or from main.py:
    plot_fixed_fraction.make_plots(all_data)
    plot_fixed_fraction.make_plots(all_data, score='recall', metric='client_storage_mb')
"""

import math
import os

import matplotlib.pyplot as plt
import matplotlib.colors as mc
import matplotlib.ticker as ticker
import matplotlib.transforms as mtransforms
from matplotlib.legend import Legend
from matplotlib.offsetbox import AnnotationBbox
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.transforms import Bbox

import fixed_sweep
import frozen_values as fv
import globals as g
import load_results
import plot_dataset_costs as pdc
import plot_utils as pu
import working_rebuttal as wr

# ======================================================================
# CONFIG
# ======================================================================

SCORE = os.environ.get('SCORE', 'recall')            # 'mrr' (fixed MRR@10 %) or 'recall' (fixed Recall@10 %)
METRIC = os.environ.get('METRIC', 'wan_time')     # the one cost reported AND minimised: 'wan_time', 'lan_time',
                                                  # 'comm_kb', 'client_storage_mb', ... (any run key, lower = better)
# FRACTIONS = [0.20, 0.30, 0.80, 0.90] # Best for client storage without being too cherry-picked...
FRACTIONS = [0.50, 0.75, 0.90, 0.95]
REFERENCE = 'Dense'                               # baselines.json key: 'Dense' (exact dense), 'BM25', 'HybridRRF'
DATASETS = ['msmarco', 'scifact', 'fever', 'nq', 'msmarco-v2-25m', 'msmarco-v2-50m', 'msmarco-v2']
METHODS = ['bins', 'tree', 'pacmann', 'tiptoe', 'coeus']   # bar order, left to right
SHOW_TIPTOE = False            # False: Tiptoe left out of the figures, legend and terminal tables
SHOW_COEUS = False             # False: Coeus left out the same way
RULE = 'at_least'             # 'at_least': every config scoring >= T counts (lowest METRIC wins);
                              # 'match': only configs scoring within T +/- TOL (like plot_fixed_mrr.py)
TOL = fv.TOL                  # RULE = 'match' only: window on the raw score, T +/- TOL ...
TOL_FALLBACK = fv.TOL_FALLBACK   # ... or, only for a method with nothing there, T +/- this (None = off)

# stats printed for every pick (and the order); missing keys print n/a
STATS = ['mrr', 'recall', 'wan_time', 'lan_time', 'comm_kb', 'client_storage_mb']
STAT_HEAD = {'mrr': 'MRR@10', 'recall': 'Recall@10', 'wan_time': 'WAN (s)', 'lan_time': 'LAN (s)',
             'comm_kb': 'Comm (KB)', 'client_storage_mb': 'Storage (GB)'}

# ---- plot: layout. One figure (PDF) per group, its datasets side by side on one line, sharing a suptitle,
# x label and legend -> figures/fixed_fraction_<score>_<metric>_<d1>_<d2>....pdf; None = one PDF per dataset
FIGURE_GROUPS = [['msmarco', 'scifact', 'fever', 'nq'], ['msmarco-v2-25m', 'msmarco-v2-50m', 'msmarco-v2']]
PANEL_SIZE = (g.FIG_SIZE[0], g.FIG_SIZE[1])   # (width, height) in inches of each panel's PLOT AREA
                             # (inside the spines); tick labels, axis labels, titles and the legend go around it
                             # and the saved PDF grows to fit them (as plot_fixed_dbsize_bars.py)
PANEL_IS_PLOT_AREA = True    # False: PANEL_SIZE x the number of panels is the whole figure (labels squeezed in)
WSPACE = 0.02                 # space between panels (constrained layout, figure fraction)
Y_LABEL_EVERY_COL = False     # False: the y label only on the left panel of each figure
X_LABEL_SHARED = True         # True: one x label centred under each figure; False: one under every panel
SUPTITLE = '{metric} at Fixed Fractions of {ref} {score}'   # {metric}, {score}, {ref}; None for none
SUPTITLE_ON = ['msmarco']     # only on the figure(s) holding one of these datasets (the top one); None = every figure
SUPTITLE_SIZE = g.SUP_TITLE_SIZE

# ---- plot: bars, gaps
Y_LOG = {'wan_time': False, 'lan_time': True, 'comm_kb': True, 'client_storage_mb': False}   # missing key = linear
BAR_GAP = 0.1                # gap between two bars of a group, as a fraction of one bar's width
GROUP_GAP = 1.2               # gap between two percentage groups, in bar widths
DROP_ABSENT = True            # leave out a method with no config at any percentage on that dataset
COMPACT = False               # True: a method missing at one percentage leaves no hole (bars close up)

# ---- plot: bar look
FILL_ALPHA = 0.92             # bar fill opacity (1 = solid)
EDGE = 'darker'               # bar outline: 'darker' (the fill, darkened), 'white', a colour, or None
EDGE_DARKEN = 0.7             # with EDGE = 'darker': 1 = the fill colour, 0 = black
EDGE_WIDTH = 0.5
HATCHES = None                # e.g. {'bins': '', 'tree': '//', 'pacmann': '\\\\', 'tiptoe': '..', 'coeus': 'xx'}
                              # (for greyscale printing); None = no hatching
WIN_EDGE = 1.2                # black outline of the best bar at each percentage (0 = no highlight)
WIN_EDGE_COLOR = 'black'
WIN_MARKER = None             # also a small marker over the best bar, e.g. 'v' or '*' (Coeus is black, so its
WIN_MARKER_SIZE = 3.5         # outline alone doesn't show); None = outline only
SHOW_VALUES = False           # the value over each bar
VALUE_SIZE = 6

# ---- plot: axes
Y_TICKS = 5                   # exactly this many y ticks: the bottom one on the x axis, the top one on the top edge
Y_TOP = 'tight'               # linear axes: 'tight' = the top just over the tallest bar (Y_TOP_GAP), with tick values
                              # rounded to Y_STEP_SIG significant figures; 'nice' = round steps (NICE_STEPS)
Y_TOP_GAP = 0.02              # 'tight': at least this fraction of the tallest bar between it and the top gridline
Y_STEP_SIG = 2                # 'tight': significant figures of the tick step (2: 0.58s steps -> 0, 0.58, 1.16, 1.74)
Y_HEADROOM = 1.05             # 'nice': the top tick is at least this x the tallest bar
Y_LOG_PAD = 1.3               # log axes: the bottom tick <= lowest bar / this, the top tick >= tallest bar x this
NICE_STEPS = (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8)   # linear tick steps are one of these x 10^k
Y_LABEL = {'wan_time': 'WAN Latency', 'lan_time': 'LAN Latency', 'comm_kb': 'Data Sent',
           'client_storage_mb': 'Client Storage'}   # tick labels carry the unit; missing key = globals label
Y_LABEL_LOG_SUFFIX = ' (log)'
TICK_DP = 1                   # decimal places in the y tick labels (the label only: 0.58 shows as 0.6)
TIME_UNIT = 's'               # 's': time ticks always in seconds (0.6s, 1.2s); None = auto units (600ms, 1.2s)
X_TICK = '{pct}%'             # {pct}, {t} = the target score, e.g. '{pct}%\n({t:.2f})'
X_LABEL = '% of {ref} {score}'   # {score}, {ref}, {value} = the reference score; None for none
REF_NAME = {'Dense': 'Exact Dense', 'BM25': 'BM25', 'HybridRRF': 'Fused Hybrid'}
TITLE = '{dataset}'           # None for none
TITLE_SIZE = g.FONT_SIZE + 2
LABEL_SIZE = g.FONT_SIZE
X_LABEL_SIZE = g.FONT_SIZE + 2   # the x label (shared or per panel)
TICK_SIZE = g.TICK_SIZE
SHOW_ARROWS = True
GRID_STYLE = dict(color='#D9D9D9', linewidth=0.5, linestyle=(0, (3, 2)))   # y gridlines only; None = no grid
SPINE_COLOR = '#444444'
SPINE_WIDTH = 0.6

# ---- legend: as elsewhere (g.METHOD_LEGEND_ROWS: Bin and Tree on the first line, the baselines under them)
LEGEND = True
LEGEND_ON = ['msmarco-v2']    # only under the figure(s) holding one of these datasets (the bottom one); None = every
                              # figure. Its entries are the methods drawn in ANY figure, so one legend covers both
LEGEND_ROWS = None            # None = g.METHOD_LEGEND_ROWS
LEGEND_STYLE = g.LEGEND_STYLE   # on top of g.METHOD_LEGEND_STYLE
LEGEND_LINE_GAP = g.METHOD_LEGEND_LINE_GAP   # points between legend lines / under the axes
SAVE_PAD = 0.03               # inches of white space round everything drawn (the saved PDF grows to fit any label
                              # or legend that sticks out of FIG_SIZE, instead of cutting it off)
FIG_NAME = 'fixed_fraction_{score}_{metric}_{datasets}'   # {datasets} = the group's names joined by _

PRINT_DETAILS = True
PRINT_LATEX = True
WRITE_FILES = g.WRITE_TEXT_FILES   # also figures/fixed_fraction_<score>_<metric>.md

SCORE_LABEL = {'mrr': 'MRR@10', 'recall': 'Recall@10'}
REF_KEY = {'mrr': 'MRR@10', 'recall': 'Recall@10'}


# ======================================================================
# PICKS
# ======================================================================

def methods_shown():
    """METHODS minus the baselines switched off (SHOW_TIPTOE / SHOW_COEUS)"""
    off = {m for m, on in (('tiptoe', SHOW_TIPTOE), ('coeus', SHOW_COEUS)) if not on}
    return [m for m in METHODS if m not in off]


def reference(d, score):
    """the REFERENCE score on d (what plot_best_mrr draws as a dotted line), or None"""
    v = (wr.nonprivate(d) or {}).get(REFERENCE)
    if not isinstance(v, dict):
        return None
    return v.get(REF_KEY[score], v.get('MRR' if score == 'mrr' else 'Recall'))


def pick(runs, t, score, metric):
    """(pick or None, the runs that qualify, how they qualified: '>=' or the +/- window used)"""
    runs = [r for r in runs if pu.is_number(r.get(metric)) and pu.is_number(r.get(score))]
    if RULE == 'at_least':
        cands, w = [r for r in runs if r[score] >= t - 1e-9], '>='
    elif RULE == 'match':
        cands, w = fv.matching(runs, t, score, tol=TOL, fallback=TOL_FALLBACK)
        w = f'±{w}'
    else:
        raise ValueError(f"RULE must be 'at_least' or 'match', not {RULE!r}")
    if not cands:
        return None, [], None
    return min(cands, key=lambda r: (r[metric], -r[score])), cands, w


def compute(R, d, score, metric):
    """{'ref': value, 'rows': [(f, t, {method: (pick, cands, window)})]} or None without a reference"""
    ref = reference(d, score)
    if not pu.is_number(ref):
        return None
    rows = []
    for f in FRACTIONS:
        t = f * ref
        rows.append((f, t, {m: pick(R.get(m, d), t, score, metric) for m in methods_shown()}))
    return dict(ref=ref, rows=rows)


def winner(picks, metric):
    have = [(p[metric], m) for m, (p, _, _) in picks.items() if p is not None]
    return min(have)[1] if have else None


# ======================================================================
# FORMATTING
# ======================================================================

def fmt(key, v):
    if not pu.is_number(v):
        return 'n/a'
    if key in ('mrr', 'recall'):
        return f'{v:.4f}'
    if key in ('client_storage_mb', 'db_size_mb'):
        return f'{v / wr.MB_PER_GB:.2f}'
    if key.startswith('comm'):
        return f'{v:,.1f}'
    if key.endswith('_time'):
        return wr.f_s(v)
    return f'{v:.4g}'


def metric_head(metric):
    return STAT_HEAD.get(metric, g.label(metric))


# ======================================================================
# PLOT
# ======================================================================

def _darker(color, f=None):
    r, gr, b = mc.to_rgb(color)
    f = EDGE_DARKEN if f is None else f
    return (r * f, gr * f, b * f)


def _edge(color):
    if EDGE is None:
        return 'none'
    return _darker(color) if EDGE == 'darker' else EDGE


def _num(v):
    """TICK_DP decimal places (0.58 -> 0.6, 1.74 -> 1.7, 2 -> 2.0); a value that would round to 0 keeps 1
    significant figure instead (0.04 stays 0.04)"""
    if abs(v) < 0.5 * 10 ** -TICK_DP:
        return f'{float(f"{v:.1g}"):g}'
    return f'{v:.{TICK_DP}f}'


def _formatter(metric):
    """tick labels with their unit (0.6s, 1.5GB); 3 significant figures so 'tight' ticks like 1.74s print exactly"""
    if metric.endswith('_time') and TIME_UNIT == 's':
        return ticker.FuncFormatter(lambda v, _p=None: '0' if not v else f'{_num(v)}s')
    kind = ('seconds', 's') if metric.endswith('_time') else \
        ('bytes', 'MB') if metric.endswith('_mb') else ('bytes', 'KB') if metric.startswith('comm') else None
    if kind is None:
        return ticker.FuncFormatter(lambda v, _p=None: '0' if not v else _num(v))
    units = pdc.UNITS[kind[0]]
    scale = dict(units)[kind[1]]

    def label(v, _p=None):
        if not v:
            return '0'
        raw, name, size = abs(v) * scale, units[0][0], units[0][1]
        for cand, cand_size in units:
            if raw >= cand_size * 0.9999:
                name, size = cand, cand_size
        return f'{_num(v * scale / size)}{name}'
    return ticker.FuncFormatter(label)


def _nice_step(x):
    """the smallest NICE_STEPS x 10^k that is >= x"""
    k = math.floor(math.log10(x))
    for base in (10.0 ** k, 10.0 ** (k + 1)):
        for m in NICE_STEPS:
            if m * base >= x * (1 - 1e-9):
                return m * base
    return 10.0 ** (k + 1)


def _unit(metric, top):
    """the size of the unit the tick labels will show for values up to `top` (so a 1.5GB step stays 1.5GB)"""
    if metric in ('client_storage_mb', 'db_size_mb') or metric.startswith('comm'):
        base = 1024 ** (2 if metric.endswith('_mb') else 1)
        u = 1
        while top * base >= u * 1024 * 0.9999 and u < 1024 ** 4:
            u *= 1024
        return u / base
    return 1   # seconds: ms / s are 1000-based, so a decimal step already reads well


def y_ticks(vals, log, metric=''):
    """exactly Y_TICKS ticks; the first is the bottom of the axis, the last its top"""
    n = max(Y_TICKS, 2)
    if log:
        lo = pdc.round_sig(min(vals) / Y_LOG_PAD, up=False)
        hi = pdc.round_sig(max(vals) * Y_LOG_PAD, up=True)
        r = (hi / lo) ** (1 / (n - 1))
        return [lo * r ** i for i in range(n)]
    if Y_TOP == 'tight':
        top = max(vals) * (1 + Y_TOP_GAP)
        u = _unit(metric, top)
        step = _round_up(top / (n - 1) / u, Y_STEP_SIG) * u
    else:
        u = _unit(metric, max(vals) * Y_HEADROOM)
        step = _nice_step(max(vals) * Y_HEADROOM / (n - 1) / u) * u
    return [step * i for i in range(n)]


def _round_up(x, sig):
    """x rounded UP to sig significant figures (0.5781 -> 0.58 at 2)"""
    e = 10.0 ** (math.floor(math.log10(x)) - (sig - 1))
    return math.ceil(x / e - 1e-9) * e


def positions(res):
    """{(row index, method): x} and the group centres. Bars are 1 unit wide, BAR_GAP apart, groups GROUP_GAP apart."""
    methods = [m for m in methods_shown() if not DROP_ABSENT or any(picks[m][0] is not None for _, _, picks in res['rows'])]
    xs, centres, x0 = {}, [], 0.0
    for i, (_, _, picks) in enumerate(res['rows']):
        here = [m for m in methods if picks[m][0] is not None] if COMPACT else methods
        width = len(here) + BAR_GAP * max(len(here) - 1, 0)
        for j, m in enumerate(here):
            xs[(i, m)] = x0 + j * (1 + BAR_GAP) + 0.5
        centres.append(x0 + width / 2)
        x0 += width + GROUP_GAP
    return xs, centres, methods


def add_legend(fig, present):
    style = {**g.LEGEND_STYLE, **g.METHOD_LEGEND_STYLE, **LEGEND_STYLE}
    gap = LEGEND_LINE_GAP / 72 / fig.get_figheight()
    fig.draw_without_rendering()
    top = fig.get_tightbbox().y0 / fig.get_figheight()
    for row in LEGEND_ROWS or g.METHOD_LEGEND_ROWS:
        ms = [m for m in row if m in present]
        if not ms:
            continue
        handles = [Patch(facecolor=mc.to_rgba(g.METHOD_COLORS[m], FILL_ALPHA), edgecolor=_edge(g.METHOD_COLORS[m]),
                         linewidth=EDGE_WIDTH, hatch=(HATCHES or {}).get(m),
                         label=g.METHOD_LEGEND_LABELS.get(m, g.METHOD_LABELS.get(m, m))) for m in ms]
        leg = fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, top - gap), ncol=len(handles),
                         **style)
        fig.draw_without_rendering()
        top = leg.get_window_extent().transformed(fig.transFigure.inverted()).y0


def draw_panel(fig, ax, d, res, score, metric, y_label=True, x_label=True):
    """one dataset's bars on ax; returns the methods drawn"""
    xs, centres, methods = positions(res)
    vals = [p[metric] for _, _, picks in res['rows'] for p, _, _ in picks.values() if p is not None]
    log = Y_LOG.get(metric, False)
    if log:
        ax.set_yscale('log')
    ticks = y_ticks(vals, log, metric) if vals else [0, 1]
    bottom = ticks[0]
    present = set()
    for i, (f, t, picks) in enumerate(res['rows']):
        best = winner(picks, metric)
        for m in methods:
            p = picks[m][0]
            if p is None:
                continue   # nothing drawn where a method has no config at this percentage
            present.add(m)
            c = g.METHOD_COLORS.get(m, 'grey')
            won = m == best and WIN_EDGE
            ax.bar(xs[(i, m)], p[metric] - bottom, width=1, bottom=bottom, color=mc.to_rgba(c, FILL_ALPHA),
                   edgecolor=WIN_EDGE_COLOR if won else _edge(c), linewidth=WIN_EDGE if won else EDGE_WIDTH,
                   hatch=(HATCHES or {}).get(m), zorder=4 if won else 3)
            if won and WIN_MARKER:
                ax.plot(xs[(i, m)], p[metric], marker=WIN_MARKER, color='black', markersize=WIN_MARKER_SIZE,
                        linestyle='none', zorder=5, clip_on=False,
                        transform=ax.transData + mtransforms.ScaledTranslation(0, 3.5 / 72, fig.dpi_scale_trans))
            if SHOW_VALUES:
                ax.text(xs[(i, m)], p[metric], fmt(metric, p[metric]), ha='center', va='bottom', fontsize=VALUE_SIZE,
                        rotation=90)
    # y: exactly Y_TICKS ticks, the axis running from the first to the last
    ax.set_ylim(ticks[0], ticks[-1])
    ax.yaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.yaxis.set_major_formatter(_formatter(metric))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    # x: one label per percentage, no tick marks
    ax.set_xticks(centres)
    ax.set_xticklabels([X_TICK.format(pct=round(f * 100), t=t) for f, t, _ in res['rows']])
    right = max(xs.values()) + 0.5 if xs else 1
    ax.set_xlim(-GROUP_GAP / 2, right + GROUP_GAP / 2)
    ax.tick_params(axis='x', length=0, labelsize=TICK_SIZE, pad=3)
    ax.tick_params(axis='y', labelsize=TICK_SIZE, length=2.5, width=SPINE_WIDTH, color=SPINE_COLOR, direction='out')
    ax.grid(False)
    if GRID_STYLE:
        ax.yaxis.grid(True, **GRID_STYLE)
    ax.set_axisbelow(True)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(SPINE_COLOR)
        ax.spines[side].set_linewidth(SPINE_WIDTH)
    if X_LABEL and x_label:
        ax.set_xlabel(x_label_text(score, res['ref']), fontsize=X_LABEL_SIZE)
    if y_label:
        text = ax.set_ylabel(Y_LABEL.get(metric, g.label(metric)) + (Y_LABEL_LOG_SUFFIX if log else ''),
                             fontsize=LABEL_SIZE)
        if SHOW_ARROWS:
            g.add_arrow(text, metric, 'y')
    if TITLE:
        ax.set_title(TITLE.format(dataset=g.DATASET_LABELS.get(d, d)), fontsize=TITLE_SIZE)
    return present


def x_label_text(score, ref_value=None):
    return X_LABEL.format(score=SCORE_LABEL[score], ref=REF_NAME.get(REFERENCE, REFERENCE), value=ref_value)


def figure(group, results, score, metric, legend_methods):
    """one PDF: the group's datasets side by side, one suptitle / x label / legend"""
    group = [d for d in group if d in results]
    n = len(group)
    # with PANEL_IS_PLOT_AREA start roomy (fit_plot_area shrinks it): a figure too small for the titles and labels
    # makes the constrained layout give up, and the plot area can't be measured
    extra = (1.0, 2.0) if PANEL_IS_PLOT_AREA else (0, 0)
    fig, axes = plt.subplots(1, n, figsize=((PANEL_SIZE[0] + extra[0]) * n, PANEL_SIZE[1] + extra[1]), squeeze=False,
                             layout='constrained')
    fig.get_layout_engine().set(wspace=WSPACE)
    for i, (ax, d) in enumerate(zip(axes[0], group)):
        draw_panel(fig, ax, d, results[d], score, metric, y_label=Y_LABEL_EVERY_COL or i == 0,
                   x_label=not X_LABEL_SHARED)
    if X_LABEL and X_LABEL_SHARED:
        fig.supxlabel(x_label_text(score), fontsize=X_LABEL_SIZE)
    if SUPTITLE and (SUPTITLE_ON is None or set(SUPTITLE_ON) & set(group)):
        fig.suptitle(SUPTITLE.format(metric=Y_LABEL.get(metric, g.label(metric)), score=SCORE_LABEL[score],
                                     ref=REF_NAME.get(REFERENCE, REFERENCE)), fontsize=SUPTITLE_SIZE)
    if PANEL_IS_PLOT_AREA:   # before the legend: it is placed under whatever the layout ends up as
        fixed_sweep.fit_plot_area(fig, list(axes[0]), PANEL_SIZE)
    if LEGEND and (LEGEND_ON is None or set(LEGEND_ON) & set(group)):
        add_legend(fig, legend_methods)
    return save(fig, FIG_NAME.format(score=score, metric=metric, datasets='_'.join(group)))




def save(fig, name):
    """savefig with a bounding box round EVERY text and legend plus SAVE_PAD. bbox_inches='tight' alone can cut
    a long x label: matplotlib squeezes an axis label to the axis width when it measures the figure."""
    os.makedirs(g.FIGURE_DIR, exist_ok=True)
    path = os.path.join(g.FIGURE_DIR, name + '.pdf')
    fig.draw_without_rendering()
    r = fig.canvas.get_renderer()
    to_in = fig.dpi_scale_trans.inverted()
    boxes = [fig.get_tightbbox(r)]
    for a in fig.findobj(lambda a: isinstance(a, (Text, Legend, AnnotationBbox)) and a.get_visible()):
        if isinstance(a, Text) and not a.get_text():
            continue
        bb = a.get_window_extent(r)
        if bb.width > 0 and bb.height > 0:
            boxes.append(bb.transformed(to_in))
    fig.savefig(path, bbox_inches=Bbox.union(boxes).padded(SAVE_PAD))
    plt.close(fig)
    pu.log.info('saved %s', path)
    return path


# ======================================================================
# TERMINAL
# ======================================================================

def details(d, res, score, metric):
    ds = g.DATASET_LABELS.get(d, d)
    out = [f'### {ds}: lowest {metric_head(metric)} at fixed {SCORE_LABEL[score]} '
           f'(% of {REFERENCE} = {res["ref"]:.4f}; '
           + ('every config scoring >= T)' if RULE == 'at_least' else f'match T ± {TOL}, fallback ± {TOL_FALLBACK})'), '']
    head = ['Target', 'Method'] + [STAT_HEAD.get(k, k) for k in STATS] + ['# qualify', 'rule', 'config']
    rows = []
    for f, t, picks in res['rows']:
        best = winner(picks, metric)
        for m in methods_shown():
            p, cands, w = picks[m]
            name = g.METHOD_LABELS.get(m, m) + (' *' if m == best else '')
            tgt = f'{round(f * 100)}% ({t:.3f})'
            if p is None:
                rows.append([tgt, name] + ['n/a'] * len(STATS) + ['0', '', ''])
            else:
                rows.append([tgt, name] + [fmt(k, p.get(k)) for k in STATS]
                            + [str(len(cands)), w, f"`{p['config']}`"])
    out += wr.md(head, rows)
    out += ['', f'* = lowest {metric_head(metric)} at that target. Folders:']
    for f, t, picks in res['rows']:
        for m in methods_shown():
            p = picks[m][0]
            if p is not None:
                out.append(f'- {round(f * 100)}% {m:<8} {p.get("folder", "")}')
    return out + ['']


def latex(d, res, score, metric):
    ds = g.DATASET_LABELS.get(d, d)
    cols = 'l' + 'r' * len(res['rows'])
    head = ' & '.join(['Method'] + [f'{round(f * 100)}\\% ({t:.2f})' for f, t, _ in res['rows']])
    out = [f'% {ds}: {metric_head(metric)} at fixed {SCORE_LABEL[score]} as % of {REFERENCE} ({res["ref"]:.4f})',
           f'\\begin{{tabular}}{{{cols}}}', '\\toprule', head + ' \\\\', '\\midrule']
    wins = [winner(picks, metric) for _, _, picks in res['rows']]
    for m in methods_shown():
        cells = []
        for (f, t, picks), best in zip(res['rows'], wins):
            p = picks[m][0]
            v = fmt(metric, p[metric]) if p is not None else '--'
            cells.append(f'\\textbf{{{v}}}' if p is not None and m == best else v)
        out.append(' & '.join([g.METHOD_LABELS.get(m, m)] + cells) + ' \\\\')
    return out + ['\\bottomrule', '\\end{tabular}', '']


# ======================================================================
# MAIN
# ======================================================================

def make_plots(nested_data, score=None, metric=None, datasets=None):
    score, metric = score or SCORE, metric or METRIC
    assert score in SCORE_LABEL, f"score must be 'mrr' or 'recall', not {score!r}"
    R = wr.runs_from(nested_data)   # own copy: Tiptoe token in WAN, Tiptoe/Coeus storage, k = K_MAIN, MIN_MRR
    datasets = list(datasets or DATASETS)
    results, text = {}, []
    for d in datasets:
        res = compute(R, d, score, metric)
        if res is None:
            pu.log.warning('no %s %s reference for %s, skipped', REFERENCE, score, d)
            continue
        results[d] = res
        if PRINT_DETAILS:
            text += details(d, res, score, metric)
        if PRINT_LATEX:
            text += latex(d, res, score, metric)
    # every method drawn anywhere, so the one legend (LEGEND_ON) covers the other figure(s) too
    drawn = {m for res in results.values() for _, _, picks in res['rows'] for m, (p, _, _) in picks.items()
             if p is not None}
    groups = [[d for d in gr if d in datasets] for gr in FIGURE_GROUPS] if FIGURE_GROUPS else [[d] for d in datasets]
    groups += [[d] for d in datasets if not any(d in gr for gr in groups)]   # a dataset in no group: its own PDF
    paths = [figure(gr, results, score, metric, drawn) for gr in groups if any(d in results for d in gr)]
    text = '\n'.join(text)
    print('\n' + text)
    if WRITE_FILES:
        path = os.path.join(g.FIGURE_DIR, f'fixed_fraction_{score}_{metric}.md')
        with open(path, 'w') as fh:
            fh.write(text + '\n')
        pu.log.info('saved %s', path)
    return paths


if __name__ == '__main__':
    g.setup_logging()
    g.setup_style()
    make_plots(load_results.load_results(g.RESULTS_DIR, only_grid=False))   # every run, not only the current grid
