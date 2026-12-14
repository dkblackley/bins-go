"""
plot_fixed_dbsize.py as grouped bars: WAN latency per dataset at a fixed fraction of exact dense's score, one group of
bars per dataset (sorted by size: MS MARCO V1 8.8M, MS MARCO v2 25M and 50M), one bar per method
(PILLAR-Bin, PILLAR-Tree, PACMANN), the lowest bar in each group outlined. The groups are evenly spaced, so nothing
suggests the x axis is to scale.

    figures/fixed_dbsize_bars_wan_time.pdf   (one PDF per ROWS entry)

The picks are plot_fixed_dbsize.py's: on each dataset the target is T = FRACTION x the non-private REFERENCE score
(baselines.json); RULE = 'match' (default) counts a config whose raw score is within T +/- TOL (T +/- TOL_FALLBACK only
for a method with nothing there, frozen_values.matching); RULE = 'at_least' counts every config scoring >= T. Of those
the lowest WAN is the method's bar (ties to the higher score). The bar look is plot_fixed_fraction.py's (its tick
formatter, y ticks and save are reused, so its TICK_DP / Y_TOP settings apply here too; Y_TICKS is this file's).

    python plot_fixed_dbsize_bars.py
or from main.py:
    plot_fixed_dbsize_bars.make_plots(all_data)
"""

import os
import sys

import matplotlib.colors as mc
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch

import fixed_sweep
import frozen_values as fv
import globals
import globals as g
import load_results
import plot_fixed_fraction as pff
import plot_utils as pu
import working_rebuttal as wr

# ======================================================================
# CONFIG: WHAT IS PLOTTED
# ======================================================================

K = g.K_MAIN
DATASETS = ['msmarco', 'msmarco-v2-25m', 'msmarco-v2-50m']   # left to right (sorted by size); 'fever' (5.4M) left
                                                             # out: its targets sit at a much higher MRR, so its
                                                             # latencies are above MS MARCO V1's despite fewer docs
METHODS = ['bins', 'tree', 'pacmann']                                # bar order within a group
BINS_FILTER = {}
ROWS = ['wan_time']                  # y key of each figure (one PDF each), e.g. ['wan_time', 'mrr']
NEED = ['mrr', 'recall', 'wan_time']
MIN_MRR = 0.01                       # drop grid-search leftovers whose rounded-down MRR@10 is below this

SCORE = 'mrr'                        # 'recall' (Recall@10) or 'mrr' (MRR@10)
FRACTION = 0.7                       # of the reference's score
REFERENCE = 'Dense'                  # baselines.json key: 'Dense' (exact dense), 'BM25', 'HybridRRF'
RULE = 'match'                       # 'match': score within T +/- TOL (fallback TOL_FALLBACK); 'at_least': score >= T
TOL = fv.TOL
TOL_FALLBACK = fv.TOL_FALLBACK

# ======================================================================
# CONFIG: LOOK (defaults are plot_fixed_fraction.py's)
# ======================================================================

PANEL_SIZE = (g.FIG_SIZE[0]*1.525, g.FIG_SIZE[1]*0.65)   # (width, height) in inches of the plot area alone (inside the
                                              # axes); tick labels, axis labels, title and legend go around it
                                              # and the saved PDF grows to fit them (pff.save)
BAR_GAP = pff.BAR_GAP                # gap between two bars of a group, as a fraction of one bar's width
GROUP_GAP = pff.GROUP_GAP            # gap between two dataset groups, in bar widths
DROP_ABSENT = True                   # leave out a method with no pick on any dataset

FILL_ALPHA = pff.FILL_ALPHA
EDGE = pff.EDGE                      # 'darker', 'white', a colour, or None
EDGE_DARKEN = pff.EDGE_DARKEN
EDGE_WIDTH = pff.EDGE_WIDTH
HATCHES = pff.HATCHES
WIN_EDGE = pff.WIN_EDGE              # black outline of the lowest bar in each group (0 = no highlight)
WIN_EDGE_COLOR = pff.WIN_EDGE_COLOR
SHOW_VALUES = False                  # the value over each bar
VALUE_SIZE = 6

Y_LOG = {'wan_time': False, 'lan_time': True, 'comm_kb': True}   # missing key = linear
Y_LABEL = {'wan_time': 'WAN Latency', 'lan_time': 'LAN Latency', 'mrr': 'MRR@10', 'recall': 'Recall@10'}
Y_LABEL_LOG_SUFFIX = ' (log)'
X_LABEL = 'Corpus Size'            # None for none
X_TICK_LABELS = {'fever': 'FEVER\n(5.4M)', 'msmarco': '8.8M', 'msmarco-v2-25m': '25M',
                 'msmarco-v2-50m': '50M'}   # a dataset not listed: its document count, e.g. '138M'
LABEL_SIZE = g.FONT_SIZE - 1
TICK_SIZE = g.TICK_SIZE - 2
GRID_STYLE = pff.GRID_STYLE          # y gridlines only; None = no grid
SPINE_COLOR = pff.SPINE_COLOR
SPINE_WIDTH = pff.SPINE_WIDTH
SHOW_ARROWS = True
Y_TICKS = 5                          # y ticks, evenly spaced, bottom on the x axis, top on the top edge
                                     # (overrides pff.Y_TICKS for this figure only)

SUPTITLE = 'PPRAG Latency on Larger Corpora'   # may use {ylabel}, {pct}, {ref}, {score}; None for none
# SUPTITLE = None
SUPTITLE_SIZE = g.SUP_TITLE_SIZE - 2
SUPTITLE_PAD = 6                         # gap between the top of the plot area and the title, in points
REF_NAME = {'Dense': 'Exact Dense', 'BM25': 'BM25', 'HybridRRF': 'Fused Hybrid'}
SCORE_LABEL = {'mrr': 'MRR@10', 'recall': 'Recall@10'}

LEGEND = True
LEGEND_ROWS = [[m for r in g.METHOD_LEGEND_ROWS for m in r]]   # every method on one line (None = g.METHOD_LEGEND_ROWS)
LEGEND_SIZE = g.LEGEND_SIZE - 2                 # legend font size, this file only
LEGEND_STYLE = {**globals.LEGEND_STYLE, 'fontsize': LEGEND_SIZE}
LEGEND_LINE_GAP = g.METHOD_LEGEND_LINE_GAP

FIG_NAME = 'fixed_dbsize_bars'
PRINT_TABLE = True
WRITE_FILES = g.WRITE_TEXT_FILES


# ======================================================================
# PICKS (as plot_fixed_dbsize.py)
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


def compute(nested_data):
    """[(dataset, million docs or None, T, {method: (pick or None, cands, window)})]; datasets without a reference
    left out"""
    out = []
    for d in DATASETS:
        ref = reference(d)
        if not pu.is_number(ref):
            pu.log.warning('%s: no %s %s reference for %s, skipped', __name__, REFERENCE, SCORE, d)
            continue
        t = FRACTION * ref
        per_method = fixed_sweep.usable_runs(nested_data, sys.modules[__name__], d, NEED)
        picks = {}
        for m in METHODS:
            cands, w = candidates(per_method.get(m, []), t)
            picks[m] = (pick(cands) if cands else None, cands, w)
        out.append((d, millions(d), t, picks))
    return out


# ======================================================================
# PLOT
# ======================================================================

def _edge(color):
    if EDGE is None:
        return 'none'
    if EDGE == 'darker':
        r, gr, b = mc.to_rgb(color)
        return (r * EDGE_DARKEN, gr * EDGE_DARKEN, b * EDGE_DARKEN)
    return EDGE


def x_tick(d, x):
    return X_TICK_LABELS.get(d) or (f'{x:g}M' if x else g.DATASET_LABELS.get(d, d))


def positions(res):
    """{(group index, method): x}, the group centres and the methods drawn. Bars are 1 unit wide."""
    methods = [m for m in METHODS if not DROP_ABSENT or any(picks[m][0] is not None for *_, picks in res)]
    xs, centres, x0 = {}, [], 0.0
    width = len(methods) + BAR_GAP * max(len(methods) - 1, 0)
    for i in range(len(res)):
        for j, m in enumerate(methods):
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


def figure(res, y_key, name):
    higher = g.METRICS.get(y_key, {}).get('better') == 'higher'
    fig = plt.figure(figsize=PANEL_SIZE)
    ax = fig.add_axes((0, 0, 1, 1))   # the axes are the whole figure, so PANEL_SIZE is the plot area; the rest
                                      # sits outside the figure and pff.save's crop takes it in
    xs, centres, methods = positions(res)
    vals = [p[y_key] for *_, picks in res for p, _, _ in picks.values() if p is not None]
    log = Y_LOG.get(y_key, False)
    if log:
        ax.set_yscale('log')
    saved, pff.Y_TICKS = pff.Y_TICKS, Y_TICKS
    try:
        ticks = pff.y_ticks(vals, log, y_key) if vals else [0, 1]
    finally:
        pff.Y_TICKS = saved
    bottom = ticks[0]
    present = set()
    for i, (d, x, t, picks) in enumerate(res):
        have = [(p[y_key], m) for m, (p, _, _) in picks.items() if p is not None and m in methods]
        best = (max(have) if higher else min(have))[1] if have else None
        for m in methods:
            p = picks[m][0]
            if p is None:
                continue
            present.add(m)
            c = g.METHOD_COLORS.get(m, 'grey')
            won = m == best and WIN_EDGE
            ax.bar(xs[(i, m)], p[y_key] - bottom, width=1, bottom=bottom, color=mc.to_rgba(c, FILL_ALPHA),
                   edgecolor=WIN_EDGE_COLOR if won else _edge(c), linewidth=WIN_EDGE if won else EDGE_WIDTH,
                   hatch=(HATCHES or {}).get(m), zorder=4 if won else 3)
            if SHOW_VALUES:
                ax.text(xs[(i, m)], p[y_key], pff.fmt(y_key, p[y_key]), ha='center', va='bottom',
                        fontsize=VALUE_SIZE, rotation=90)

    ax.set_ylim(ticks[0], ticks[-1])
    ax.yaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.yaxis.set_major_formatter(pff._formatter(y_key))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xticks(centres)
    ax.set_xticklabels([x_tick(d, x) for d, x, _, _ in res])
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

    if X_LABEL:
        ax.set_xlabel(X_LABEL, fontsize=LABEL_SIZE+1)
    ylabel = Y_LABEL.get(y_key, g.label(y_key))
    text = ax.set_ylabel(ylabel + (Y_LABEL_LOG_SUFFIX if log else ''), fontsize=LABEL_SIZE)
    if SHOW_ARROWS:
        g.add_arrow(text, y_key, 'y')
    if SUPTITLE:
        ax.set_title(SUPTITLE.format(ylabel=ylabel, pct=round(FRACTION * 100),   # above the axes: a suptitle
                                     ref=REF_NAME.get(REFERENCE, REFERENCE), score=SCORE_LABEL[SCORE]),   # would
                     fontsize=SUPTITLE_SIZE, pad=SUPTITLE_PAD)                   # sit inside the plot area
    if LEGEND:
        add_legend(fig, present)
    return pff.save(fig, name)


# ======================================================================
# TERMINAL
# ======================================================================

def table(res):
    rule = (f'{SCORE_LABEL[SCORE]} >= T' if RULE == 'at_least'
            else f'{SCORE_LABEL[SCORE]} within T ± {TOL} (fallback ± {TOL_FALLBACK})')
    heads = [f"{x_tick(d, x).replace(chr(10), ' ')} (T={t:.3f})" for d, x, t, _ in res]
    out = [f'### lowest WAN at {round(FRACTION * 100)}% of {REFERENCE} {SCORE_LABEL[SCORE]} ({rule})', '',
           '| Method | ' + ' | '.join(heads) + ' |', '|---|' + '---|' * len(heads)]
    for m in METHODS:
        cells = []
        for *_, picks in res:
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
