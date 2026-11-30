"""
Bar charts of the fixed-value comparisons, the same numbers as the tables in figures/rebuttal_final.md
(rebuttal_final.py does the selection; this file only draws it):

    figures/fixed_mrr_bin.pdf        WAN per dataset at MRR@10 = 0.10 (PILLAR-Bin, PACMANN, Tiptoe, Coeus)
    figures/fixed_mrr_tree.pdf       WAN per dataset at MRR@10 = 0.15 (PILLAR-Tree, PACMANN, Tiptoe, Coeus)
    figures/scale.pdf                WAN and client storage per corpus size at MRR@10 = 0.05
    figures/fixed_storage_<S>gb.pdf  WAN and MRR@10 of PILLAR-Bin and PACMANN at client storage S (one per S)

Targets, methods and datasets are rebuttal_final.FIXED_MRR / STORAGE_*; FIXED_MRR_FIGS says which get a figure
(add 'fixed_mrr_hybrid' for the Tiptoe+Coeus table, left out by default). Bars are grouped by dataset, a bar per
method; the y axis is the cost compared, with the better-direction arrow. A method with no config at the target
(within working_rebuttal.TOL) or no runs gets an 'n/a' instead of a bar. Every value drawn is printed.
"""

import math

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import globals as g
import load_results
import plot_utils as pu
import frozen_values as fv
import working_rebuttal as wr

FIXED_MRR_FIGS = ['fixed_mrr_bin', 'fixed_mrr_tree', 'scale']   # + 'fixed_mrr_hybrid'
STORAGE_FIGS = True            # one figure per STORAGE_BUDGETS_GB
STORAGE_PANELS = ['wan_time', 'mrr']

PANEL_SIZE = (3.4, 2.2)        # one panel, inches
GROUP_WIDTH = 0.8              # share of a dataset slot filled by its bars
EDGE_DARKEN = 0.6
LOG = {'wan_time': True}       # log y per key (Coeus is ~100x slower than PILLAR-Bin); others plain
YLIM = {}                      # key -> (lo, hi) in the unit shown (GB for client storage), else fitted
SHOW_VALUES = True
VALUE_SIZE = 7
NA_TEXT = 'n/a'
SCALE = {'client_storage_mb': (1 / 1024, 'Client Storage (GB)')}   # key -> (factor, axis label)
TITLE = {'fixed_mrr': 'MRR@10 = {target:.2f}', 'storage': 'Client storage {s:g} GB'}
TITLE_SIZE = 12
LABEL_SIZE = 11
TICK_SIZE = 9
XTICK_SIZE = 9
LEGEND = True
PRINT_VALUES = True


# ======================================================================
# THE TABLES BEHIND THE BARS (were rebuttal_final.py's fixed_mrr / fixed_storage)
# ======================================================================

MAIN4 = ['msmarco', 'scifact', 'fever', 'nq']
SCALE_SIZES = ['msmarco', 'msmarco-v2-25m', 'msmarco-v2-50m', 'msmarco-v2']
# Fixed-MRR@10 tables: one table (and one bar figure) each. 'pick' = what "cheapest" means among the configs
# matching the target (within working_rebuttal.TOL); 'costs' = the columns shown. The Tiptoe+Coeus hybrid ('hybrid')
# appears in ONE table only.
FIXED_MRR = {
    'fixed_mrr_bin':  dict(title='WAN latency at fixed MRR@10', target=0.10, pick='wan_time', costs=['wan_time'],
                           methods=['bins', 'pacmann', 'tiptoe', 'coeus'], datasets=MAIN4),
    'fixed_mrr_tree': dict(title='WAN latency at fixed MRR@10', target=0.15, pick='wan_time', costs=['wan_time'],
                           methods=['tree', 'pacmann', 'tiptoe', 'coeus'], datasets=MAIN4),
    'fixed_mrr_hybrid': dict(title='WAN latency at fixed MRR@10, with the Tiptoe+Coeus hybrid', target=0.17,
                             pick='wan_time', costs=['wan_time'],
                             methods=['tiptoe', 'coeus', 'hybrid', 'bins', 'tree'],
                             datasets=['scifact', 'nq', 'fever', 'msmarco']),
    'scale': dict(title='Cost vs corpus size at fixed MRR@10 (lowest client storage)', target=0.05,
                  pick='client_storage_mb', costs=['wan_time', 'client_storage_mb'],
                  methods=['pacmann', 'bins', 'tree'], datasets=SCALE_SIZES),
}
# Fixed client storage (MS MARCO): each method's runs at client storage S, the lowest WAN (rounded down to 2 dp; ties
# to the highest MRR@10). STORAGE_MODE 'window' = S +/- STORAGE_TOL_GB; 'budget' = storage <= S
STORAGE_DATASET = 'msmarco'
STORAGE_METHODS = ['bins', 'pacmann']
STORAGE_BUDGETS_GB = [0.5, 1.0, 1.5]
STORAGE_MODE = 'window'
STORAGE_TOL_GB = 0.1
MB_PER_GB = wr.MB_PER_GB
NO_MATCH_MARK = '—'
COST_HEAD = {'wan_time': 'WAN (s)', 'lan_time': 'LAN (s)', 'comm_kb': 'Comm (KB)',
             'client_storage_mb': 'Storage (GB)'}
FLAG_TEXT = {'': 'matches the target', 'no match': 'no config within TOL of the target', 'pending': 'no runs'}
L, D = wr.L, wr.D


def score(v):
    return fv.r2(v) if pu.is_number(v) else 'n/a'


def cost(v, key):
    if not pu.is_number(v):
        return 'n/a'
    if key == 'client_storage_mb':
        return f'{v / MB_PER_GB:.2f}'
    if key == 'comm_kb':
        return f'{v:,.1f}'
    return wr.f_s(v)


def describe(run):
    """one line about a run for the details"""
    if run is None:
        return 'no run'
    bits = [f"`{run['config']}`", f"MRR@10 {run['mrr']:.4f}", f"Recall@10 {run.get('recall', math.nan):.4f}",
            f"WAN {run.get('wan_time', math.nan):.3f} s"]
    if pu.is_number(run.get('client_storage_mb')):
        bits.append(f"client {run['client_storage_mb']:,.1f} MB")
    bits.append(f"[{run.get('source', 'real')}] {run.get('folder', '')}")
    return ', '.join(bits)


class Result:
    """one table: clean lines, detail lines, and the data the figures read"""

    def __init__(self, key, title):
        self.key, self.title, self.clean, self.details, self.data = key, title, [], [], {}


def fixed_mrr(R, key, spec=None):
    spec = spec or FIXED_MRR[key]
    t, ms, ds, costs = spec['target'], spec['methods'], spec['datasets'], spec['costs']
    res = Result(key, f"{spec['title']} = {t:.2f}")
    picks = {(m, d): wr.pick(R.get(m, d), t, cost=spec['pick']) for m in ms for d in ds}

    def cell(m, d, c):
        run, flag = picks[(m, d)]
        if run is None:
            return NO_MATCH_MARK if flag == 'no match' else 'n/a'
        return cost(run.get(c), c)

    head = ['Method'] + [f'{D(d)} {COST_HEAD.get(c, c)}' for d in ds for c in costs]
    rows = [[L(m)] + [cell(m, d, c) for d in ds for c in costs] for m in ms]
    res.clean = wr.md(head, rows)
    if any(f == 'no match' for _, f in picks.values()):
        res.clean += ['', f'{NO_MATCH_MARK} = no configuration with MRR@10 {t:.2f} ± {fv.fallback_for(wr.TOL) or wr.TOL:g}.']
    res.clean += ['', 'n/a = not run.'] if any(f == 'pending' for _, f in picks.values()) else []
    res.details = [f"Rule: MRR@10 within {t:.2f} ± {wr.TOL:g}, else ± {fv.fallback_for(wr.TOL) or wr.TOL:g} "
                   f"(frozen_values.matching), lowest {spec['pick']}."] + \
                  [f"- {D(d)}, {L(m)}: {FLAG_TEXT.get(picks[(m, d)][1], 'matches only within the fallback window')}; "
                   f"{describe(picks[(m, d)][0])}"
                   for d in ds for m in ms]
    res.details += [f'- Tiptoe+Coeus on {D(d)}: {R.hyb_status[d]}' for d in ds if 'hybrid' in ms and d in R.hyb_status]
    res.data = dict(spec, picks=picks)
    return res


def fixed_storage(R, budgets=None, methods=None, dataset=None):
    budgets, methods, d = budgets or STORAGE_BUDGETS_GB, methods or STORAGE_METHODS, dataset or STORAGE_DATASET
    res = Result('fixed_storage', f'Fixed client storage ({D(d)}): lowest WAN at each client storage')
    _, key = pu.STORAGE_PICKS['wan']
    picks = {}
    for b in budgets:
        for m in methods:
            runs = [r for r in R.get(m, d) if pu.is_number(r.get('client_storage_mb'))]
            at = pu.storage_matching(runs, b, STORAGE_TOL_GB, STORAGE_MODE, MB_PER_GB)
            picks[(b, m)] = min(at, key=key) if at else None
    rows = [[f'{b:g} GB', L(m)] + ([cost(picks[(b, m)]['wan_time'], 'wan_time'), score(picks[(b, m)]['mrr'])]
                                    if picks[(b, m)] else ['n/a', 'n/a']) for b in budgets for m in methods]
    res.clean = wr.md(['Client storage', 'Method', 'WAN (s)', 'MRR@10'], rows)
    if any(p is None for p in picks.values()):
        res.clean += ['', 'n/a = no configuration at this storage.']
    rule = 'client storage <= S' if STORAGE_MODE == 'budget' else f'client storage within S +/- {STORAGE_TOL_GB:g} GB'
    res.details = [f'Rule: {rule} (1 GB = {MB_PER_GB} MB), lowest WAN rounded down to 2 dp, ties to the highest '
                   f'MRR@10.'] + [f'- {b:g} GB, {L(m)}: {describe(picks[(b, m)])}' for b in budgets for m in methods]
    res.data = dict(budgets=budgets, methods=methods, dataset=d, picks=picks, mode=STORAGE_MODE, tol=STORAGE_TOL_GB)
    return res


def _darker(color):
    r, gr, b = mcolors.to_rgb(color)
    return (r * EDGE_DARKEN, gr * EDGE_DARKEN, b * EDGE_DARKEN)


def _fmt(key, v):
    if key in ('mrr', 'recall'):
        return fv.r2(v)
    if key == 'client_storage_mb':
        return f'{v:.2f}'
    return wr.f_s(v)


def bars(ax, groups, methods, value, key):
    """grouped bars: a slot per group, a bar per method; value(method, group) -> number in the unit shown or None"""
    width = GROUP_WIDTH / len(methods)
    drawn = []
    for i, m in enumerate(methods):
        for j, gk in enumerate(groups):
            x = j + (i - (len(methods) - 1) / 2) * width
            v = value(m, gk)
            if v is None or not pu.is_number(v):
                drawn.append((x, None))
                continue
            c = g.METHOD_COLORS.get(m, '#777777')
            ax.bar(x, v, width=width * 0.9, color=c, edgecolor=_darker(c), linewidth=0.8,
                   label=g.METHOD_LABELS.get(m, wr.L(m)) if j == 0 else None)
            drawn.append((x, v))
    log = LOG.get(key) and all(v > 0 for _, v in drawn if v is not None)
    if log:
        ax.set_yscale('log')
    if key in YLIM:
        ax.set_ylim(*YLIM[key])
    lo, hi = ax.get_ylim()
    for x, v in drawn:
        if v is None:
            ax.text(x, lo if not log else lo * 1.1, NA_TEXT, ha='center', va='bottom', fontsize=VALUE_SIZE,
                    rotation=90, color='#666666')
        elif SHOW_VALUES:
            ax.text(x, v, _fmt(key, v), ha='center', va='bottom', fontsize=VALUE_SIZE)   # v is in the unit shown
    ax.set_xticks(range(len(groups)))
    ax.tick_params(axis='x', length=0, labelsize=XTICK_SIZE)
    ax.tick_params(axis='y', labelsize=TICK_SIZE)
    if log:
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _p=None: f'{v:g}'))
    ax.grid(False, axis='x')
    label = SCALE[key][1] if key in SCALE else g.label(key, g.K_MAIN)
    text = ax.set_ylabel(label, fontsize=LABEL_SIZE)
    g.add_arrow(text, key, 'y')


def _legend(fig, methods):
    handles = {}
    for ax in fig.axes:
        for h, t in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(t, h)
    labels = [g.METHOD_LABELS.get(m, wr.L(m)) for m in methods if g.METHOD_LABELS.get(m, wr.L(m)) in handles]
    fig.legend([handles[t] for t in labels], labels, loc='upper center', bbox_to_anchor=(0.5, 0.0),
               ncol=len(labels), **g.LEGEND_STYLE)


def fixed_mrr_figure(R, key):
    res = fixed_mrr(R, key)
    d = res.data
    picks, ms, ds, costs = d['picks'], d['methods'], d['datasets'], d['costs']
    fig, axes = plt.subplots(1, len(costs), figsize=(PANEL_SIZE[0] * len(costs), PANEL_SIZE[1]),
                             squeeze=False, layout='constrained')
    for ax, c in zip(axes.flat, costs):
        f = SCALE.get(c, (1,))[0]
        val = lambda m, dd: picks[(m, dd)][0][c] * f if picks[(m, dd)][0] and pu.is_number(picks[(m, dd)][0].get(c)) else None
        bars(ax, ds, ms, val, c)
        ax.set_xticklabels([g.DATASET_LABELS.get(x, x) for x in ds])
    fig.suptitle(TITLE['fixed_mrr'].format(target=d['target']), fontsize=TITLE_SIZE)
    if LEGEND:
        _legend(fig, ms)
    path = pu.save_figure(fig, key)
    if PRINT_VALUES:
        print(f"\n{res.title} (bars of {path})")
        print('\n'.join(res.clean) + '\n')
    return path


def storage_figures(R):
    res = fixed_storage(R)
    d = res.data
    paths = []
    for s in d['budgets']:
        fig, axes = plt.subplots(1, len(STORAGE_PANELS), figsize=(PANEL_SIZE[0] * 0.7 * len(STORAGE_PANELS), PANEL_SIZE[1]),
                                 squeeze=False, layout='constrained')
        for ax, key in zip(axes.flat, STORAGE_PANELS):
            val = lambda m, _g: d['picks'][(s, m)][key] if d['picks'][(s, m)] else None
            bars(ax, [None], d['methods'], val, key)
            ax.set_xticks([])
        fig.suptitle(TITLE['storage'].format(s=s), fontsize=TITLE_SIZE)
        if LEGEND:
            _legend(fig, d['methods'])
        paths.append(pu.save_figure(fig, f'fixed_storage_{s:g}gb'.replace('.', 'p')))
    if PRINT_VALUES:
        print(f'\n{res.title} (bars of {", ".join(paths)})')
        print('\n'.join(res.clean) + '\n')
    return paths


def make_plots(nested_data):
    R = wr.get_runs(nested_data)
    paths = [fixed_mrr_figure(R, key) for key in FIXED_MRR_FIGS]
    if STORAGE_FIGS:
        paths += storage_figures(R)
    return paths


if __name__ == '__main__':
    g.setup_logging()
    g.setup_style()
    make_plots(load_results.load_results())
