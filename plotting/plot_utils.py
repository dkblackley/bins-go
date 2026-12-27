"""
Small helpers shared by the plot files: picking runs, turning them into x/y
lists, the "only improving" filter, the dataset/line-style legend, and saving.
"""

import logging
import math
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

import globals as g

log = logging.getLogger('plot')
_warned = set()


def warn_once(message, *args):
    """Same warning is only printed once per session (the plots reuse the same runs a lot)."""
    text = message % args
    if text not in _warned:
        _warned.add(text)
        log.warning(text)


# ==========================================
# PICKING RUNS
# ==========================================

def get_runs(nested_data, method, dataset, k=None, **fixed):
    """
    Runs for one method/dataset, optionally only those with k == k and with
    every run[key] == value in `fixed`, e.g. get_runs(d, 'bins', 'msmarco', k=10, vec=1, dpb=1500).
    """
    runs = nested_data.get(method, {}).get(dataset, [])
    runs = [r for r in runs
            if (k is None or r['k'] == k)
            and all(r.get(key) == value for key, value in fixed.items())]
    if not runs:
        warn_once("no %s runs on %s with k=%s %s", method, dataset, k, fixed or '(no other filter)')
    return runs


def fixed_bs(nested_data, dataset, k=None):
    """g.BINS_FIXED_BS[dataset], or for a dataset not listed there the bin size with the most dpb values
    (ties: the larger bin size), so the dpb sweeps work on a new dataset without picking one by hand."""
    if dataset in g.BINS_FIXED_BS:
        return g.BINS_FIXED_BS[dataset]
    runs = [r for r in nested_data.get('bins', {}).get(dataset, [])
            if (k is None or r['k'] == k) and not r.get('vec_sweep')]
    counts = {}
    for r in runs:
        counts.setdefault(r['bs'], set()).add(r['dpb'])
    if not counts:
        return None
    bs = max(counts, key=lambda b: (len(counts[b]), b))
    warn_once("bins/%s: not in g.BINS_FIXED_BS, using bs=%d (%d dpb values)", dataset, bs, len(counts[bs]))
    return bs


def bins_sweep(nested_data, dataset, x_key, k, vec=None, bs=None, dpb=None):
    """
    Bins runs where only x_key ('bs' or 'dpb') changes. The other one is
    pinned to `bs`/`dpb` if given, else to g.BINS_FIXED_BS / g.BINS_FIXED_DPB.
    """
    if x_key == 'bs':
        fixed = {'dpb': dpb if dpb is not None else g.BINS_FIXED_DPB}
    else:
        fixed = {'bs': bs if bs is not None else fixed_bs(nested_data, dataset, k)}
    if vec is not None:
        fixed['vec'] = vec
    fixed['vec_sweep'] = False   # the vec0 batch/rounds sweep shares bs/dpb with the grid: not part of these sweeps
    return get_runs(nested_data, 'bins', dataset, k=k, **fixed)


# ==========================================
# RUNS -> X/Y
# ==========================================

def is_number(value):
    return isinstance(value, (int, float)) and not math.isnan(value)


def keep_improving(runs, y_key):
    """
    Runs must already be sorted by x. Keeps a run only if y_key is strictly
    better than every run before it, using METRICS[y_key]['better'], so a
    slower config that does worse is dropped.
    """
    higher = g.METRICS.get(y_key, {}).get('better', 'higher') == 'higher'
    kept, best = [], None
    for run in runs:
        y = run[y_key]
        if best is None or (y > best if higher else y < best):
            kept.append(run)
            best = y
    return kept


def xy(runs, x_key, y_key, only_improving=False, name=''):
    """Sorted x and y lists. Runs missing either value are dropped (and logged)."""
    good = [r for r in runs if is_number(r.get(x_key)) and is_number(r.get(y_key))]
    _timing_error(runs, (x_key, y_key), name)
    if runs and len(good) < len(runs):
        warn_once("%s: %d of %d runs are missing %s or %s (NaN), dropped",
                  name, len(runs) - len(good), len(runs), x_key, y_key)
    good.sort(key=lambda r: r[x_key])
    if only_improving:
        before = len(good)
        good = keep_improving(good, y_key)
        log.debug("%s: kept %d of %d improving runs", name, len(good), before)
    return [r[x_key] for r in good], [r[y_key] for r in good]


def metrics_with_data(runs_by_method, x_key, y_keys, name=''):
    """The y_keys that at least one run in {method: runs} has together with x_key. The simulated runs and the new
    datasets have no faithfulness / answer_relevancy, so a 2x2 grid of them would be half empty panels."""
    kept = [y for y in y_keys
            if any(is_number(r.get(x_key)) and is_number(r.get(y)) for runs in runs_by_method.values() for r in runs)]
    for runs in runs_by_method.values():
        _timing_error(runs, [x_key] + list(y_keys), name)
    if len(kept) < len(y_keys):
        warn_once("%s: no run has %s, panel(s) left out", name, ', '.join(y for y in y_keys if y not in kept))
    return kept


def _timing_error(runs, keys, name):
    """log an error (once per name/key) when a timing key (computation / preprocessing time, which only the real
    runs have: load_results REAL_TIMINGS) is missing for some of these runs"""
    import load_results
    for key in keys:
        if not load_results.is_timing_key(key):
            continue
        missing = [r['folder'] for r in runs if not is_number(r.get(key)) and r.get('method') in g.GRID_METHODS]
        if missing:
            warn_once_error("%s: %s needs the real runs, %d config(s) have none (REAL=1 runs needed), e.g. %s",
                            name, key, len(missing), ', '.join(missing[:3]))


_ERRORED = set()


def warn_once_error(message, *args):
    if (message, args[:2]) not in _ERRORED:
        _ERRORED.add((message, args[:2]))
        log.error(message, *args)


def fit_range(values, pad=0.08):
    """(lo, hi) around `values` with `pad` of the spread either side, for an axis with no range set by hand."""
    values = [v for v in values if is_number(v)]
    if not values:
        return 0.0, 1.0
    lo, hi = min(values), max(values)
    margin = (hi - lo) * pad or abs(hi) * pad or 0.05
    return lo - margin, hi + margin


# ==========================================
# FIGURE HELPERS
# ==========================================

def new_figure(size=g.FIG_SIZE):
    fig, ax = plt.subplots(figsize=size)
    ax.grid(True, which='major')
    ax.minorticks_off()   # log axes otherwise get unlabelled minor ticks
    return fig, ax


# ==========================================
# TICKS (the look of plot_bins_ablation_stacked: short labels, never 10^x)
# ==========================================

def short_number(value, _pos=None):
    """0 -> '0', 50 -> '50', 400 -> '0.4K', 6000 -> '6K', 200000 -> '0.2M', 1e6 -> '1M'.
    Under 1000 the K form would need two decimals ('0.05K'), so those stay plain."""
    if value == 0:
        return '0'
    if abs(value) >= 1e6:
        return f'{value / 1e6:g}M'
    if abs(value) < 1000:
        return f'{value:g}'
    return f'{value / 1e3:g}K'


def plain_number(value, _pos=None):
    """A log tick as a plain decimal ('0.01', '1', '250'), never '10^-2'. Values
    at or above 1000 fall back to short_number, so a byte axis reads '10K'."""
    if abs(value) >= 1000:
        return short_number(value)
    return f'{value:g}'


def log_axis(axis, ticks=None, formatter=short_number):
    """
    Turn one axis (ax.xaxis / ax.yaxis) into a log axis labelled in plain
    numbers. `ticks` fixes the labelled positions; None labels every power of
    10 (numticks is set explicitly because the default skips every other power
    on a short axis). The caller sets the scale with set_xscale / set_yscale.
    """
    if ticks is None:
        axis.set_major_locator(ticker.LogLocator(base=10, numticks=20))
    else:
        axis.set_major_locator(ticker.FixedLocator(list(ticks)))
    axis.set_major_formatter(ticker.FuncFormatter(formatter))
    axis.set_minor_locator(ticker.NullLocator())   # set_?scale turns minor ticks back on


# ==========================================
# LEGENDS AND LABELS UNDER A FIGURE
# ==========================================

def legend_below(fig, handles, gap=-6, ncol=None, style=None):
    """
    One legend centred under everything else in the figure (the look of
    plot_bins_ablation_stacked): all entries on one line unless `ncol` says
    otherwise. `gap` is the space between the figure and the legend in points,
    `style` extra keyword arguments on top of g.LEGEND_STYLE.
    """
    fig.draw_without_rendering()   # lay out the figure so the legend knows where the bottom is
    bottom = fig.get_tightbbox().y0 / fig.get_figheight()
    offset = gap / 72 / fig.get_figheight()   # points -> figure fraction
    return fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, bottom - offset),
                      ncol=ncol or len(handles), **{**g.LEGEND_STYLE, **(style or {})})


def legend_rows(fig, rows, gap=-6, line_gap=0, style=None):
    """
    legend_below with one centred line per entry of `rows` (each a list of
    handles), e.g. the datasets on one line and the line styles under them. One
    legend can't centre a short line, so each line is its own legend, placed
    under the one before. `gap` is the space under the figure and `line_gap`
    the space between two lines, in points; empty rows are skipped.
    """
    style = {**g.LEGEND_STYLE, **(style or {})}
    fig.draw_without_rendering()   # lay out the figure so the legend knows where the bottom is
    top = fig.get_tightbbox().y0 / fig.get_figheight() - gap / 72 / fig.get_figheight()
    legends = []
    for handles in rows:
        if not handles:
            continue
        legend = fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, top),
                            ncol=len(handles), **style)
        legends.append(legend)
        fig.draw_without_rendering()
        top = (legend.get_window_extent().transformed(fig.transFigure.inverted()).y0
               - line_gap / 72 / fig.get_figheight())
    return legends


def row_xlabel(fig, axes, text, gap=4, centre_on=None, **kwargs):
    """
    One x label under a row of panels, `gap` points below the lowest of them
    (its tick labels included), for a grid where every panel in a row shares an
    x axis but the rows do not. It is centred on `axes`, or on `centre_on`
    instead when the row is short and the label should still line up with the
    full grid above it. Returns the Text.
    """
    fig.draw_without_rendering()   # tick labels have to be laid out before they can be measured

    def boxes(of):
        return [ax.get_tightbbox().transformed(fig.transFigure.inverted()) for ax in of]

    across = boxes(axes if centre_on is None else centre_on)
    centre = (min(b.x0 for b in across) + max(b.x1 for b in across)) / 2
    bottom = min(b.y0 for b in boxes(axes)) - gap / 72 / fig.get_figheight()
    return fig.text(centre, bottom, text, ha='center', va='top', **kwargs)


def grid_size(panel, n_cols, n_rows, wspace, hspace):
    """
    figsize for a grid of `panel`-sized (inches) panels with matplotlib's
    wspace/hspace between them. Those are fractions of a panel, and
    subplots_adjust divides a FIXED figure between panels and gaps, so the gaps
    have to be added here or they eat the panels instead.
    """
    return (panel[0] * (n_cols + wspace * (n_cols - 1)),
            panel[1] * (n_rows + hspace * (n_rows - 1)))


def dataset_legend(ax, datasets, styles=(), **position):
    """
    Legend with one coloured entry per dataset plus one black entry per line
    style, for plots where colour = dataset and line style = something else.
    styles: [(label, linestyle), ...]
    """
    handles = [Line2D([], [], color=g.DATASET_COLORS[d], marker=g.DATASET_MARKERS[d],
                      label=g.DATASET_LABELS[d]) for d in datasets]
    handles += [Line2D([], [], color='black', linestyle=ls, label=text) for text, ls in styles]
    return ax.legend(handles=handles, **position, **g.LEGEND_STYLE)


def method_legend(fig):
    """
    The method legend, centred under everything else in the figure, one line
    per entry of g.METHOD_LEGEND_ROWS ('Bin  Tree' then 'PACMANN'). One legend
    can't centre a lone entry, so each line is its own legend, placed under the
    one before. Handles come from any axes that drew a method (by its
    g.METHOD_LABELS label); methods nobody drew are left out.
    """
    drawn = {}
    for ax in fig.axes:
        for handle, text in zip(*ax.get_legend_handles_labels()):
            drawn.setdefault(text, handle)
    style = {**g.LEGEND_STYLE, **g.METHOD_LEGEND_STYLE}
    gap = g.METHOD_LEGEND_LINE_GAP / 72 / fig.get_figheight()   # points -> figure fraction

    fig.draw_without_rendering()   # lay out the figure so each line knows where to go
    top = fig.get_tightbbox().y0 / fig.get_figheight()   # bottom of the axes, labels, ...
    legends = []
    for row in g.METHOD_LEGEND_ROWS:
        methods = [m for m in row if g.METHOD_LABELS[m] in drawn]
        if not methods:
            continue
        legend = fig.legend([drawn[g.METHOD_LABELS[m]] for m in methods],
                            [g.METHOD_LEGEND_LABELS[m] for m in methods],
                            loc='upper center', bbox_to_anchor=(0.5, top - gap),
                            ncol=len(methods), **style)
        legends.append(legend)
        fig.draw_without_rendering()
        top = legend.get_window_extent().transformed(fig.transFigure.inverted()).y0
    return legends


def save_figure(fig, name):
    os.makedirs(g.FIGURE_DIR, exist_ok=True)
    path = os.path.join(g.FIGURE_DIR, name + '.pdf')
    if not any(ax.has_data() for ax in fig.axes):
        log.warning("%s: nothing was plotted, saving an empty figure", name)
    fig.savefig(path)
    plt.close(fig)
    log.info("saved %s", path)
    return path


# ======================================================================
# Shared helpers: per-query lists, qrels, Tiptoe+Coeus merging, baseline loading, bootstrap,
# fixed-score matching, layout constants, and tick formatters.
# ======================================================================

import json
import random
import re
import statistics
from collections import defaultdict

HYB = 'hybrid'
g.METHOD_LABELS.setdefault(HYB, 'Tiptoe+Coeus (RR merge)')
BASE = ['tiptoe', 'coeus']
LIST_FILE = {'returned': 'results.json', 'reranked': 'results_reRank.json'}
SUM_KEYS = ['wan_time', 'lan_time', 'comm_kb', 'client_storage_mb']
NEEDED = defaultdict(set)   # results dir -> folders whose per-query files are missing locally

_QRELS = {}


def qrels(dataset):
    """qid -> set of relevant doc ids (score > 0), the file baselines/common.py uses."""
    if dataset not in _QRELS:
        name = 'qrels.dev.tsv' if dataset == 'msmarco' else 'test.tsv'
        # g.DATASETS_ROOT, then a datasets/ folder next to the results folders
        roots = [g.DATASETS_ROOT]
        for rd in g.RESULTS_DIRS + g.SIMULATED_RESULTS_DIRS:
            roots += [os.path.dirname(os.path.abspath(rd)), os.path.join(os.path.dirname(os.path.abspath(rd)), 'datasets')]
        paths = list(dict.fromkeys(os.path.join(r, dataset, 'qrels', name) for r in roots))
        paths.append(os.path.join(g.TREE_DATA_DIR, f'{dataset}_tree', 'qrels.trec'))
        path = next((p for p in paths if os.path.exists(p)), None)
        rel = defaultdict(set)
        if path is None:
            log.error("no qrels for %s (looked for %s)", dataset, ', '.join(paths))
        else:
            for line in open(path):
                p = line.split()
                if len(p) < 3:
                    continue
                qid, doc, score = (p[0], p[2], p[3]) if len(p) > 3 else (p[0], p[1], p[2])
                if score.lstrip('-').isdigit() and int(score) > 0:
                    rel[qid].add(doc)
            log.info("qrels %s: %s (%d queries)", dataset, path, len(rel))
        _QRELS[dataset] = (rel, path)
    return _QRELS[dataset][0]


def mrr_recall(results, rel):
    """calc_mrr / calc_recall of baselines/common.py: mean over the queries that have qrels."""
    mrr = rec = 0.0
    n = 0
    for qid, ranked in results.items():
        r = rel.get(qid)
        if not r:
            continue
        for i, d in enumerate(ranked):
            if d in r:
                mrr += 1.0 / (i + 1)
                break
        rec += len(set(ranked) & r) / len(r)
        n += 1
    return (mrr / n, rec / n) if n else (math.nan, math.nan)


def rr_at_k(ranked, rel, k=g.K_MAIN):
    for i, d in enumerate(list(dict.fromkeys(ranked))[:k]):
        if d in rel:
            return 1.0 / (i + 1)
    return 0.0


def round_robin(a, b, k):
    out, seen = [], set()
    for i in range(max(len(a), len(b))):
        for lst in (a, b):
            if i < len(lst) and lst[i] not in seen:
                seen.add(lst[i])
                out.append(lst[i])
                if len(out) == k:
                    return out
    return out


_LISTS = {}   # (results_dir, folder, file) -> (key of identical-list group, {qid: [doc, ...]}) or None


def lists(run, which):
    p = os.path.join(run['results_dir'], run['folder'], LIST_FILE[which])
    if p not in _LISTS:
        if not os.path.exists(p):
            NEEDED[run['results_dir']].add(run['folder'])
            _LISTS[p] = None
        else:
            res = json.load(open(p))
            # configs that only change cost (e.g. Tiptoe's hint size) return the same lists: merge them once
            _LISTS[p] = (hash(json.dumps(res, sort_keys=True)), res)
    return _LISTS[p]


def hybrids(by, dataset, which, k):
    """every Tiptoe x Coeus pair (x 2 orders) on this dataset as a run dict, plus the qids used"""
    rel = qrels(dataset)
    ts = [(t, lists(t, which)) for t in by['tiptoe'][dataset]]
    cs = [(c, lists(c, which)) for c in by['coeus'][dataset]]
    ts, cs = [x for x in ts if x[1]], [x for x in cs if x[1]]
    cache, out = {}, []
    for t, (tk, tres) in ts:
        for c, (ck, cres) in cs:
            qids = [q for q in tres if q in cres]
            for order in ('T>C', 'C>T'):
                key = (tk, ck, order)
                if key not in cache:
                    a, b = (tres, cres) if order == 'T>C' else (cres, tres)
                    cache[key] = mrr_recall({q: round_robin(a[q], b[q], k) for q in qids}, rel)
                mrr, rec = cache[key]
                h = {'method': HYB, 'dataset': dataset, 'k': k, 'mrr': mrr, 'recall': rec, 'order': order,
                     'config': f"{order} T:{t['config']} + C:{c['config']}",
                     'folder': f"{t['folder']} + {c['folder']}",
                     'source': 'simulated',   # Tiptoe and Coeus are always simulated
                     'tiptoe': t, 'coeus': c}
                for key2 in SUM_KEYS:
                    x, y = t.get(key2), c.get(key2)
                    h[key2] = x + y if is_number(x) and is_number(y) else math.nan
                out.append(h)
    log.info("%s: %d hybrid candidates from %d Tiptoe x %d Coeus runs with per-query lists (%d distinct merges)",
             dataset, len(out), len(ts), len(cs), len(cache))
    return out


def add_tiptoe_token(nd):
    """WAN / LAN of the per-query token (TiptoeOfflineWANTime / TiptoeOfflineLANTime) added to Tiptoe's runs"""
    n = 0
    for rs in nd.get('tiptoe', {}).values():
        for r in rs:
            if r.get('preproc_included'):   # INCLUDE_PREPROC=1: load_results.include_preproc already added it
                continue
            try:
                meta = json.load(open(os.path.join(r['results_dir'], r['folder'], 'metadata.json')))
                nq = r['num_queries']
                r['wan_time_online'], r['lan_time_online'] = r['wan_time'], r['lan_time']
                r['wan_time'] += float(meta['TiptoeOfflineWANTime']) / nq
                r['lan_time'] += float(meta['TiptoeOfflineLANTime']) / nq
                n += 1
            except (OSError, KeyError, ValueError) as err:
                log.warning("%s: no token time (%s), Tiptoe WAN/LAN left online-only", r['folder'], err)
    log.info("Tiptoe token WAN / LAN added to %d runs", n)


def add_baselines(nd):
    """Load Tiptoe / Coeus runs from g.RESULTS_DIRS if they were not already present in nested_data."""
    import load_results
    dirs = [d for d in g.RESULTS_DIRS if os.path.isdir(d)]
    missing = [m for m in BASE if not any(r['k'] == g.K_MAIN for rs in nd.get(m, {}).values() for r in rs)]
    if not missing or not dirs:
        return
    log.info("no %s runs loaded; reading them from %s", '/'.join(missing), ', '.join(dirs))
    extra = load_results.load_results(dirs, fallback_simulated=False, only_simulated=False, filter_client=False)
    for m in missing:
        nd[m] = extra.get(m, {})
        for rs in nd[m].values():
            for r in rs:
                r['source'] = 'simulated'   # Tiptoe / Coeus runs are always simulated, wherever they are stored
        log.info("%s: %s", m, ', '.join(f'{d} {len(rs)}' for d, rs in sorted(nd[m].items())) or 'none found')


def best(rs, key='recall'):
    rs = [r for r in rs if is_number(r.get(key))]
    return max(rs, key=lambda r: (r[key], -r.get('wan_time', 0))) if rs else None


def run_file(run, name):
    p = os.path.join(run['results_dir'], run['folder'], name)
    if os.path.exists(p):
        return p
    NEEDED[run['results_dir']].add(run['folder'])
    return None


def load_json(p):
    with open(p) as fh:
        return json.load(fh)


def analyzed_queries(dataset='msmarco'):
    """[{'id', 'text', 'terms'}] from the tree's analysed query file (Lucene analyser: stopwords out, stemmed)."""
    for p in (os.path.join(g.TREE_DATA_DIR, f'{dataset}_tree', 'queries.qrels.analyzed.json'),
              os.path.join(g.DATASETS_ROOT, dataset, 'queries.dev.small.analyzed.json')):
        if os.path.exists(p) and os.path.getsize(p) > 10:
            return load_json(p), p
    return None, None


def baselines_json(dataset):
    """the per-dataset baselines.py output <dataset>_k<K>.json in g.BASELINES_DIRS, and its path"""
    for d in g.BASELINES_DIRS:
        p = os.path.join(d, f'{dataset}_k{g.K_MAIN}.json')
        if os.path.exists(p):
            return load_json(p), p
    return None, None


def bootstrap(diffs, n=10000, seed=0):
    rnd = random.Random(seed)
    m = len(diffs)
    means = sorted(sum(diffs[rnd.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return statistics.mean(diffs), means[int(0.025 * n)], means[int(0.975 * n)]


_STOP = set('a an and are as at be but by for if in into is it no not of on or such that the their then there these '
            'they this to was will with'.split())   # Lucene's English stopword list


def make_analyzer():
    try:
        from pyserini.analysis import Analyzer, get_lucene_analyzer
        an = Analyzer(get_lucene_analyzer())
        return an.analyze, 'Lucene (pyserini), same as the query terms'
    except Exception:
        try:
            from nltk.stem import PorterStemmer
            st = PorterStemmer().stem
            note = 'fallback: lowercase + Lucene stopwords + NLTK Porter (close to, not exactly, Lucene\'s)'
        except Exception:
            st = lambda w: w
            note = 'fallback: lowercase + Lucene stopwords, NO stemming (install pyserini or nltk for a closer match)'
        return (lambda text: [st(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]), note


# ----------------------------------------------------------------------
# Fixed-score matching & formatting helpers
# ----------------------------------------------------------------------

DP = 2
TOL = 0.005
TOL_FALLBACK = 0.01
MIN_MRR = 0.01
MB_PER_GB = 1024
DOC_COUNTS_FALLBACK = {
    'msmarco': 8_841_823, 'msmarco-v2-25m': 25_000_000, 'msmarco-v2-50m': 50_000_000,
    'msmarco-v2': 138_364_198, 'scifact': 5_183, 'nq': 2_681_468, 'fever': 5_416_568,
}
BASELINES_JSON = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baselines.json'),
    os.path.join(g.DATASETS_ROOT, 'baselines.json'),
]


def rkey(x, dp=DP):
    """x rounded down to dp decimals as an integer (scaled by 10^dp)."""
    return int(math.floor(x * 10 ** dp + 1e-9))


def matches(x, t, tol=None, dp=DP):
    """True when |x - t| <= tol (default TOL)."""
    tol = TOL if tol is None else tol
    return abs(x - t) <= tol + 1e-9


def fallback_for(tol):
    """Fallback window for a primary tolerance (None if tol >= TOL_FALLBACK)."""
    return TOL_FALLBACK if TOL_FALLBACK and TOL_FALLBACK > (TOL if tol is None else tol) else None


def matching(runs, t, key='mrr', tol=None, fallback='auto', dp=DP):
    """(runs matching t, window used); falls back to TOL_FALLBACK when the primary window is empty."""
    tol = TOL if tol is None else tol
    fallback = fallback_for(tol) if fallback == 'auto' else fallback
    for w in [tol] + ([fallback] if fallback else []):
        at = [r for r in runs if is_number(r.get(key)) and matches(r[key], t, w, dp)]
        if at:
            return at, w
    return [], None


def r2(x, dp=DP):
    """x rounded down to dp decimals, formatted as text."""
    return 'n/a' if x is None else f'{rkey(x, dp) / 10 ** dp:.{dp}f}'


def f_s(v):
    if not is_number(v):
        return 'n/a'
    return f'{v:.3f}' if 0 < abs(v) < 0.01 else f'{v:.2f}'


def md(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)] + \
           ['| ' + ' | '.join(str(c) for c in r) for r in rows]


class Runs:
    """runs[method][dataset] at k=g.K_MAIN with usable MRR@10 and WAN."""

    def __init__(self, nd):
        self.nd = nd
        self.by = defaultdict(dict)
        for m, by_d in nd.items():
            for d, rs in by_d.items():
                self.by[m][d] = [r for r in rs if r['k'] == g.K_MAIN and is_number(r.get('mrr'))
                                 and is_number(r.get('wan_time')) and rkey(r['mrr']) >= rkey(MIN_MRR)]

    def get(self, m, d):
        return self.by.get(m, {}).get(d, [])


def runs_from(nested_data, tiptoe_token=True):
    """Runs over a copy of nested_data with Tiptoe/Coeus loaded and Tiptoe token times/storage restored."""
    nd = {m: {d: [dict(r) for r in rs] for d, rs in by_d.items()} for m, by_d in nested_data.items()}
    add_baselines(nd)
    if tiptoe_token:
        add_tiptoe_token(nd)
    for by_d in nd.values():
        for rs in by_d.values():
            for r in rs:
                if not is_number(r.get('client_storage_mb')) and is_number(r.get('client_storage_mb_reported')):
                    r['client_storage_mb'] = r['client_storage_mb_reported']
    return Runs(nd)


_NONPRIVATE = {}


def nonprivate(d):
    """baselines.py output for d from combined baselines.json or per-dataset <d>_k10.json."""
    if not _NONPRIVATE:
        for p in BASELINES_JSON:
            if os.path.exists(p):
                _NONPRIVATE.update(json.load(open(p)))
                _NONPRIVATE['_path'] = p
                break
        else:
            _NONPRIVATE['_path'] = None
    if d in _NONPRIVATE:
        return _NONPRIVATE[d]
    js, _ = baselines_json(d)
    if not js:
        return None
    ren = {'bm25': 'BM25', 'dense': 'Dense', 'hybrid': 'Hybrid', 'hybrid_rrf': 'HybridRRF'}
    return {ren.get(k, k): v for k, v in js.items()}


def doc_count(d):
    js = nonprivate(d)
    if js and js.get('NumDocs'):
        return js['NumDocs'], 'baselines.json'
    return DOC_COUNTS_FALLBACK.get(d), 'fallback'


# ----------------------------------------------------------------------
# Shared grid layout constants & tick helpers
# ----------------------------------------------------------------------

PANEL_SIZE = (0.85 * g.FIG_SIZE[0], 1.0 * g.FIG_SIZE[1])
PANEL_GAP = 0.0
ROW_GAP = -0.2
N_TICKS = 4
TICK_SIG = 2
TICK_SIZE = 9
X_LABEL_SIZE = g.FONT_SIZE + 1
Y_LABEL_SIZE = g.FONT_SIZE + 1
Y_LABEL_X = -0.3
Y_LABEL_Y = 0.4
LABEL_PAD = 0
TITLE_SIZE = 14
SUPTITLE_SIZE = 18
LEGEND_STYLE = dict(handlelength=0.6, fontsize=13)
SHOW_ARROWS = True

UNITS = {
    'bytes':   {'B': 1, 'KB': 1024, 'MB': 1024 ** 2, 'GB': 1024 ** 3, 'TB': 1024 ** 4},
    'seconds': {'ns': 1e-9, 'µs': 1e-6, 'ms': 1e-3, 's': 1, 'm': 60, 'h': 3600, 'd': 86400},
}


def short(value):
    """`value` formatted to TICK_SIG significant figures."""
    return f'{float(f"%.{TICK_SIG}g" % value):g}'


def unit_tick(value, kind, base):
    """Tick label carrying its own unit, with `value` stored in `base`."""
    table = UNITS[kind]
    size = table[base]
    if not value:
        return '0'
    name, scale = next(iter(table.items()))
    for candidate, candidate_size in table.items():
        if abs(value) * size >= candidate_size:
            name, scale = candidate, candidate_size
    return f'{short(value * size / scale)}{name}'


def round_sig(value, up=False):
    """`value` rounded to TICK_SIG significant figures (away from zero when `up`)."""
    if not value:
        return 0.0
    exponent = math.floor(math.log10(abs(value))) - (TICK_SIG - 1)
    step = 10.0 ** exponent
    rounder = (math.ceil if value > 0 else math.floor) if up else round
    return rounder(value / step) * step


def nice_step(size):
    if size <= 0:
        return 1.0
    power = 10.0 ** math.floor(math.log10(size))
    for multiple in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if size <= multiple * power * 1.000001:
            return multiple * power
    return 10 * power


def even_ticks(lo, hi, log, fixed_lim, n=None):
    """Return (ticks, (lo, hi)) with n evenly spaced ticks whose endpoints lie on the axis limits."""
    n = max(n or N_TICKS, 2)
    if fixed_lim or hi <= lo:
        if log and lo > 0:
            ratio = (hi / lo) ** (1 / (n - 1))
            return [lo * ratio ** i for i in range(n)], (lo, hi)
        step = (hi - lo) / (n - 1) if hi > lo else 1.0
        return [lo + step * i for i in range(n)], (lo, hi if hi > lo else lo + step * (n - 1))

    if log and lo > 0:
        lo, hi = round_sig(lo), round_sig(hi, up=True)
        ratio = (hi / lo) ** (1 / (n - 1))
        ticks = [lo] + [round_sig(lo * ratio ** i) for i in range(1, n - 1)] + [hi]
        if len(set(ticks)) < n:
            ticks = [lo * ratio ** i for i in range(n)]
        return ticks, (ticks[0], ticks[-1])

    step = nice_step((hi - lo) / (n - 1))
    start = math.floor(lo / step) * step
    while start + step * (n - 1) < hi:
        step = nice_step(step * 1.0001)
        start = math.floor(lo / step) * step
    ticks = [start + step * i for i in range(n)]
    return ticks, (ticks[0], ticks[-1])


# fixed client storage matching: |storage - S| <= tol ('window') or storage <= S ('budget')
STORAGE_PICKS = {
    'mrr': ('Best MRR@10', lambda r: (-r['mrr'], -r['recall'], r['wan_time'])),
    'wan': ('Lowest WAN', lambda r: (rkey(r['wan_time']), -r['mrr'], -r['recall'], r['wan_time'])),
}


def storage_matching(runs, s, tol, mode, mb_per_gb=1024):
    gb = lambda r: r['client_storage_mb'] / mb_per_gb
    if mode == 'budget':
        return [r for r in runs if gb(r) <= s + 1e-9]
    return [r for r in runs if abs(gb(r) - s) <= tol + 1e-9]
