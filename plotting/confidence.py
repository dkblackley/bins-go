"""
Confidence intervals of a run's quality metrics, over the queries.

Every quality number in metadata.json is a mean of per-query scores, so its CI
is the CI of that mean: how far it would move with a different sample of
queries from the same distribution. Retrieval itself is deterministic, so this
is the only source of noise for MRR / Recall; for the RAGAS scores the LLM
judge adds its own, which the per-query spread already contains.

    add_ci(runs, keys)        sets run['<key>_ci'] = (lo, hi) and run['<key>_ci_n'] = number of queries
    per_query(run, key)       the per-query scores themselves, or None

Per-query sources, read from the run's folder (run['results_dir']/run['folder']):
    mrr, recall              results_reRank.json ({qid: [doc, ...]}) + the dataset's qrels (g.QRELS_FILES),
                             results.json for g.MRR_FROM_PRE_RERANK methods' mrr (what load_results loads)
    mrr_pre_rerank,          results.json
    recall_pre_rerank
    mrr_reranked             results_reRank.json
    faithfulness,            rag_ragas_<method>_k<k>.csv (rag-eval/RAG.py), else ragas_output*.csv
    answer_relevancy

Scores follow main.go's calcMRR / calcRecall (and baselines/common.py): queries with no relevant doc in the qrels
are left out, no cut at k (the files already hold the final list). The recomputed mean is checked against the
loaded value and a gap above g.CI_MISMATCH_TOL is logged: usually the wrong qrels, or a RAGAS CSV that holds more
queries than the score in metadata.json (a full-set run part-way through a 1000-query sample's CSV).

Locally most simulated folders only hold metadata.json; rsync the results*.json and rag_ragas_*.csv of the runs
you plot (see local_run_go_simulated.sh). Runs without the files get no CI, listed once in the log.

    python confidence.py [dataset ...]      CIs of every run select_configs.py picks, as a table
"""

import csv
import glob
import json
import logging
import math
import os
from collections import defaultdict

import numpy as np

import globals as g

log = logging.getLogger('ci')

RANKING_KEYS = {'mrr', 'recall', 'mrr_pre_rerank', 'recall_pre_rerank', 'mrr_reranked'}
RAGAS_KEYS = {'faithfulness', 'answer_relevancy'}
CI_KEYS = RANKING_KEYS | RAGAS_KEYS

_QRELS, _FILES, _SCORES = {}, {}, {}
MISSING = defaultdict(set)   # key -> folders that had no per-query file for it


# ------------------------------------------------------------------------------------------------ inputs

def qrels_path(dataset):
    rel = g.QRELS_FILES.get(dataset, f'{dataset}/qrels/test.tsv')
    return rel if os.path.isabs(rel) else os.path.join(g.DATASETS_ROOT, rel)


def qrels(dataset):
    """qid -> set of relevant doc ids (score > 0), as bins.LoadQrels / baselines/common.py read them."""
    if dataset not in _QRELS:
        path, rel = qrels_path(dataset), defaultdict(set)
        if not os.path.exists(path):
            log.error("no qrels for %s at %s (g.QRELS_FILES / DATASETS_ROOT): no MRR / Recall CIs", dataset, path)
            _QRELS[dataset] = None
            return None
        with open(path) as fh:
            for line in fh:
                p = line.split()
                if len(p) < 3:
                    continue
                qid, doc, score = (p[0], p[2], p[3]) if len(p) > 3 else (p[0], p[1], p[2])
                if score.lstrip('-').isdigit() and int(score) > 0:   # also skips a header line
                    rel[qid].add(doc)
        log.debug("qrels %s: %s (%d queries)", dataset, path, len(rel))
        _QRELS[dataset] = rel
    return _QRELS[dataset]


def run_dir(run):
    return os.path.join(run.get('results_dir', ''), run['folder'])


def ranking_file(run, key):
    if key in ('mrr_pre_rerank', 'recall_pre_rerank') or (key == 'mrr' and run['method'] in g.MRR_FROM_PRE_RERANK):
        return 'results.json'
    return 'results_reRank.json'


def load_lists(path):
    if path not in _FILES:
        with open(path) as fh:
            _FILES[path] = json.load(fh)
    return _FILES[path]


def ragas_csv(run):
    """the run's RAGAS CSV: in run['rag_dir'] first (a real run whose scores come from its simulated run,
    load_results.ragas_from_simulated), then in its own folder"""
    k = run.get('k', g.K_MAIN)
    for folder in ([run['rag_dir']] if run.get('rag_dir') else []) + [run_dir(run)]:
        for pattern in (f'rag_ragas_{run["method"]}_k{k}.csv', f'rag_ragas_*_k{k}.csv',
                        f'ragas_output_{run["method"]}_k{k}.csv', 'ragas_output*.csv'):
            found = sorted(glob.glob(os.path.join(folder, pattern)))
            if found:
                return found[0]
    return None


def ranking_scores(run, key):
    rel = qrels(run['dataset'])
    path = os.path.join(run_dir(run), ranking_file(run, key))
    if rel is None or not os.path.exists(path):
        return None
    out = []
    for qid, ranked in load_lists(path).items():
        r = rel.get(str(qid))
        if not r:
            continue
        if key.startswith('mrr'):
            out.append(next((1.0 / (i + 1) for i, d in enumerate(ranked) if d in r), 0.0))
        else:
            out.append(len(set(ranked) & r) / len(r))
    return out


def ragas_scores(run, key):
    path = ragas_csv(run)
    if path is None:
        return None
    csv.field_size_limit(1 << 30)   # retrieved_contexts can be huge
    rows = {}
    with open(path, newline='') as fh:
        for row in csv.DictReader(fh):
            rows[row.get('qid')] = row.get(key)   # last row of a qid wins, as RAG.py's summarise
    out = []
    for value in rows.values():
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isnan(v):   # pandas' mean skips NaN, so does metadata.json's score
            out.append(v)
    return out


def per_query(run, key):
    """The per-query scores behind run[key], or None when the files for them aren't there."""
    if key not in CI_KEYS:
        raise ValueError(f"no per-query scores for {key!r} (CI_KEYS: {sorted(CI_KEYS)})")
    cache = (run_dir(run), key, run['method'])
    if cache not in _SCORES:
        scores = ranking_scores(run, key) if key in RANKING_KEYS else ragas_scores(run, key)
        if not scores:
            MISSING[key].add(run['folder'])
            scores = None
        _SCORES[cache] = scores
    return _SCORES[cache]


# --------------------------------------------------------------------------------------------- intervals

def interval(values, level=None, method=None, n_boot=None, seed=None):
    """(mean, lo, hi) of the mean of `values`."""
    level = g.CI_LEVEL if level is None else level
    method = method or g.CI_METHOD
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    if len(x) < 2:
        return mean, mean, mean
    alpha = 1 - level
    if method == 't':
        from scipy import stats
        half = stats.t.ppf(1 - alpha / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
        return mean, mean - half, mean + half
    if method != 'bootstrap':
        raise ValueError(f"CI_METHOD must be 'bootstrap' or 't', not {method!r}")
    n_boot = n_boot or g.CI_BOOT
    rng = np.random.default_rng(g.CI_SEED if seed is None else seed)
    means = np.empty(n_boot)
    chunk = max(1, 2_000_000 // len(x))   # keeps the index matrix around 16 MB
    for start in range(0, n_boot, chunk):
        stop = min(n_boot, start + chunk)
        means[start:stop] = x[rng.integers(0, len(x), size=(stop - start, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return mean, float(lo), float(hi)


def add_ci(runs, keys):
    """run['<key>_ci'] = (lo, hi), run['<key>_ci_n'] = queries, for every run and key with per-query files.
    Runs without them are left alone. Returns how many (run, key) pairs got a CI."""
    done = 0
    for run in runs:
        for key in keys:
            if f'{key}_ci' in run:
                done += 1
                continue
            scores = per_query(run, key)
            if scores is None:
                continue
            mean, lo, hi = interval(scores)
            loaded = run.get(key)
            if isinstance(loaded, (int, float)) and not math.isnan(loaded) and abs(mean - loaded) > g.CI_MISMATCH_TOL:
                log.warning("%s: %s recomputed from %d queries is %.4f, metadata.json says %.4f: the CI is of the "
                            "recomputed mean", run['folder'], key, len(scores), mean, loaded)
            run[f'{key}_ci'] = (lo, hi)
            run[f'{key}_ci_n'] = len(scores)
            run[f'{key}_ci_mean'] = mean
            done += 1
    return done


def ci_text(run, keys):
    """'  mrr 95% CI [lo, hi] ±half (n=...)' for each key, for a per-point log line ('' with no keys)."""
    parts = []
    for key in keys:
        if f'{key}_ci' in run:
            lo, hi = run[f'{key}_ci']
            parts.append(f'{key} {g.CI_LEVEL:.0%} CI [{lo:.4f}, {hi:.4f}] ±{(hi - lo) / 2:.4f} (n={run[key + "_ci_n"]})')
        else:
            parts.append(f'{key} CI -')
    return ('  ' + '  '.join(parts)) if parts else ''


def _err(runs, key, keys, scale):
    """errorbar's [[below], [above]] for one axis, or None when it has no CIs. A run with no CI gets 0."""
    if key not in keys:
        return None
    lows, highs = [], []
    for r in runs:
        lo, hi = r.get(f'{key}_ci', (r[key], r[key]))
        # the CI is of the recomputed mean; measured from that mean and hung on the plotted value, so a
        # rounding gap (metadata.json keeps 4 dp) can't push a marker out of its own bar
        centre = r.get(f'{key}_ci_mean', r[key])
        lows.append(max(0.0, centre - lo) * scale)
        highs.append(max(0.0, hi - centre) * scale)
    return [lows, highs]


def errorbars(ax, runs, x_key, y_key, keys, color, xscale=1.0, yscale=1.0, width=1.2, capsize=3, alpha=0.9,
              zorder=1.5, outline=0, outline_color='black'):
    """Error bars (no markers) for the runs with a CI on x_key and/or y_key, those of them in `keys`.
    zorder 1.5: over a frontier line at 1, under markers at 2. outline > 0 rings the bars and caps
    with an `outline_color` edge that many points wide on each side."""
    runs = [r for r in runs if any(f'{key}_ci' in r for key in keys if key in (x_key, y_key))]
    if not runs:
        return None
    bars = ax.errorbar([r[x_key] * xscale for r in runs], [r[y_key] * yscale for r in runs],
                       xerr=_err(runs, x_key, keys, xscale), yerr=_err(runs, y_key, keys, yscale),
                       fmt='none', ecolor=color, elinewidth=width, capsize=capsize, capthick=width,
                       alpha=alpha, zorder=zorder)
    if outline > 0:
        from matplotlib import patheffects
        effects = [patheffects.Stroke(linewidth=width + 2 * outline, foreground=outline_color),
                   patheffects.Normal()]
        _, caplines, barlinecols = bars.lines
        for artist in (*caplines, *barlinecols):
            artist.set_path_effects(effects)
    return bars


def extent(runs, key, scale=1.0):
    """Both ends of every CI of `key`, so an auto-fitted axis can leave room for the bars."""
    return [v * scale for r in runs if f'{key}_ci' in r for v in r[f'{key}_ci']]


def report_missing():
    """One log line per metric listing the runs that got no CI (their per-query files aren't here)."""
    for key, folders in sorted(MISSING.items()):
        what = 'rag_ragas_*.csv' if key in RAGAS_KEYS else 'results*.json'
        log.warning("no %s CI for %d run(s) (no %s in their folder): %s", key, len(folders), what,
                    ', '.join(sorted(folders)))
    MISSING.clear()


if __name__ == '__main__':
    import sys

    import load_results
    import plot_pareto_vs_latency as pvl

    g.setup_logging()
    data = load_results.load_results()
    keys = ['mrr', 'recall', 'faithfulness', 'answer_relevancy']
    for dataset in sys.argv[1:] or g.DATASETS:
        for method, runs in pvl.method_runs(data, dataset).items():
            add_ci(runs, keys)
            for r in runs:
                cells = []
                for key in keys:
                    v, ci = r.get(key), r.get(f'{key}_ci')
                    cells.append(f'{key} {v:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] n={r[key + "_ci_n"]}' if ci
                                 else f'{key} {v:.4f} (no CI)' if isinstance(v, float) and not math.isnan(v)
                                 else f'{key} -')
                print(f'{dataset:<9} {method:<8} {r["folder"]}\n    ' + '\n    '.join(cells))
    report_missing()
