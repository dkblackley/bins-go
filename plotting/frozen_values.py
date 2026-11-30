"""
One frozen value, identical on every dataset (rebuttal item A, replaces
fixed_score.py's per-dataset targets). Tiptoe and Coeus are left out. A run is
"at" a frozen MRR@10 / Recall@10 value T in two steps (matching(), used by every
fixed-score script):
  1. within T +/- TOL (0.005, --tol) on the raw score: T = 0.37 takes 0.365 ... 0.375;
  2. only if a method has no such run there: T +/- TOL_FALLBACK (0.01,
     --tol-fallback; 0 = no fallback), also on the raw score: 0.360 ... 0.380.
Never a run merely above T. T itself is chosen at TOL if every method has a run at
it there, else with the fallback; picks that needed the fallback are marked (±0.01).
WAN is matched on the raw time instead: W is a multiple of 0.1 s
(WAN_DP = 1 decimal) and a run matches when |WAN - W| <= WAN_TOL (0.05 s,
--wan-tol).

    python frozen_values.py
    python frozen_values.py --datasets msmarco nq scifact fever
    python frozen_values.py --mrr 0.20 --recall 0.40 --wan 1.5 2.0   # your own values
    # Bin vs Tree vs PACMANN in one table at MRR@10 = 0.10, lowest client storage, MS MARCO v2 25M / 50M:
    python frozen_values.py --groups three --no-auto-datasets --datasets msmarco-v2-25m msmarco-v2-50m \
        --mrr 0.10 --pick-by client_storage_mb
    # same, plus the full MS MARCO v2 (138M), where PACMANN has no runs (its rows show '—'):
    python frozen_values.py --groups three --no-auto-datasets --datasets msmarco msmarco-v2-25m msmarco-v2-50m \
        msmarco-v2 --partial-datasets msmarco-v2 --pick-by client_storage_mb

Two kinds of freeze, each done separately for two pairs, PACMANN vs PILLAR-Bin
and PACMANN vs PILLAR-Tree, so each pair gets its own frozen values:

  Frozen score  one MRR@10 (and one Recall@10) value T: the highest value that
                every method in the group has a run at, on every dataset.
                Among the runs at exactly T, each method uses its cheapest:
                lowest PICK_BY (WAN by default; --pick-by client_storage_mb
                for the lowest client storage instead, ties to lower WAN).
  Frozen WAN    hardcoded per pair in FIXED_WAN (picked by scanning W = 0.1 ..
                2.0 s on the local results, 2026-11-11):
                  PACMANN vs Tree: W = 0.6 +/- 0.05 s, each method's run
                    closest to W (ties: best MRR@10, then Recall@10). Both
                    sides land at 0.57-0.60 s on mid-range configs.
                  PACMANN vs Bin: a budget, each method's best MRR@10 with
                    WAN <= 0.3 s. Bin's whole non-dominated frontier is at or
                    below ~0.2 s and PACMANN's starts at 0.26 s, so a matched
                    WAN would always pit PACMANN's weakest config against Bin.
                --wan replaces the value (the pair's mode stays); a pair not
                in FIXED_WAN gets the lowest W shared within +/- WAN_TOL.

When no value is shared (within the window) by every (method, dataset), the
value shared by the most is used and the pairs without a run at it are shown as missing. Every
shared value is listed, so another one can be passed with --mrr / --recall /
--wan.

A dataset joins a group only if every method of the group has runs there
(others are listed as skipped), unless it is in --partial-datasets: then it joins
when at least one method has runs, the methods without runs get a '—' row, and
the frozen values are computed from the methods that do have runs. After each table: who wins on each dataset
(ties at DP decimals are ties) and the per-method mean over datasets, so it is
easy to see whether one method wins everywhere.

Grid-search leftovers are dropped before anything is frozen (counts in the
output), otherwise a fast config that returns nothing gets picked:
  MIN_MRR (0.01, --min-mrr)  rounded-down MRR@10 must be at least this, i.e. not
                             0.00 (0 = no floor)
  dominated runs             WAN freeze only: a run is dropped when another run of
                             the same method on the same dataset is at least as fast
                             with at least as high MRR@10 and Recall@10 (nobody
                             would report it; --keep-dominated turns this off). The
                             score freeze already picks the cheapest run at T, so it
                             keeps them (more runs = more values to match).

Dataset selection (--auto-datasets, on by default; --no-auto-datasets uses
--datasets as given): the largest set of datasets on which BOTH pairs have a
fully shared value for every metric in AUTO_METRICS (MRR@10 and Recall@10 by
default; add wan with --auto-metrics mrr recall wan). That one set is then used
for every table of both pairs. Candidates: --datasets (default: every dataset in
g.ALL_DATASETS where Bin, Tree and PACMANN all have runs). Ties between sets of
the same size go to the one with the highest frozen scores. The report also
gives the largest set for each metric on its own.

Writes figures/frozen_values_k<K>.md and .json (frozen_values_k<K>_<pick-by>.md / .json
when PICK_BY is not wan_time, so both versions can be handed in).
"""

import argparse
import json
import logging
import math
import os

import globals as g
import load_results
import plot_utils as pu

log = logging.getLogger('frozen_values')

DATASETS = ['msmarco', 'scifact', 'nq', 'fever', 'msmarco-v2']
GROUPS = [('PACMANN vs PILLAR-Bin', ['pacmann', 'bins']),
          ('PACMANN vs PILLAR-Tree', ['pacmann', 'tree'])]
THREE_WAY = [('PACMANN vs PILLAR-Bin vs PILLAR-Tree', ['pacmann', 'bins', 'tree'])]
GROUP_SETS = {'pairs': GROUPS, 'three': THREE_WAY, 'all': GROUPS + THREE_WAY}   # --groups
SCORE_KEYS = ['mrr', 'recall']
COST_KEY = 'wan_time'   # the WAN freeze matches on this
PICK_BY = 'wan_time'    # what "cheapest" means in the score freeze; 'client_storage_mb' = lowest client storage
PICK_BY_CHOICES = ['wan_time', 'client_storage_mb', 'lan_time', 'comm_kb']
COST_LABEL = {'wan_time': 'WAN', 'client_storage_mb': 'client storage', 'lan_time': 'LAN', 'comm_kb': 'communication'}
DP = 2            # every value is rounded down (truncated) to this many decimals; frozen values match at this precision
TOL = 0.005       # a run matches a frozen MRR@10 / Recall@10 value T when its raw value is within T ± TOL ...
TOL_FALLBACK = 0.01   # ... or, only for a method with no such run, its raw value within T ± this (None/0 = off)
WAN_DP = 1        # WAN values are rounded down to this many decimals
WAN_TOL = 0.05    # a run matches a frozen WAN value W when |raw WAN - W| <= WAN_TOL (s/query)
# hardcoded WAN comparison per pair: ('closest', W) = run closest to W within W ± WAN_TOL;
# ('budget', W) = best MRR@10 with WAN <= W. See the docstring for why these values.
FIXED_WAN = {'PACMANN vs PILLAR-Bin': ('budget', 0.3),
             'PACMANN vs PILLAR-Tree': ('closest', 0.6)}
MIN_MRR = 0.01    # runs whose rounded-down MRR@10 is below this are dropped (0.00 = the config doesn't work)
AUTO_DATASETS = True    # pick the largest dataset set where every AUTO_METRICS value is shared in both pairs
AUTO_METRICS = ['mrr', 'recall']   # 'wan' can be added; PACMANN vs Bin rarely share a WAN
DROP_DOMINATED = True   # drop runs another run of the same method/dataset beats on WAN, MRR@10 and Recall@10
SCORE_LABEL = {'mrr': 'MRR@10', 'recall': 'Recall@10'}
REPORT_KEYS = ['mrr', 'recall', 'wan_time', 'lan_time', 'comm_kb', 'client_storage_mb']


def L(m):
    return g.METHOD_LABELS.get(m, m)


def D(d):
    return g.DATASET_LABELS.get(d, d)


def rkey(x, dp=DP):
    """x rounded down to dp decimals (0.199 -> 19), as an int (x 10^dp) so equal values compare equal.
    The 1e-9 keeps floats like 0.29 (stored as 0.28999...) from dropping a step."""
    return int(math.floor(x * 10 ** dp + 1e-9))


def matches(x, t, tol=None, dp=DP):
    """THE rule for "a run is at score T" in every plotting script (no script picks by score >= T any more): the raw
    score within t +/- tol, symmetric (0.15 +/- 0.01 takes 0.140 ... 0.160). tol None = TOL. dp is unused (kept for
    callers); the 1e-9 keeps a float like 0.155 (stored as 0.15499...) inside a 0.005 window."""
    tol = TOL if tol is None else tol
    return abs(x - t) <= tol + 1e-9


def fallback_for(tol):
    """the fallback window that goes with a primary window tol (none if tol is already at least TOL_FALLBACK)"""
    return TOL_FALLBACK if TOL_FALLBACK and TOL_FALLBACK > (TOL if tol is None else tol) else None


def matching(runs, t, key='mrr', tol=None, fallback='auto', dp=DP):
    """(runs at t, window used): the runs whose key matches t within tol; if there are none, within fallback
    ('auto' = fallback_for(tol), None = no fallback). ([], None) if neither window has a run."""
    tol = TOL if tol is None else tol
    fallback = fallback_for(tol) if fallback == 'auto' else fallback
    for w in [tol] + ([fallback] if fallback else []):
        at = [r for r in runs if pu.is_number(r.get(key)) and matches(r[key], t, w, dp)]
        if at:
            return at, w
    return [], None


def r2(x, dp=DP):
    """x rounded down to dp decimals, as text (so tables show the value that was matched)."""
    return 'n/a' if x is None else f'{rkey(x, dp) / 10 ** dp:.{dp}f}'


def dominated(r, runs):
    """another run is at least as fast and at least as good on MRR and Recall, and strictly better on one"""
    return any(o is not r and o[COST_KEY] <= r[COST_KEY] and o['mrr'] >= r['mrr'] and o['recall'] >= r['recall']
               and (o[COST_KEY] < r[COST_KEY] or o['mrr'] > r['mrr'] or o['recall'] > r['recall']) for o in runs)


def load_runs(nested_data, methods, datasets, k, min_mrr=MIN_MRR, drop_dominated=DROP_DOMINATED):
    """runs at or above the MRR floor {method: {dataset: [runs]}}, the same without dominated runs (for the WAN
    freeze), and {(method, dataset): (dropped below the floor, dropped as dominated)}"""
    need = SCORE_KEYS + [COST_KEY]
    by, front, dropped = {}, {}, {}
    for m in methods:
        by[m], front[m] = {}, {}
        for d in datasets:
            runs = [r for r in nested_data.get(m, {}).get(d, [])
                    if r['k'] == k and all(pu.is_number(r.get(x)) for x in need)]
            ok = [r for r in runs if rkey(r['mrr']) >= rkey(min_mrr)] if min_mrr else runs
            keep = [r for r in ok if not dominated(r, ok)] if drop_dominated else ok
            by[m][d], front[m][d] = ok, keep
            if len(keep) < len(runs):
                dropped[(m, d)] = (len(runs) - len(ok), len(ok) - len(keep))
    return by, front, dropped


def _row(run):
    row = {'config': run['config'], 'folder': run['folder'], 'source': run.get('source', 'real')}
    for key in REPORT_KEYS:
        v = run.get(key, math.nan)
        row[key] = v if pu.is_number(v) else None
    return row


def group_datasets(by, group, datasets, partial=()):
    used = [d for d in datasets if all(by[m][d] for m in group) or (d in partial and any(by[m][d] for m in group))]
    skipped = {d: [m for m in group if not by[m][d]] for d in datasets if d not in used}
    no_runs = {d: [m for m in group if not by[m][d]] for d in used if not all(by[m][d] for m in group)}
    return used, skipped, no_runs


def _cost(r, key):
    v = r.get(key)
    return v if pu.is_number(v) else math.inf   # a run without this cost is never the cheapest


def exact_freeze(by, group, datasets, match_key, pick_key, target=None, tol=None, dp=DP, pick_by=None,
                 fallback='auto'):
    """One value T of match_key (on the 10^-dp grid) for every (method, dataset); a run is at T per matching():
    within tol, else (that method only) within the fallback window. T = the highest value every pair has a run at
    within tol alone; if none, the highest with the fallback; if none, the value the most pairs have a run at.
    Among the runs at T, each method takes its cheapest (PICK_BY). (A WAN match_key goes to _wan_freeze.)"""
    if match_key == COST_KEY:
        return _wan_freeze(by, group, datasets, pick_key, target, WAN_TOL if tol is None else tol, dp)
    tol = TOL if tol is None else tol
    fb = fallback_for(tol) if fallback == 'auto' else fallback
    pairs = [(m, d) for m in group for d in datasets if by[m][d]]   # no runs at all ('—'): left out
    reach = rkey(max(tol, fb or 0), dp) + 2

    def values(runs, w):   # grid values (x 10^dp) that some run matches within w
        return {v for r in runs for v in range(rkey(r[match_key], dp) - reach, rkey(r[match_key], dp) + reach + 1)
                if v >= 0 and matches(r[match_key], v / 10 ** dp, w, dp)}

    at_tol = {p: values(by[p[0]][p[1]], tol) for p in pairs}
    at_fb = {p: at_tol[p] | (values(by[p[0]][p[1]], fb) if fb else set()) for p in pairs}
    grid = sorted(set().union(*at_fb.values())) if pairs else []

    def cover(v, fallback_ok):
        return sum(1 for p in pairs if v in (at_fb if fallback_ok else at_tol)[p])

    strict = [v for v in grid if cover(v, False) == len(pairs)]
    loose = [v for v in grid if cover(v, True) == len(pairs)] if fb else strict
    if target is not None:
        t = int(round(target * 10 ** dp))
    elif strict:
        t = strict[-1]
    elif loose:
        t = loose[-1]
    else:          # nothing shared by every pair: the value the most pairs have a run at (ties: the higher one)
        t = max(grid, key=lambda v: (cover(v, True), v)) if grid else 0
    picks, used = {}, {}
    for m, d in pairs:
        at, w = matching(by[m][d], t / 10 ** dp, match_key, tol, fb, dp)
        picks[(m, d)] = min(at, key=lambda r: (_cost(r, pick_by or PICK_BY), r[COST_KEY], -r[match_key])) if at else None
        if at:
            used[(m, d)] = w
    return {'kind': 'score', 'match': match_key, 'score': pick_key, 'pick_by': pick_by or PICK_BY,
            'value': t / 10 ** dp, 'tol': tol, 'fallback': fb, 'tol_used': used,
            'dp': dp, 'common': [c / 10 ** dp for c in strict], 'common_fallback': [c / 10 ** dp for c in loose if c not in strict],
            'covered': sum(1 for p in picks.values() if p), 'pairs': len(pairs), 'picks': picks}


def _wan_freeze(by, group, datasets, pick_key, target, tol, dp, mode='closest'):
    """WAN on the raw time, W on a 10^-dp grid. mode 'closest': a run matches when |WAN - W| <= tol and each method
    takes the run closest to W (ties: best pick_key, then Recall). mode 'budget': a run matches when WAN <= W and
    each method takes its best pick_key (then Recall, then lowest WAN)."""
    pairs = [(m, d) for m in group for d in datasets if by[m][d]]   # no runs at all ('—'): left out
    if mode == 'budget':
        near = lambda r, v: r[COST_KEY] <= v / 10 ** dp + 1e-9
    else:
        near = lambda r, v: abs(r[COST_KEY] - v / 10 ** dp) <= tol + 1e-9
    top = max(r[COST_KEY] for m, d in pairs for r in by[m][d])
    grid = range(0, int(math.ceil((top + tol) * 10 ** dp)) + 1)
    cover = {v: sum(1 for m, d in pairs if any(near(r, v) for r in by[m][d])) for v in grid}
    common = [v for v in grid if cover[v] == len(pairs)]
    if target is not None:
        t = int(round(target * 10 ** dp))
    elif common:
        t = common[0]
    else:
        t = max(grid, key=lambda v: (cover[v], -v))
    w = t / 10 ** dp
    picks = {}
    for m, d in pairs:
        at = [r for r in by[m][d] if near(r, t)]
        if not at:
            picks[(m, d)] = None
        elif mode == 'budget':
            picks[(m, d)] = max(at, key=lambda r: (r[pick_key], r['recall'], -r[COST_KEY]))
        else:
            picks[(m, d)] = min(at, key=lambda r: (abs(r[COST_KEY] - w), -r[pick_key], -r['recall']))
    return {'kind': 'wan', 'match': COST_KEY, 'score': pick_key, 'value': w, 'tol': 0 if mode == 'budget' else tol,
            'dp': dp, 'mode': mode,
            'common': [c / 10 ** dp for c in common], 'covered': sum(1 for p in picks.values() if p),
            'pairs': len(pairs), 'picks': picks}


def _f(v, fmt):
    return 'n/a' if v is None else format(v, fmt)


def _table(res, group, datasets):
    out = ['| Dataset | Method | Config | MRR@10 | Recall@10 | WAN (s/query) | LAN (s/query) | Comm (KB/query) '
           '| Client storage (MB) | Source |', '|' + '---|' * 10]
    for d in datasets:
        for m in group:
            if (m, d) not in res['picks']:
                out.append(f'| {D(d)} | {L(m)} | — (no runs on this dataset) |' + ' — |' * 7)
                continue
            p = res['picks'][(m, d)]
            if p is None:
                out.append(f'| {D(d)} | {L(m)} | no run at this value (within the window) |' + ' |' * 7)
                continue
            sc = {k: r2(p[k]) for k in ('mrr', 'recall')}
            if res['kind'] == 'score':   # the matched score at 3 dp (a +/- 0.005 match is invisible at 2), + fallback mark
                w = res.get('tol_used', {}).get((m, d))
                sc[res['match']] = f"{p[res['match']]:.3f}" + (f' (±{w:g})' if w is not None and w != res['tol'] else '')
            out.append(f"| {D(d)} | {L(m)} | `{p['config']}` | {sc['mrr']} | {sc['recall']} | "
                       f"{r2(p['wan_time'])} | {r2(p.get('lan_time'))} | {_f(p.get('comm_kb'), '.1f')} | "
                       f"{_f(p.get('client_storage_mb'), '.1f')} | {p.get('source', 'real')} |")
    return out


def _summary(res, group, datasets):
    """Who wins on each dataset (compared at DP decimals, so equal roundings tie), and the per-method mean."""
    if res['kind'] == 'score':   # same quality: lower WAN wins
        metric, sign = res.get('pick_by', COST_KEY), -1
        what = f"lowest {COST_LABEL.get(metric, metric)}"
    else:                        # same WAN: higher score wins
        metric, sign, what = res['score'], 1, f"highest {SCORE_LABEL[res['score']]}"
    wins, per_d = {m: 0 for m in group}, []
    for d in datasets:
        vals = {m: sign * rkey(res['picks'][(m, d)][metric]) for m in group
                if res['picks'].get((m, d)) and pu.is_number(res['picks'][(m, d)].get(metric))}
        if len(vals) < 2:
            continue
        top = [m for m in vals if vals[m] == max(vals.values())]
        if len(top) == 1:
            wins[top[0]] += 1
            per_d.append(f'{D(d)} {L(top[0])}')
        else:
            per_d.append(f"{D(d)} tie ({' = '.join(L(m) for m in top)})")
    out = [f'- {what} per dataset: ' + (', '.join(per_d) or 'n/a'),
           '- datasets won: ' + ', '.join(f'{L(m)} {n}/{len(datasets)}' for m, n in wins.items())]
    sweep = [m for m, n in wins.items() if n == len(datasets)]
    if sweep:
        out[-1] += f'  (**{L(sweep[0])} wins every dataset**)'
    means = []
    for m in group:
        ps = [res['picks'].get((m, d)) for d in datasets]
        if all(ps):
            mean = lambda key: r2(sum(p[key] for p in ps) / len(ps))
            st = [p['client_storage_mb'] for p in ps if pu.is_number(p.get('client_storage_mb'))]
            means.append(f"{L(m)} MRR@10 {mean('mrr')}, Recall@10 {mean('recall')}, WAN {mean('wan_time')} s"
                         + (f", client storage {sum(st) / len(st):.0f} MB" if len(st) == len(ps) else ''))
        else:
            gone = [D(d) for d in datasets if (m, d) not in res['picks']]
            means.append(f'{L(m)} n/a (' + (f"no runs on {', '.join(gone)}" if gone else 'no run at this value on every dataset') + ')')
    out.append('- mean over datasets: ' + '; '.join(means))
    return out


def _vt(res):
    dp = res.get('dp', DP)
    if res.get('mode') == 'budget':
        return '≤ ' + r2(res['value'], dp)
    out = r2(res['value'], dp) + (f" ± {res['tol']:g}" if res['tol'] else '')
    n_fb = sum(1 for w in res.get('tol_used', {}).values() if w != res['tol'])
    return out + (f" (± {res['fallback']:g} for {n_fb})" if n_fb else '')


def _header(res):
    v = _vt(res)
    if res['kind'] == 'score':
        h = (f"#### Frozen {SCORE_LABEL[res['match']]} = {v} (lowest {COST_LABEL.get(res['pick_by'], res['pick_by'])} among "
             f"each method's runs at it; a pick marked (±{res.get('fallback') or 0:g}) had no run within ± {res['tol']:g})")
        name = SCORE_LABEL[res['match']]
    elif res.get('mode') == 'budget':
        h = f"#### WAN budget {v} s/query (each method's best {SCORE_LABEL[res['score']]} within it)"
        name = 'WAN budget'
    else:
        h = (f"#### Frozen WAN = {v} s/query (every pick is at {v} s; the run closest to "
             f"{r2(res['value'], res['dp'])} s, ties to best {SCORE_LABEL[res['score']]})")
        name = 'WAN'
    dp = res.get('dp', DP)
    within = f" (within ± {res['tol']:g})" if res['tol'] else ''
    if res['common']:
        note = f"{name} values every method has a run at{within}, on every dataset: {', '.join(r2(c, dp) for c in res['common'])}."
    else:
        note = f"No {name} value is shared{within} by every method on every dataset."
    if res.get('common_fallback'):
        note += (f" Only with the ± {res['fallback']:g} fallback for the methods that need it: "
                 f"{', '.join(r2(c, dp) for c in res['common_fallback'])}.")
    if res['covered'] < res['pairs']:
        note += f" {v} is hit by {res['covered']}/{res['pairs']} method-dataset pairs."
    return h, note


def _freeze(by, front, group, datasets, metric, tol, wan_tol, target=None):
    if metric == 'wan':
        return exact_freeze(front, group, datasets, COST_KEY, 'mrr', target, wan_tol, WAN_DP)
    return exact_freeze(by, group, datasets, metric, metric, target, tol)


def _fully_shared(by, front, groups, datasets, metric, tol, wan_tol, target=None):
    """the frozen values (one per group) if every group has full coverage on these datasets, else None"""
    out = []
    for _, group in groups:
        r = _freeze(by, front, group, datasets, metric, tol, wan_tol, target)
        if r['covered'] < r['pairs']:
            return None
        out.append(r['value'])
    return out


def choose_datasets(by, front, groups, candidates, metrics, tol, wan_tol, targets):
    """largest subset of candidates where every metric is fully shared in every group (ties: highest scores)"""
    from itertools import combinations
    for size in range(len(candidates), 0, -1):
        best = None
        for ds in combinations(candidates, size):
            vals = [_fully_shared(by, front, groups, list(ds), mt, tol, wan_tol, targets.get(mt)) for mt in metrics]
            if any(v is None for v in vals):
                continue
            score = sum(sum(v) if mt != 'wan' else -sum(v) for mt, v in zip(metrics, vals))
            if best is None or score > best[0]:
                best = (score, list(ds))
        if best:
            return best[1]
    return []


def frozen_values(nested_data, datasets=None, k=g.K_MAIN, groups=None, mrr_targets=None, recall_targets=None,
                  wan_budgets=None, tol=None, wan_tol=None, min_mrr=MIN_MRR, drop_dominated=DROP_DOMINATED,
                  auto_datasets=AUTO_DATASETS, auto_metrics=None, pick_by=None, write=True, quiet=False,
                  suffix='', partial_datasets=()):
    pick_by = pick_by or PICK_BY
    tol = TOL if tol is None else tol
    wan_tol = WAN_TOL if wan_tol is None else wan_tol
    auto_metrics = auto_metrics or AUTO_METRICS
    datasets = datasets or (g.ALL_DATASETS if auto_datasets else DATASETS)
    groups = groups or GROUPS
    methods = sorted({m for _, ms in groups for m in ms})
    by, front, dropped = load_runs(nested_data, methods, datasets, k, min_mrr, drop_dominated)
    given = {'mrr': mrr_targets, 'recall': recall_targets}
    auto_lines = []
    if auto_datasets:
        firsts = {'mrr': (mrr_targets or [None])[0], 'recall': (recall_targets or [None])[0],
                  'wan': (wan_budgets or [None])[0]}
        cands = [d for d in datasets if all(by[m][d] for m in methods)]
        chosen = choose_datasets(by, front, groups, cands, auto_metrics, tol, wan_tol, firsts)
        name = lambda mt: 'WAN' if mt == 'wan' else SCORE_LABEL[mt]
        auto_lines = ['## Dataset selection', '',
                      f"Candidates (Bin, Tree and PACMANN all have runs): {', '.join(D(d) for d in cands) or 'none'}"
                      + (f"; no runs for every method: {', '.join(D(d) for d in datasets if d not in cands)}"
                         if len(cands) < len(datasets) else '') + '.',
                      f"Largest set with a fully shared {' and '.join(name(mt) for mt in auto_metrics)} in both pairs: "
                      f"**{', '.join(D(d) for d in chosen) or 'none'}**"
                      + (f" (dropped: {', '.join(D(d) for d in cands if d not in chosen)})" if chosen else '') + '.']
        for mt in ['mrr', 'recall', 'wan']:
            alone = choose_datasets(by, front, groups, cands, [mt], tol, wan_tol, firsts)
            auto_lines.append(f"- {name(mt)} alone: {', '.join(D(d) for d in alone) or 'no dataset'}")
        auto_lines.append('')
        datasets = (chosen or cands) + [d for d in partial_datasets if d in datasets and d not in (chosen or cands)]
    lines = [f'# A. Frozen values across datasets (k={k}; Tiptoe and Coeus excluded)', '',
             f'One value for every method on every dataset (a run matches an MRR@10 / Recall@10 value T when it is '
             f'within T ± {tol:g}' + (f', or, for a method with no such run, within ± {fallback_for(tol):g} (marked); both on the raw '
             f'score' if fallback_for(tol) else ' on the raw score') + f'; a WAN value when within ± {wan_tol:g} s '
             f'(raw time; WAN values are multiples of 0.1 s)): an '
             f'MRR@10 / Recall@10 value (each method\'s matching run with the lowest {COST_LABEL.get(pick_by, pick_by)}) or a WAN latency (each method\'s matching '
             'run closest to it). '
             'Computed values: the highest score / lowest WAN that every method has a run at on every dataset (a score '
             'needing no fallback first; if none, the value shared by the most method-dataset pairs). Coverage in brackets when not complete.', '']
    rules = ([f'MRR@{k} below {min_mrr:.{DP}f}'] if min_mrr else []) + (['dominated'] if drop_dominated else [])
    if rules:
        lines += [f"Runs dropped ({' / '.join(rules)}, the latter for the WAN freeze only): " +
                  (', '.join(f'{L(m)} {D(d)} {a} / {b}' for (m, d), (a, b) in sorted(dropped.items())) or 'none') + '.', '']
    summary = ['## Frozen values used', '', '| Group | Datasets | Frozen MRR@10 | Frozen Recall@10 | Frozen WAN (s/query) |',
               '|---|---|---|---|---|']
    js = {}
    for name, group in groups:
        used, skipped, no_runs = group_datasets(by, group, datasets, partial_datasets)
        lines += [f'## {name}: {", ".join(L(m) for m in group)}', '']
        if skipped:
            lines.append('Skipped (no runs at k=%d): ' % k +
                         '; '.join(f"{D(d)} (no {', '.join(L(m) for m in ms)})" for d, ms in skipped.items()))
            lines.append('')
        if not used:
            lines += ['No dataset where every method of this group has runs.', '']
            continue
        lines += [f'Datasets: {", ".join(D(d) for d in used)}', '']
        if no_runs:
            lines += ['No runs (rows shown as —, left out of the frozen values): ' +
                      '; '.join(f"{', '.join(L(m) for m in ms)} on {D(d)}" for d, ms in no_runs.items()), '']
        results = []
        for sk in SCORE_KEYS:
            for t in (given[sk] or [None]):
                results.append(exact_freeze(by, group, used, sk, sk, t, tol, pick_by=pick_by))
        mode, fixed = FIXED_WAN.get(name, ('closest', None))
        for w in (wan_budgets or [fixed]):   # one table per W (the pick doesn't depend on MRR vs Recall)
            results.append(_wan_freeze(front, group, used, 'mrr', w, wan_tol, WAN_DP, mode))
        for res in results:
            h, note = _header(res)
            lines += [h, '', note, ''] + _table(res, group, used) + [''] + _summary(res, group, used) + ['']
        fmt = lambda kind, sk: ', '.join(_vt(r) + ('' if r['covered'] == r['pairs'] else f" ({r['covered']}/{r['pairs']})")
                                         for r in results if r['kind'] == kind and r['score'] == sk)
        summary.append(f"| {name} | {', '.join(D(d) for d in used)} | {fmt('score', 'mrr')} | "
                       f"{fmt('score', 'recall')} | {fmt('wan', 'mrr')} |")
        js[name] = {'methods': group, 'datasets': used, 'skipped': skipped, 'results': [
            {'kind': r['kind'], 'match': r['match'], 'score': r['score'], 'value': r['value'], 'tol': r['tol'],
             'fallback': r.get('fallback'),
             'tol_used': {f'{m}/{d}': w for (m, d), w in r.get('tol_used', {}).items()},
             'common': r['common'],
             'covered': r['covered'], 'pairs': r['pairs'],
             'picks': {f'{m}/{d}': (_row(p) if p else None) for (m, d), p in r['picks'].items()}}
            for r in results]}
    text = '\n'.join(lines[:4] + auto_lines + summary + [''] + lines[4:]) + '\n'
    if not quiet:
        print(text)
    if write:
        os.makedirs(g.FIGURE_DIR, exist_ok=True)
        base = os.path.join(g.FIGURE_DIR, f'frozen_values_k{k}' + ('' if pick_by == 'wan_time' else f'_{pick_by}') + suffix)
        open(base + '.md', 'w').write(text)
        json.dump(js, open(base + '.json', 'w'), indent=2)
        log.info("saved %s.md / .json", base)
    return js, text


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets', nargs='+', help='datasets (with auto selection: the candidates; default every '
                    'dataset in g.ALL_DATASETS, else ' + ' '.join(DATASETS) + ')')
    ap.add_argument('--no-auto-datasets', action='store_true', help='use --datasets as given, no selection')
    ap.add_argument('--auto-metrics', nargs='+', choices=['mrr', 'recall', 'wan'], default=AUTO_METRICS,
                    help='metrics that must be fully shared in both pairs on the selected datasets')
    ap.add_argument('-k', type=int, default=g.K_MAIN)
    ap.add_argument('--mrr', nargs='+', type=float, help='MRR@10 values (matched within --tol) instead of the computed one')
    ap.add_argument('--recall', nargs='+', type=float, help='Recall@10 values (matched within --tol) instead of the computed one')
    ap.add_argument('--wan', nargs='+', type=float, help='WAN latencies (s/query, multiples of 0.1) instead of the computed one')
    ap.add_argument('--tol', type=float, default=TOL, help='MRR@10 / Recall@10 match window, T +/- tol on the raw score (0 = exact)')
    ap.add_argument('--tol-fallback', type=float, default=TOL_FALLBACK,
                    help='window for a method with no run within --tol (raw score; 0 = no fallback)')
    ap.add_argument('--wan-tol', type=float, default=WAN_TOL, help='WAN match window in s, W +/- tol (0 = exact)')
    ap.add_argument('--min-mrr', type=float, default=MIN_MRR, help='drop runs with MRR@10 below this (0 = no floor)')
    ap.add_argument('--pick-by', choices=PICK_BY_CHOICES, default=PICK_BY,
                    help='score freeze: pick the matching run with the lowest of this (default WAN)')
    ap.add_argument('--groups', choices=list(GROUP_SETS), default='pairs',
                    help='pairs: PACMANN vs Bin and PACMANN vs Tree (default); three: one table with all three '
                    'methods at the same value; all: both')
    ap.add_argument('--partial-datasets', nargs='+', default=[],
                    help="datasets kept even if some method has no runs there (its rows show '—'), e.g. msmarco-v2")
    ap.add_argument('--keep-dominated', action='store_true', help='keep runs that another run beats on WAN, MRR and Recall')
    args = ap.parse_args()
    TOL_FALLBACK = args.tol_fallback or None
    g.setup_logging()
    frozen_values(load_results.load_results(only_grid=False), args.datasets, args.k, groups=GROUP_SETS[args.groups],
                  suffix='' if args.groups == 'pairs' else f'_{args.groups}', mrr_targets=args.mrr,
                  recall_targets=args.recall, wan_budgets=args.wan, tol=args.tol, wan_tol=args.wan_tol,
                  min_mrr=args.min_mrr, drop_dominated=not args.keep_dominated,
                  auto_datasets=not args.no_auto_datasets, auto_metrics=args.auto_metrics,
                  pick_by=args.pick_by, partial_datasets=args.partial_datasets)
