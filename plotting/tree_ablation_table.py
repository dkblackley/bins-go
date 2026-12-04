"""
Tree ablation table (reviewer item 4): MRR@10, Recall@10 and candidate-pool recall of each PILLAR-Tree variant at
matched WAN latency, on MS MARCO, FEVER and SciFact, as a LaTeX (booktabs) table per dataset with the config and folder
behind every cell listed under it.

    python tree_ablation_table.py
    python tree_ablation_table.py --wan msmarco=0.4,0.8,1.15 scifact=0.26,0.27 --tol msmarco=0.05 scifact=0.005
    python tree_ablation_table.py --pick closest       # the run nearest each WAN target instead of the best one
    python tree_ablation_table.py --coverage           # only each variant's WAN range and run count
    RESULTS_DIR=... python tree_ablation_table.py --results /path/to/results_simulated

Runs: the treeabl_* folders (tree_ablation_grid.sh, load_results.load_tree_ablation), from g.SIMULATED_RESULTS_DIRS
unless --results is given. Variants (rows):
  clustered         (1) the tree on the index's own doc order. SciFact: the collaborator's clustered order.
                    MS MARCO / FEVER: the generic layout (data/<ds>_tree), i.e. CORPUS order. (Since 2026-12-04 the
                    main grid on MS MARCO / FEVER / NQ / msmarco-v2* runs the k-means order instead, row (1').)
  kmeans            (1') MS MARCO / FEVER only: the tree on a two-level k-means doc order (tree/make_doc_order.py)
  random            (2) the tree on a uniformly random doc order
  bm25final         (3) same fetches as (1), candidates ranked by exact BM25 of the whole query instead of cosine
  centroid          (4) no lexical tree: Stage 3 PIR of the groups of B consecutive docs whose centroids are nearest
                    the query, cosine re-rank (kmeans-centroid: on the k-means order)

Matching: for each WAN target T, a variant's cell is its run with WAN within T +/- tol that has the highest MRR@10
(--pick best, the variant's frontier at that latency), or the one closest to T (--pick closest). No run in the window:
"--" (--coverage shows what each variant spans). WAN is the online per-query WAN (all PIR rounds and bytes, 400 Mbit/s,
50 ms RTT), as in the paper. Recall@10 and candidate recall are those of the same run, not maximised separately.
MRR@10 / Recall@10 are the metadata's MRR / Recall: for bm25final, its own BM25 top 10 (main.go KeepOwnRanking).

Block-size sweep (ABL_SWEEP=bsize in tree_ablation_grid.sh): a second table per dataset, pool fixed, B grows, whole
blocks fetched (s = B, c = L). The matched-WAN table above only uses the anchor shape (ANCHOR).

Pass criterion (printed after each table): (1) beats (4) by >= 0.02 MRR@10 at every matched WAN (and kmeans vs
kmeans-centroid on MS MARCO / FEVER).
"""

import argparse
import logging
import math
import os
import sys

import globals as g
import load_results

log = logging.getLogger('tree_ablation')

DATASETS = ['msmarco', 'fever', 'scifact']
NAMES = {'msmarco': 'MS MARCO (8.8M passages, 6,980 dev queries)', 'fever': 'FEVER (5.4M docs, 6,666 test queries)',
         'scifact': 'SciFact (5,183 docs, 300 test queries)'}
# default WAN targets (s per query) and window half-widths. MS MARCO's tree spans ~0.31-1.5 s; SciFact's only
# 0.25-0.28 s (5 rounds x 50 ms dominate), so its window is narrow.
WAN_TARGETS = {'msmarco': [0.40, 0.80, 1.15], 'fever': [0.45, 0.92, 1.40], 'scifact': [0.26, 0.27]}
WAN_TOL = {'msmarco': 0.05, 'fever': 0.05, 'scifact': 0.005}
VARIANTS = ['clustered', 'kmeans', 'random', 'bm25final', 'kmeans-bm25final', 'centroid', 'kmeans-centroid']
LABELS = {
    'clustered': '(1) Tree, clustered blocks',
    'kmeans': "(1') Tree, k-means blocks",
    'random': '(2) Tree, random blocks',
    'bm25final': '(3) Tree, BM25 final ranking',
    'kmeans-bm25final': "(3') Tree, k-means, BM25 final",
    'centroid': '(4) Centroids only, no lexical tree',
    'kmeans-centroid': "(4') Centroids only, k-means",
}
# MS MARCO's main grid is not clustered (see the docstring): say so in its row
LABEL_OVERRIDE = {('msmarco', 'clustered'): '(1) Tree, corpus-order blocks',
                  ('fever', 'clustered'): '(1) Tree, corpus-order blocks'}
# the matched-WAN table's shape (B, s) and centroid group size; the block-size sweep (s = B) has its own table
ANCHOR = {'msmarco': (32, 8, 32), 'fever': (32, 8, 32), 'scifact': (16, 4, 16)}
PASS_PAIRS = [('clustered', 'centroid'), ('kmeans', 'kmeans-centroid')]
PASS_MARGIN = 0.02


def parse_kv(items, cast):
    """['msmarco=0.4,0.8', 'scifact=0.26'] -> {'msmarco': [0.4, 0.8], ...} (cast applied to each value)."""
    out = {}
    for item in items or []:
        ds, _, vals = item.partition('=')
        if not vals:
            sys.exit(f"expected dataset=value[,value...], got {item!r}")
        out[ds] = [cast(v) for v in vals.split(',') if v]
    return out


def fmt(x, nd=3):
    return '--' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{nd}f}'


def pick(runs, target, tol, how):
    inside = [r for r in runs if abs(r['wan_time'] - target) <= tol and not math.isnan(r['mrr_reranked'])]
    if not inside:
        return None
    if how == 'closest':
        return min(inside, key=lambda r: (abs(r['wan_time'] - target), -r['mrr_reranked']))
    return max(inside, key=lambda r: (r['mrr_reranked'], -abs(r['wan_time'] - target)))


def describe(r):
    if r.get('tree_mode') == 'centroid':
        return f"G={r['b']} c={r['k_candidates']} (pool {r['candidate_pool_size']:.0f} docs)"
    return (f"B{r['b']} r{r['r']} s{r['s']} L{r['L']} q{r['q']} c{r['k_candidates']} "
            f"(pool {r['candidate_pool_size']:.0f} docs)")


def table(ds, runs, targets, tol, how):
    by_var = {v: [r for r in runs if r['variant'] == v] for v in VARIANTS}
    present = [v for v in VARIANTS if by_var[v]]
    if not present:
        print(f"% {ds}: no tree ablation runs yet")
        return
    cells, notes = {}, []
    cols = 'l' + 'rrr' * len(targets)
    head = ' & '.join(rf'\multicolumn{{3}}{{c}}{{WAN $\approx$ {t:.2f}\,s}}' for t in targets)
    rules = ''.join(rf'\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(targets)))
    sub = ' & '.join(['MRR@10 & R@10 & Cand.\\,R'] * len(targets))
    lines = [r'\begin{table}[t]', r'\centering\small',
             rf'\caption{{PILLAR-Tree ablation on {NAMES.get(ds, ds)}: quality at matched online WAN latency '
             rf'($\pm${tol:g}\,s; {"best MRR@10 in the window" if how == "best" else "run closest to the target"}). '
             r'Cand.\,R = recall of the candidate pool before the final ranking.}',
             rf'\label{{tab:tree-ablation-{ds}}}',
             rf'\begin{{tabular}}{{{cols}}}', r'\toprule', rf'Variant & {head} \\', rules, rf' & {sub} \\', r'\midrule']
    for v in present:
        row = [LABEL_OVERRIDE.get((ds, v), LABELS.get(v, v))]
        for t in targets:
            r = pick(by_var[v], t, tol, how)
            cells[(v, t)] = r
            if r is None:
                row += ['--'] * 3
            else:
                row += [fmt(r['mrr_reranked']), fmt(r['recall']), fmt(r['candidate_recall'])]
                notes.append(f"%   {v:17} WAN~{t:.2f}: {r['wan_time']:.3f} s  {describe(r)}  {r['folder']}")
        lines.append(' & '.join(row) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    print('\n'.join(lines))
    print(f"% cells ({ds}): variant, target, matched WAN, config, folder")
    print('\n'.join(notes) if notes else '%   (none)')
    for a, b in PASS_PAIRS:
        if not (by_var.get(a) and by_var.get(b)):
            continue
        for t in targets:
            ra, rb = cells.get((a, t)), cells.get((b, t))
            if ra is None or rb is None:
                print(f"% PASS? {a} vs {b} at WAN~{t:.2f}: no match for {a if ra is None else b}")
                continue
            d = ra['mrr_reranked'] - rb['mrr_reranked']
            print(f"% PASS? {a} - {b} at WAN~{t:.2f}: {d:+.3f} MRR@10 -> {'PASS' if d >= PASS_MARGIN else 'FAIL'} "
                  f"(needs >= {PASS_MARGIN})")
    print()


def is_anchor(ds, r):
    B, s, G = ANCHOR.get(ds, (None, None, None))
    if B is None:
        return True
    return r['b'] == G if r.get('tree_mode') == 'centroid' else (r['b'], r['s']) == (B, s)


def is_bsize(r):
    """A run of the block-size sweep: whole blocks into the pool (s = B, c = L) or a centroid run."""
    return r.get('tree_mode') == 'centroid' or (r['s'] == r['b'] and r['k_candidates'] == r['L'])


def pool_of(r):
    return r['b'] * (r['k_candidates'] if r.get('tree_mode') == 'centroid' else r['L'])


def bsize_table(ds, runs):
    """Fixed pool P docs per query, B (docs per block) grows: MRR@10 / candidate recall per variant."""
    runs = [r for r in runs if is_bsize(r) and r['variant'] in VARIANTS]
    Bs = sorted({r['b'] for r in runs if r.get('tree_mode') != 'centroid'})
    if not Bs:
        print(f"% {ds}: no block-size sweep runs yet (ABL_SWEEP=bsize)")
        return
    pools = sorted({pool_of(r) for r in runs if r.get('tree_mode') != 'centroid'})
    cell = {(r['variant'], pool_of(r), r['b']): r for r in runs}
    lines = [r'\begin{table}[t]', r'\centering\small',
             rf'\caption{{PILLAR-Tree block-size sweep on {NAMES.get(ds, ds)}: the pool is fixed at $P$ docs per query '
             r'and the tree fetches whole blocks ($s = B$, $c = L = P/B$), so as $B$ grows fewer blocks are chosen by the '
             r'lexical tree and more of the pool is their other docs. Centroid: groups of $G = B$ docs, $P/G$ groups. '
             r'Cells: MRR@10 / candidate recall.}',
             rf'\label{{tab:tree-bsize-{ds}}}', rf'\begin{{tabular}}{{ll{"c" * len(Bs)}}}', r'\toprule',
             'Pool & Variant & ' + ' & '.join(f'$B={b}$' for b in Bs) + r' \\', r'\midrule']
    for P in pools:
        for v in VARIANTS:
            if not any((v, P, b) in cell for b in Bs):
                continue
            row = [f'{P}', LABELS.get(v, v)]
            for b in Bs:
                r = cell.get((v, P, b))
                row.append('--' if r is None else f"{fmt(r['mrr_reranked'])} / {fmt(r['candidate_recall'], 2)}")
            lines.append(' & '.join(row) + r' \\')
        lines.append(r'\midrule' if P != pools[-1] else r'\bottomrule')
    lines += [r'\end{tabular}', r'\end{table}']
    print('\n'.join(lines))
    print(f"% per-query WAN of each cell ({ds}):")
    for (v, P, b), r in sorted(cell.items(), key=lambda kv: (kv[0][1], VARIANTS.index(kv[0][0]), kv[0][2])):
        if b in Bs and P in pools:
            print(f"%   P={P:<5} {v:17} B={b:<4} WAN {r['wan_time']:.3f} s  {describe(r)}  {r['folder']}")
    print()


def coverage(ds, runs):
    print(f"% {ds}: per-query WAN range and best MRR@10 of each variant")
    for v in VARIANTS:
        rs = sorted((r for r in runs if r['variant'] == v), key=lambda r: r['wan_time'])
        if not rs:
            continue
        best = max(rs, key=lambda r: r['mrr_reranked'])
        print(f"%   {v:17} {len(rs):3} runs, WAN {rs[0]['wan_time']:.3f} .. {rs[-1]['wan_time']:.3f} s, best MRR@10 "
              f"{best['mrr_reranked']:.3f} at {best['wan_time']:.3f} s ({describe(best)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets', nargs='+', default=DATASETS)
    ap.add_argument('--wan', nargs='*', help='dataset=T1,T2,... WAN targets in s (default WAN_TARGETS)')
    ap.add_argument('--tol', nargs='*', help='dataset=tol window half-width in s (default WAN_TOL)')
    ap.add_argument('--pick', choices=['best', 'closest'], default='best')
    ap.add_argument('--results', nargs='*', help='results folders (default g.SIMULATED_RESULTS_DIRS)')
    ap.add_argument('--coverage', action='store_true', help='only print each variant\'s WAN range')
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')

    targets = {**WAN_TARGETS, **parse_kv(args.wan, float)}
    tols = {**WAN_TOL, **{k: v[0] for k, v in parse_kv(args.tol, float).items()}}
    dirs = args.results or g.SIMULATED_RESULTS_DIRS
    runs = load_results.load_tree_ablation(dirs, args.datasets)
    print(f"% tree ablation: {len(runs)} runs from {', '.join(dirs)}")
    for ds in args.datasets:
        ds_runs = [r for r in runs if r['dataset'] == ds]
        anchor = [r for r in ds_runs if is_anchor(ds, r)]
        coverage(ds, anchor)
        if not args.coverage:
            table(ds, anchor, targets.get(ds, []), tols.get(ds, 0.05), args.pick)
            bsize_table(ds, ds_runs)


if __name__ == '__main__':
    main()
