"""
Fixed-MRR@10 sweep: for every target T in a range, each method's lowest-WAN config at that MRR@10, on every
dataset, to find the targets where PILLAR-Bin / PILLAR-Tree vs PACMANN / Tiptoe / Coeus tell the same story
everywhere. Runs are loaded exactly as in working_rebuttal.py (same CONFIG: storage filter, Tiptoe token, MIN_MRR).

    python mrr_sweep.py                                  # T = 0.05 .. 0.25, filter off
    python mrr_sweep.py --from 0.10 --to 0.20 --show 0.10 0.16
    python mrr_sweep.py --tol 0.005 --storage-filter on

Rule: the lowest-WAN config whose MRR@10 matches T (frozen_values.matching: within T +/- TOL = 0.005, --tol;
a method with nothing there falls back to +/- 0.01; both on the raw score). A method with no config in either window
shows '—' with its best MRR@10.

Writes figures/mrr_sweep_k<K>[_tol<TOL>][_filter_on].md.
"""

import argparse
import os

import globals as g
import frozen_values as fv
import working_rebuttal as wr

DATASETS = ['msmarco', 'scifact', 'fever', 'nq']
METHODS = ['bins', 'tree', 'pacmann', 'tiptoe', 'coeus']
BASE = ['pacmann', 'tiptoe', 'coeus']
L = wr.L
D = {'msmarco': 'MS MARCO', 'scifact': 'SciFact', 'fever': 'FEVER', 'nq': 'NQ'}


def picks(R, T, tol):
    out = {}
    for d in DATASETS:
        for m in METHODS:
            rs = R.get(m, d)
            ok = fv.matching(rs, T, 'mrr', tol)[0]
            best = max(rs, key=lambda r: r['mrr']) if rs else None
            out[(d, m)] = (min(ok, key=lambda r: (r['wan_time'], -r['mrr'])) if ok else None, best)
    return out


def wins(p, d, m, against):
    r = p[(d, m)][0]
    others = [p[(d, b)][0] for b in against if p[(d, b)][0]]
    return r is not None and all(r['wan_time'] < o['wan_time'] for o in others)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--from', dest='lo', type=float, default=0.05)
    ap.add_argument('--to', dest='hi', type=float, default=0.25)
    ap.add_argument('--tol', type=float, default=wr.TOL, help='match window T +/- tol (falls back to +/- 0.01)')
    ap.add_argument('--storage-filter', choices=['off', 'on'], default=wr.STORAGE_FILTER)
    ap.add_argument('--show', nargs='*', type=float, help='targets to print as a per-method WAN table '
                    '(default: the highest T every method has a config at on every dataset)')
    args = ap.parse_args()
    g.setup_logging()
    R = wr.Runs(wr.load([args.storage_filter], [])[args.storage_filter])
    ts = [x / 100 for x in range(fv.rkey(args.lo), fv.rkey(args.hi) + 1)]
    P = {T: picks(R, T, args.tol) for T in ts}
    f2 = fv.r2
    out = [f'# Fixed-MRR@10 sweep (k={wr.K}, MRR@10 within T ± {args.tol:g}, client-storage filter {args.storage_filter}, '
           f"Tiptoe token {'in' if wr.TIPTOE_TOKEN else 'out of'} its WAN)", '',
           'Best MRR@10 of each method: ' + '; '.join(
               f"{D[d]} " + ', '.join(f"{L(m)} {f2(P[ts[0]][(d, m)][1]['mrr']) if P[ts[0]][(d, m)][1] else 'n/a'}"
                                      for m in METHODS) for d in DATASETS), '',
           '## Where the story holds', '',
           '| T | method-dataset pairs at T | Bin fastest of all | Tree beats Tiptoe + Coeus | Tree beats PACMANN | no config at T |',
           '|---|---|---|---|---|---|']
    full = []
    for T in ts:
        p = P[T]
        miss = [f'{L(m)} {D[d]}' for d in DATASETS for m in METHODS if p[(d, m)][0] is None]
        n = len(DATASETS) * len(METHODS) - len(miss)
        yn = lambda m, ag: (lambda bad: 'yes' if not bad else 'no: ' + ', '.join(bad))(
            [D[d] for d in DATASETS if not wins(p, d, m, ag)])
        out.append(f"| {T:.2f} | {n}/{len(DATASETS) * len(METHODS)} | {yn('bins', ['tree'] + BASE)} | "
                   f"{yn('tree', ['tiptoe', 'coeus'])} | {yn('tree', ['pacmann'])} | {', '.join(miss) or '-'} |")
        if not miss:
            full.append(T)
    show = args.show if args.show is not None else full[-1:]
    for T in show:
        p = P.get(T) or picks(R, T, args.tol)
        out += ['', f'## WAN (s/query) at MRR@10 = {T:.2f} ± {args.tol:g}  '
                     '(MRR@10 of the pick in brackets; config below)', '',
                '| Method | ' + ' | '.join(D[d] for d in DATASETS) + ' |', '|---' * (len(DATASETS) + 1) + '|']
        for m in METHODS:
            cells = []
            for d in DATASETS:
                r, best = p[(d, m)]
                c = f"— (max {f2(best['mrr'])})" if r is None else f"{r['wan_time']:.2f} ({f2(r['mrr'])})"
                if r is not None and m in ('bins', 'tree') and wins(p, d, m, BASE):
                    c = f'**{c}**'
                cells.append(c)
            out.append(f'| {L(m)} | ' + ' | '.join(cells) + ' |')
        out += [''] + [f"- {D[d]}: " + '; '.join(f"{L(m)} `{p[(d, m)][0]['config']}`" for m in METHODS if p[(d, m)][0])
                       for d in DATASETS]
    out += ['', '## Full sweep: WAN (MRR@10 of the pick)', '',
            '| Dataset | Method | ' + ' | '.join(f'{T:.2f}' for T in ts) + ' |', '|---' * (2 + len(ts)) + '|']
    for d in DATASETS:
        for m in METHODS:
            row = []
            for T in ts:
                r, best = P[T][(d, m)]
                row.append('—' if r is None else f"{r['wan_time']:.2f} ({f2(r['mrr'])})")
            out.append(f'| {D[d]} | {L(m)} | ' + ' | '.join(row) + ' |')
    text = '\n'.join(out) + '\n'
    print(text)
    os.makedirs(g.FIGURE_DIR, exist_ok=True)
    path = os.path.join(g.FIGURE_DIR, f'mrr_sweep_k{wr.K}' + ('' if args.tol == wr.TOL else f'_tol{args.tol:g}')
                        + ('_filter_on' if args.storage_filter == 'on' else '') + '.md')
    open(path, 'w').write(text)
    print(f'saved {path}')


if __name__ == '__main__':
    main()
