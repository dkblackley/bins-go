"""
Per-query statistics computed next to the results, written back into each run's metadata.json, so the reviewer
tables (plotting/reviewer_tables.py) only need metadata.json locally, not the per-query results*.json.

    python query_stats.py                                    # every k10 run under the default roots
    python query_stats.py --datasets msmarco scifact --workers 16
    python query_stats.py --roots /scratch/dblackle/results_simulated --force
    sbatch run_query_stats.slurm                             # the same on a compute node (see that file)

For every <root>/<folder> (also <root>/h3_lf*/<folder>) of bins / tree / pacmann / tiptoe / coeus at k=10 that has a
metadata.json and its ranking files, against the dataset's qrels (the same files main.go and confidence.py use):

  QS_NumScored                 queries with qrels (the ones MRR / Recall average over)
  QS_MRR, QS_MRR_CI95Lo/Hi     MRR@10 recomputed from the per-query lists, and its 95% percentile bootstrap CI
                               (2000 resamples, seed 0, as plotting/confidence.py)
  QS_Recall, QS_Recall_CI95Lo/Hi   the same for Recall@10
  QS_Stale                     "true" when QS_MRR differs from metadata's MRR by more than 0.005 (the lists are from
                               another run than the metadata): reviewer_tables.py then ignores these keys
  QS_RecallBM25Rank1to10 / 11to1000 / Over1000, QS_NBM25Rank...   Recall@10 over the queries whose first relevant doc
                               is at that BM25 rank (needs <ranks-dir>/<dataset>_bm25_gold_rank.tsv from
                               cmd/plain_baselines -dump-ranks); skipped when there is no such file
  QS_Version, QS_SourceMTime   what was computed from what; a run is skipped next time unless its ranking file
                               changed, the version changed, or --force

Ranking files: MRR from results_reRank.json, except Tiptoe / Coeus, whose MRR is their own returned list
(results.json, plotting's MRR_FROM_PRE_RERANK); Recall always from results_reRank.json.

With --sidecar-datasets (default scifact), also writes <folder>/query_scores.json = {"qids": [...], "rr": [...],
"recall": [...]} (4 dp) for those datasets: reviewer_tables.py's held-out selection and paired tests need every
config's per-query scores, and these files are small (300 queries on SciFact).

metadata.json is rewritten atomically (temp file + rename) with every existing key kept; folders whose
metadata.json changed in the last --min-age seconds (a job may still be writing it) are skipped.
"""

import argparse
import glob
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

VERSION = '1'
K = 10
ROOTS = ['/scratch/dblackle/results_simulated', '/scratch/dblackle/results']
DATASETS_ROOT = os.environ.get('DATASETS_ROOT', '/scratch/dblackle/datasets')
# as plotting/globals.py QRELS_FILES (relative to DATASETS_ROOT); others: <dataset>/qrels/test.tsv
QRELS_FILES = {'msmarco': 'msmarco/qrels/qrels.dev.tsv', 'scifact': 'scifact/qrels/test.tsv'}
PRE_RERANK_MRR = {'tiptoe', 'coeus'}
NAME = re.compile(r'^(bins|tree|pacmann|tiptoe|coeus)_(?:vec\d_|text_|grid_)?([a-z0-9-]+?)_(?:k10_|c\d|b\d)')
BUCKETS = [('1to10', 1, 10), ('11to1000', 11, 1000), ('Over1000', 1001, None)]
BOOT, SEED, STALE_TOL = 2000, 0, 0.005

_QRELS, _RANKS = {}, {}


def qrels(dataset):
    if dataset not in _QRELS:
        path = os.path.join(DATASETS_ROOT, QRELS_FILES.get(dataset, f'{dataset}/qrels/test.tsv'))
        rel = defaultdict(set)
        if os.path.exists(path):
            for line in open(path):
                p = line.split()
                if len(p) < 3:
                    continue
                qid, doc, score = (p[0], p[2], p[3]) if len(p) > 3 else (p[0], p[1], p[2])
                if score.lstrip('-').isdigit() and int(score) > 0:
                    rel[qid].add(doc)
        _QRELS[dataset] = dict(rel) if rel else None
    return _QRELS[dataset]


def ranks(dataset, ranks_dir):
    if dataset not in _RANKS:
        path = os.path.join(ranks_dir, f'{dataset}_bm25_gold_rank.tsv') if ranks_dir else ''
        out = None
        if path and os.path.exists(path):
            out = {}
            for line in open(path):
                p = line.rstrip('\n').split('\t')
                if len(p) >= 2 and p[1].lstrip('-').isdigit():
                    out[p[0]] = int(p[1])
        _RANKS[dataset] = out
    return _RANKS[dataset]


def interval(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()), float(x.mean())
    rng = np.random.default_rng(SEED)
    means = np.empty(BOOT)
    chunk = max(1, 2_000_000 // len(x))
    for s in range(0, BOOT, chunk):
        e = min(BOOT, s + chunk)
        means[s:e] = x[rng.integers(0, len(x), size=(e - s, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def scores(lists, rel, qids, key):
    if key == 'rr':
        return [next((1.0 / (i + 1) for i, d in enumerate(lists.get(q, [])) if d in rel[q]), 0.0) for q in qids]
    return [len(set(lists.get(q, [])) & rel[q]) / len(rel[q]) for q in qids]


def process(task):
    """one folder -> (folder, status)"""
    path, method, dataset, args = task
    meta_p = os.path.join(path, 'metadata.json')
    try:
        if time.time() - os.path.getmtime(meta_p) < args['min_age']:
            return path, 'too new'
        rr_file = os.path.join(path, 'results.json' if method in PRE_RERANK_MRR else 'results_reRank.json')
        rc_file = os.path.join(path, 'results_reRank.json')
        if not (os.path.exists(rr_file) and os.path.exists(rc_file)):
            return path, 'no ranking files'
        meta = json.load(open(meta_p))
        src = f'{os.path.getmtime(rr_file):.0f}/{os.path.getmtime(rc_file):.0f}'
        if not args['force'] and meta.get('QS_Version') == VERSION and meta.get('QS_SourceMTime') == src \
                and (meta.get('QS_RecallBM25Rank1to10') is not None or ranks(dataset, args['ranks_dir']) is None):
            return path, 'up to date'
        rel = qrels(dataset)
        if not rel:
            return path, 'no qrels'
        lr = json.load(open(rr_file))
        lc = lr if rc_file == rr_file else json.load(open(rc_file))
        # the queries this run was asked (its lists' keys) that have qrels; MS MARCO's qrels cover more than the run
        qids = sorted(q for q in set(lr) | set(lc) if rel.get(q)) if dataset != 'scifact' else sorted(rel)
        if not qids:
            return path, 'no scored queries'
        rr, rc = scores(lr, rel, qids, 'rr'), scores(lc, rel, qids, 'recall')
        m_rr, m_rc = float(np.mean(rr)), float(np.mean(rc))
        lo, hi = interval(rr)
        rlo, rhi = interval(rc)
        try:
            stale = abs(m_rr - float(meta.get('MRRPreReRank' if method in PRE_RERANK_MRR else 'MRR'))) > STALE_TOL
        except (TypeError, ValueError):
            stale = False
        meta.update({'QS_Version': VERSION, 'QS_SourceMTime': src, 'QS_NumScored': str(len(qids)),
                     'QS_MRR': f'{m_rr:.6f}', 'QS_MRR_CI95Lo': f'{lo:.6f}', 'QS_MRR_CI95Hi': f'{hi:.6f}',
                     'QS_Recall': f'{m_rc:.6f}', 'QS_Recall_CI95Lo': f'{rlo:.6f}', 'QS_Recall_CI95Hi': f'{rhi:.6f}',
                     'QS_Stale': 'true' if stale else 'false'})
        rk = ranks(dataset, args['ranks_dir'])
        if rk:
            rc_by_q = dict(zip(qids, rc))
            for tag, a, b in BUCKETS:
                qs = [q for q in qids if q in rk and ((rk[q] == 0 or rk[q] > 1000) if b is None else a <= rk[q] <= b)]
                meta[f'QS_NBM25Rank{tag}'] = str(len(qs))
                meta[f'QS_RecallBM25Rank{tag}'] = f'{np.mean([rc_by_q[q] for q in qs]):.6f}' if qs else 'nan'
        tmp = meta_p + '.qs_tmp'
        with open(tmp, 'w') as fh:
            json.dump(meta, fh, indent=2, sort_keys=True)
        os.replace(tmp, meta_p)
        if dataset in args['sidecar']:
            with open(os.path.join(path, 'query_scores.json'), 'w') as fh:
                json.dump({'qids': qids, 'rr': [round(x, 4) for x in rr], 'recall': [round(x, 4) for x in rc]}, fh)
        return path, 'stale lists' if stale else 'written'
    except Exception as err:   # one bad folder must not stop the sweep
        return path, f'error: {type(err).__name__}: {err}'


def folders(roots, datasets):
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, '*')) + glob.glob(os.path.join(root, 'h3_lf*', '*'))):
            name = os.path.basename(path)
            m = NAME.match(name)
            if not m or '_k100' in name or not os.path.exists(os.path.join(path, 'metadata.json')):
                continue
            if datasets and m.group(2) not in datasets:
                continue
            yield path, m.group(1), m.group(2)


def main():
    global DATASETS_ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--roots', nargs='+', default=ROOTS)
    ap.add_argument('--datasets', nargs='*', help='only these (default: every dataset)')
    ap.add_argument('--dataset-root', default=DATASETS_ROOT, help='where <dataset>/qrels/ live')
    ap.add_argument('--ranks-dir', default='baselines_out', help='where <dataset>_bm25_gold_rank.tsv live ('
                    'cmd/plain_baselines -dump-ranks); missing = no BM25-rank buckets')
    ap.add_argument('--sidecar-datasets', nargs='*', default=['scifact'])
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1)))
    ap.add_argument('--min-age', type=float, default=600, help='skip metadata.json changed in the last N seconds')
    ap.add_argument('--force', action='store_true', help='recompute even when up to date')
    ap.add_argument('--dry-run', action='store_true', help='only count the folders it would look at')
    args = ap.parse_args()
    DATASETS_ROOT = args.dataset_root
    tasks = [(p, m, d, {'force': args.force, 'min_age': args.min_age, 'ranks_dir': args.ranks_dir,
                        'sidecar': set(args.sidecar_datasets)}) for p, m, d in folders(args.roots, args.datasets)]
    print(f'{len(tasks)} run folders under {", ".join(args.roots)}; qrels from {DATASETS_ROOT}; ranks from '
          f'{args.ranks_dir}', flush=True)
    for d in sorted({t[2] for t in tasks}):
        print(f'  {d}: BM25-rank buckets ' + ('yes' if ranks(d, args.ranks_dir) else
              f'no ({args.ranks_dir}/{d}_bm25_gold_rank.tsv not there)'), flush=True)
    if args.dry_run:
        return
    status = defaultdict(int)
    errors = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (path, st) in enumerate(pool.map(process, tasks, chunksize=8), 1):
            status[st.split(':')[0]] += 1
            if st.startswith('error'):
                errors.append(f'{path}: {st}')
            if i % 500 == 0:
                print(f'  {i}/{len(tasks)} {dict(status)}', flush=True)
    print('done:', dict(status))
    for e in errors[:30]:
        print(' ', e)
    sys.exit(1 if errors else 0)


if __name__ == '__main__':
    main()
