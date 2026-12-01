"""
Exact dense retrieval with the corpus embeddings stored at lower precision: what "download all embeddings, search
locally" loses in quality when the client keeps int8 (or float16) embeddings instead of float32.

    python dense_precision.py --datasets msmarco scifact --dataset-root ../datasets
    python dense_precision.py --datasets msmarco --precisions float32 int8 --out baselines_out

For each precision the corpus embeddings are quantised and de-quantised, then searched exactly (cosine, the same
chunked search as baselines.py) with float32 queries: asymmetric search, what a client holding quantised embeddings
would run. int8 = symmetric per-dimension scalar quantisation, scale_d = max |x_d| / 127, stored as int8 (+ 192
float32 scales, negligible). float16 = a plain cast. Metrics match baselines.py / main.go (MRR@k, Recall@k over the
queries with qrels). Writes <out>/<dataset>_dense_precision.json, read by plotting/reviewer_tables.py (Table 1).

Paths and helpers come from baselines.py (its DATASETS, else cmd/plain_baselines' generic layout). BM25 is not run,
so pyserini isn't needed. MS MARCO and bigger: run it on hopper (run_dense_precision.slurm), not on a desktop; it
memory-maps the whole embedding file (11 GB resident on MS MARCO 8.8M).
"""

import argparse
import json
import logging
import os
import time

import numpy as np

import baselines as b

log = logging.getLogger('dense_precision')

BYTES = {'float32': 4, 'float16': 2, 'int8': 1}


def quantise(chunk, precision, scale=None):
    """chunk (rows x dim, float32) as the client would hold it, de-quantised back to float32"""
    if precision == 'float32':
        return chunk
    if precision == 'float16':
        return chunk.astype(np.float16).astype(np.float32)
    if precision == 'int8':
        q = np.clip(np.rint(chunk / scale), -127, 127).astype(np.int8)
        return q.astype(np.float32) * scale
    raise ValueError(precision)


def int8_scale(doc_vecs, chunk=1_000_000):
    """per-dimension max |x| / 127 over the whole corpus (one pass, chunked)"""
    m = np.zeros(doc_vecs.shape[1], dtype=np.float32)
    for s in range(0, doc_vecs.shape[0], chunk):
        m = np.maximum(m, np.abs(np.asarray(doc_vecs[s:s + chunk], dtype=np.float32)).max(axis=0))
    m[m == 0] = 1
    return m / 127.0


class Quantised:
    """doc_vecs[...] returns de-quantised float32 rows, so baselines.dense_search can run unchanged"""

    def __init__(self, vecs, precision, scale):
        self.vecs, self.precision, self.scale, self.shape = vecs, precision, scale, vecs.shape

    def __getitem__(self, idx):
        return quantise(np.asarray(self.vecs[idx], dtype=np.float32), self.precision, self.scale)


def dataset_paths(root, name):
    """baselines.py's DATASETS entry, else the generic layout of cmd/plain_baselines (nq, fever, msmarco-v2*, ...)"""
    if name in b.DATASETS:
        return b.dataset_paths(root, name)
    d = os.path.join(root, name)
    return {'corpus': f'{d}/corpus.jsonl', 'queries': f'{d}/queries.jsonl', 'qrels': f'{d}/qrels/test.tsv',
            'corpus_vec': f'{d}/{name}_corpus_embed_f32.npy', 'query_vec': f'{d}/{name}_query_embed_f32.npy'}


def run(args, name):
    paths = dataset_paths(args.dataset_root, name)
    queries = b.load_queries(paths['queries'])
    qrels = b.load_qrels(paths['qrels'])
    rows = {qid: i for i, (qid, _) in enumerate(queries)}
    qids = [q for q, _ in queries if qrels.get(q)]
    doc_vecs = np.load(paths['corpus_vec'], mmap_mode='r')
    query_vecs = np.load(paths['query_vec'], mmap_mode='r')
    doc_ids = b.load_corpus_ids(paths['corpus'], paths['corpus_vec'])
    if len(doc_ids) != doc_vecs.shape[0]:
        raise SystemExit(f"{name}: {len(doc_ids)} doc IDs but {doc_vecs.shape[0]} embedding rows")
    q = b.normalise_rows(query_vecs[[rows[x] for x in qids]])
    scale = int8_scale(doc_vecs) if 'int8' in args.precisions else None
    out = {'dataset': name, 'num_queries': len(qids), 'num_docs': int(doc_vecs.shape[0]), 'dim': int(doc_vecs.shape[1]),
           'k': args.k, 'quantisation': 'int8: symmetric per-dimension scalar (max|x_d|/127); queries float32'}
    for prec in args.precisions:
        t = time.time()
        idx, _ = b.dense_search(Quantised(doc_vecs, prec, scale), q, args.k)
        res = {qid: [doc_ids[j] for j in idx[i]] for i, qid in enumerate(qids)}
        m = b.evaluate(res, qrels, qids, args.k)
        m['GB'] = doc_vecs.shape[0] * doc_vecs.shape[1] * BYTES[prec] / 2 ** 30
        out[prec] = m
        log.info("%s %s: MRR@%d %.4f Recall@%d %.4f (%.0fs)", name, prec, args.k, m['MRR'], args.k, m['Recall'],
                 time.time() - t)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f'{name}_dense_precision.json')
    json.dump(out, open(path, 'w'), indent=2)
    log.info("wrote %s", path)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset-root', default='../datasets')
    ap.add_argument('--datasets', nargs='+', default=['msmarco', 'scifact'])
    ap.add_argument('--precisions', nargs='+', default=['float32', 'float16', 'int8'], choices=list(BYTES))
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--out', default='baselines_out')
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
    for name in args.datasets:
        out = run(args, name)
        print(name, {p: (out[p]['MRR'], out[p]['Recall'], round(out[p]['GB'], 2)) for p in args.precisions})


if __name__ == '__main__':
    main()
