#!/usr/bin/env python3
"""
Postings for the tree ablation's bm25final variant (pir_app -t tree -treeVariant bm25final -bm25-dir <out>).

bm25final fetches the same Stage 3 blocks as the tree, then ranks the candidates by their exact BM25 for the whole
query instead of by cosine. To score any candidate, pir_app needs every query term's postings and every doc's length;
this writes them (tree/internal/bm25/ablation.go QTermBM25 reads them):

  <out>/meta.json   {"N", "avgdl", "terms": {term: [offset, df]}, ...}
  <out>/doclen.u32  N uint32: each doc's length as Lucene's BM25 sees it (its norm, decoded: lossy above 40 terms)
  <out>/docs.i32    the postings of every query term, concatenated, internal doc IDs ascending within a term
  <out>/tfs.u16     the matching term frequencies (capped at 65535)

Terms are those of the analyzed queries file(s) the tree reads (<queries>.analyzed.json), all of them, not just the
first q: the client has its whole query when it ranks the docs it fetched. With --doc-order (tree/make_doc_order.py)
doc IDs and lengths are renumbered into that order, for a reordered tree (kmeans-bm25final).

  python tree/build_bm25_qterms.py --index indexes/scifact --queries data/scifact/queries.qrels.analyzed.json \
      --out data/scifact/abl/main/bm25
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_tree_artifacts import PostingsStream, index_stats, open_reader  # noqa: E402


def doc_lengths(rd, n):
    """Lucene's BM25 doc length of every doc: the field norm (SmallFloat.intToByte4 of the term count), decoded."""
    from pyserini.pyclass import autoclass
    MultiDocValues = autoclass("org.apache.lucene.index.MultiDocValues")
    SmallFloat = autoclass("org.apache.lucene.util.SmallFloat")
    no_more = autoclass("org.apache.lucene.search.DocIdSetIterator").NO_MORE_DOCS
    table = np.array([SmallFloat.byte4ToInt(b if b < 128 else b - 256) for b in range(256)], dtype=np.int64)
    dl = np.zeros(n, dtype=np.uint32)
    nv = MultiDocValues.getNormValues(rd.reader, "contents")
    if nv is None:
        sys.exit("the index has no norms for 'contents': can't get BM25 doc lengths")
    nxt, val = nv.nextDoc, nv.longValue
    d = nxt()
    while d != no_more:
        dl[d] = table[int(val()) & 0xFF]
        d = nxt()
    return dl


def worker(job):
    index, terms, part, new_pos_path = job
    rd = open_reader(index)
    stream = PostingsStream(rd)
    new_pos = np.load(new_pos_path, mmap_mode="r") if new_pos_path else None
    dfs = []
    with open(part + ".docs", "wb") as fd, open(part + ".tfs", "wb") as ft:
        for t in terms:
            got = stream.get(t)
            if got is None:
                continue
            docs, tfs = got
            if new_pos is not None:
                docs = np.asarray(new_pos[docs], dtype=np.int64)
                o = np.argsort(docs, kind="stable")
                docs, tfs = docs[o], tfs[o]
            fd.write(docs.astype("<i4").tobytes())
            ft.write(np.minimum(tfs, 65535).astype("<u2").tobytes())
            dfs.append((t, int(docs.size)))
    return dfs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True, help="Lucene index of the base tree run")
    ap.add_argument("--queries", nargs="+", required=True, help="analyzed queries JSON file(s) (list of {id, terms})")
    ap.add_argument("--out", required=True)
    ap.add_argument("--doc-order", default=None, help="doc_order.npy: write doc IDs / lengths in that order")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if os.path.exists(f"{args.out}/meta.json") and not args.force:
        print(f"{args.out}/meta.json exists (--force to rebuild)")
        return
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    terms = set()
    for qf in args.queries:
        for q in json.load(open(qf)):
            terms.update(q["terms"])
    terms = sorted(terms)
    rd = open_reader(args.index)
    n, avgdl = index_stats(rd)
    print(f"N={n:,} avgdl={avgdl:.3f}, {len(terms):,} distinct query terms from {len(args.queries)} file(s)", flush=True)

    new_pos_path = None
    order = None
    if args.doc_order:
        order = np.load(args.doc_order)
        if len(order) != n:
            sys.exit(f"{args.doc_order} has {len(order):,} entries, the index {n:,} docs")
        new_pos = np.empty(n, dtype=np.int64)
        new_pos[order] = np.arange(n, dtype=np.int64)
        new_pos_path = f"{args.out}/_new_pos.npy"
        np.save(new_pos_path, new_pos)
        del new_pos

    dl = doc_lengths(rd, n)
    if order is not None:
        dl = dl[order]
    dl.tofile(f"{args.out}/doclen.u32")
    print(f"doc lengths: {time.time() - t0:.0f}s (mean of the decoded norms {dl.mean():.2f}, exact avgdl {avgdl:.2f})",
          flush=True)

    W = max(1, min(args.workers, len(terms)))
    jobs = [(args.index, terms[w::W], f"{args.out}/_part{w:03d}", new_pos_path) for w in range(W)]
    if W == 1:
        res = [worker(jobs[0])]
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(W) as pool:
            res = pool.map(worker, jobs)

    index_terms, off = {}, 0
    with open(f"{args.out}/docs.i32", "wb") as fd, open(f"{args.out}/tfs.u16", "wb") as ft:
        for (_, _, part, _), dfs in zip(jobs, res):
            for name, dst in ((".docs", fd), (".tfs", ft)):
                with open(part + name, "rb") as src:
                    while True:
                        b = src.read(64 << 20)
                        if not b:
                            break
                        dst.write(b)
                os.remove(part + name)
            for t, df in dfs:
                index_terms[t] = [off, df]
                off += df
    if new_pos_path:
        os.remove(new_pos_path)
    meta = {"N": n, "avgdl": avgdl, "postings": off, "index": os.path.abspath(args.index),
            "queries": [os.path.abspath(q) for q in args.queries],
            "doc_order": os.path.abspath(args.doc_order) if args.doc_order else None,
            "missing_terms": len(terms) - len(index_terms), "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "terms": index_terms}
    json.dump(meta, open(f"{args.out}/meta.json.tmp", "w"))
    os.replace(f"{args.out}/meta.json.tmp", f"{args.out}/meta.json")
    print(f"{len(index_terms):,} terms with postings ({len(terms) - len(index_terms):,} not in the index), "
          f"{off:,} postings, {time.time() - t0:.0f}s. Done: {args.out}")


if __name__ == "__main__":
    main()
