#!/usr/bin/env python3
"""
Doc orders for the tree ablation (tree_ablation_grid.sh, datasets/prep_tree_ablation.sh).

The tree's leaf blocks are runs of B consecutive internal doc IDs, so the doc order decides which docs share a block.
This writes a new order as doc_order.npy: int64 [N], entry j = the base index's internal doc ID that goes to position j.
build_tree_artifacts.py --doc-order then builds the Stage 1 / 2 DBs, docmap and Stage 3 embeddings in that order, and
build_bm25_qterms.py --doc-order the bm25final postings.

  random   a uniformly random permutation (--seed): blocks share nothing but chance
  kmeans   two-level spherical k-means on the Stage 3 embeddings: ~sqrt(N / cluster) top clusters, each split into
           clusters of ~--cluster-size docs. Top clusters, and the clusters inside each, are chained greedily by centroid
           similarity (each next one is the most similar not yet placed), docs keep their base order within a
           cluster. So a leaf block is (mostly) one cluster and neighbouring blocks, i.e. the tree's upper levels, hold
           similar clusters.

  python tree/make_doc_order.py --mode random --docmap data/scifact_tree/index_scifact/docmap.bin \
      --out data/scifact_tree/abl/random
  python tree/make_doc_order.py --mode kmeans --docmap data/msmarco_tree/index_msmarco/docmap.bin \
      --embed data/msmarco_tree/stage3_doc.npy --embed-ids data/msmarco_tree/stage3_doc.npy.ids --out data/msmarco_tree/abl/kmeans

Embeddings are matched to internal doc IDs the way the tree's Stage 3 does it (docmap entry -> row of that external ID
in --embed-ids, through --block-perm if the base run uses one).
"""
import argparse
import json
import math
import os
import time

import numpy as np


def load_docmap(path):
    return np.fromfile(path, dtype="<u8")


def physical_rows(logical, n_rows, block_perm):
    """Stage3Reranker.physicalDocIndex: logical row -> row in the (block-shuffled) embedding file."""
    if not block_perm:
        return logical
    perm = np.asarray(json.load(open(block_perm)), dtype=np.int64)
    per = (n_rows + len(perm) - 1) // len(perm)
    return perm[logical // per] * per + logical % per


def embedding_rows(docmap, embed, ids_path, block_perm):
    """Row of every internal doc ID's embedding in `embed` (-1 if it has none)."""
    with open(ids_path) as f:
        pos = {l.rstrip("\n"): i for i, l in enumerate(f) if l.strip()}
    logical = np.fromiter((pos.get(str(int(e)), -1) for e in docmap), dtype=np.int64, count=len(docmap))
    Y = np.load(embed, mmap_mode="r")
    rows = np.full(len(docmap), -1, dtype=np.int64)
    ok = logical >= 0
    rows[ok] = physical_rows(logical[ok], Y.shape[0], block_perm)
    return Y, rows


def load_unit_embeddings(Y, rows, chunk=1_000_000):
    """float32 [N, D] in internal-doc order, unit length (zero rows for docs without an embedding)."""
    X = np.zeros((len(rows), Y.shape[1]), dtype=np.float32)
    for a in range(0, len(rows), chunk):
        r = rows[a:a + chunk]
        ok = r >= 0
        blk = np.zeros((len(r), Y.shape[1]), dtype=np.float32)
        if ok.any():
            idx = r[ok]
            o = np.argsort(idx)                     # sorted reads from the mmap, then put back
            got = np.asarray(Y[idx[o]], dtype=np.float32)
            tmp = np.empty_like(got)
            tmp[o] = got
            blk[ok] = tmp
        n = np.linalg.norm(blk, axis=1, keepdims=True)
        X[a:a + chunk] = blk / np.where(n > 0, n, 1)
    return X


def spherical_kmeans(X, k, seed, niter):
    """(unit centroids [k, D], assignment [n]) with faiss; k is clipped to n."""
    import faiss
    k = max(1, min(k, len(X)))
    if k == 1:
        c = X.mean(axis=0, keepdims=True)
        return c / max(np.linalg.norm(c), 1e-12), np.zeros(len(X), dtype=np.int64)
    km = faiss.Kmeans(X.shape[1], k, niter=niter, seed=seed, spherical=True, verbose=False,
                      max_points_per_centroid=256)
    km.train(X)
    _, a = km.index.search(X, 1)
    return km.centroids, a[:, 0].astype(np.int64)


def greedy_chain(C):
    """Order of the rows of C (unit vectors): start at 0, then always the most similar row not yet placed."""
    n = len(C)
    if n <= 2:
        return list(range(n))
    left = np.ones(n, dtype=bool)
    order, cur = [0], 0
    left[0] = False
    S = C @ C.T if n <= 20000 else None
    for _ in range(n - 1):
        sims = S[cur] if S is not None else C @ C[cur]
        sims = np.where(left, sims, -np.inf)
        cur = int(np.argmax(sims))
        order.append(cur)
        left[cur] = False
    return order


def kmeans_order(X, cluster_size, seed, niter):
    n = len(X)
    k_total = max(1, math.ceil(n / cluster_size))
    k_top = max(1, round(math.sqrt(k_total)))
    t0 = time.time()
    C_top, a_top = spherical_kmeans(X, k_top, seed, niter)
    print(f"  top level: {k_top} clusters in {time.time() - t0:.0f}s", flush=True)
    out, n_clusters = [], 0
    for top in greedy_chain(C_top):
        members = np.flatnonzero(a_top == top)          # ascending = base order
        if members.size == 0:
            continue
        k = max(1, math.ceil(members.size / cluster_size))
        C, a = spherical_kmeans(X[members], k, seed, niter)
        n_clusters += k
        for c in greedy_chain(C):
            out.append(members[a == c])
    order = np.concatenate(out)
    print(f"  {n_clusters} clusters of ~{n / max(n_clusters, 1):.0f} docs in {time.time() - t0:.0f}s", flush=True)
    return order


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["random", "kmeans"], required=True)
    ap.add_argument("--docmap", required=True, help="docmap.bin of the base index (N uint64: internal -> external ID)")
    ap.add_argument("--out", required=True, help="folder for doc_order.npy (+ doc_order.json)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--embed", help="kmeans: the base run's Stage 3 doc embeddings (.npy)")
    ap.add_argument("--embed-ids", help="kmeans: their .ids file (one external ID per row)")
    ap.add_argument("--block-perm", default="", help="kmeans: the base run's block permutation JSON, if any")
    ap.add_argument("--cluster-size", type=int, default=256, help="kmeans: docs per (bottom-level) cluster")
    ap.add_argument("--niter", type=int, default=20)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    dst = os.path.join(args.out, "doc_order.npy")
    if os.path.exists(dst) and not args.force:
        print(f"{dst} exists (--force to rebuild)")
        return
    os.makedirs(args.out, exist_ok=True)
    docmap = load_docmap(args.docmap)
    n = len(docmap)
    info = {"mode": args.mode, "N": n, "seed": args.seed, "docmap": os.path.abspath(args.docmap),
            "built": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if args.mode == "random":
        order = np.random.default_rng(args.seed).permutation(n).astype(np.int64)
    else:
        if not (args.embed and args.embed_ids):
            ap.error("--mode kmeans needs --embed and --embed-ids")
        Y, rows = embedding_rows(docmap, args.embed, args.embed_ids, args.block_perm)
        missing = int((rows < 0).sum())
        print(f"kmeans on {n:,} docs ({missing:,} without an embedding), cluster size {args.cluster_size}", flush=True)
        X = load_unit_embeddings(Y, rows)
        order = kmeans_order(X, args.cluster_size, args.seed, args.niter)
        info.update(cluster_size=args.cluster_size, niter=args.niter, missing_embeddings=missing,
                    embed=os.path.abspath(args.embed))
    assert len(order) == n and np.array_equal(np.sort(order), np.arange(n)), "not a permutation"
    np.save(dst + ".tmp.npy", order)
    os.replace(dst + ".tmp.npy", dst)
    json.dump(info, open(os.path.join(args.out, "doc_order.json"), "w"), indent=1)
    print(f"wrote {dst} ({args.mode}, N={n:,})")


if __name__ == "__main__":
    main()
