"""Search quality on real products against human ratings (CAT-6): python -m evals.search_real [--neural]

Uses the WANDS dataset in data/wands. Fetch it with: python -m shopping_assistant.wands
Queries with even ids are for choosing settings (dev); odd ids are for reporting (test).
"""
import argparse
import csv
import json
import math
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from shopping_assistant.catalog import Catalog
from shopping_assistant.models import LiveOffer
from shopping_assistant.ranking import CrossEncoderRelevance, RankRelevance, rerank
from shopping_assistant.retrieval import FastEmbedder, HashEmbedder, HybridIndex, rrf
from shopping_assistant.wands import DATA, load

GAIN = {"Exact": 1.0, "Partial": 0.5, "Irrelevant": 0.0}
POOL = 50


def ndcg(ranking: list[str], gains: dict[str, float], k: int = 10) -> float:
    dcg = sum(gains.get(p, 0.0) / math.log2(i + 2) for i, p in enumerate(ranking[:k]))
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(gains.values(), reverse=True)[:k]))
    return dcg / ideal if ideal else 0.0


def interval(diffs: list[float], rng=np.random.default_rng(0)) -> list[float]:
    a = np.array(diffs)
    means = a[rng.integers(0, len(a), (2000, len(a)))].mean(axis=1)
    return [round(float(x), 3) for x in np.percentile(means, [2.5, 97.5])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural", action="store_true")
    a = ap.parse_args()

    queries = {r["query_id"]: r["query"] for r in csv.DictReader((DATA / "query.csv").open(), delimiter="\t")}
    judged: dict[str, dict[str, float]] = defaultdict(dict)
    for r in csv.DictReader((DATA / "label.csv").open(), delimiter="\t"):
        judged[r["query_id"]][r["product_id"]] = GAIN[r["label"]]

    conn = sqlite3.connect(DATA / f"search-{'neural' if a.neural else 'hash'}.db")
    catalog = Catalog(conn)
    if not conn.execute("SELECT 1 FROM products LIMIT 1").fetchone():
        load(catalog)
    t0 = time.perf_counter()
    index = HybridIndex(conn, FastEmbedder() if a.neural else HashEmbedder())
    print("index", index.refresh(catalog), f"{time.perf_counter() - t0:.0f}s", flush=True)
    everything, products = set(index.ids), catalog.products()

    systems, took = defaultdict(dict), defaultdict(list)

    def run(name, qid, fn):
        t = time.perf_counter()
        systems[name][qid] = fn()
        took[name].append((time.perf_counter() - t) * 1000)
        return systems[name][qid]

    cross = CrossEncoderRelevance() if a.neural else None
    label = "neural" if a.neural else "hash"
    for qid, q in queries.items():
        s = run("keyword", qid, lambda: index.sparse(q, everything, 200))
        d = run(f"dense-{label}", qid, lambda: index.dense(q, everything, 200))
        h = run(f"hybrid-{label}", qid, lambda: rrf([s, d]))
        ps = [products[p] for p in h[:POOL]]
        systems[f"hybrid-{label} as shown"][qid] = [c.product.id for c in rerank(q, ps, {p.id: LiveOffer(None, {}) for p in ps}, [], RankRelevance())]
        if cross:
            def reranked():
                pool = h[:POOL]
                scores = cross.score(q, [products[p] for p in pool])
                return [p for _, p in sorted(zip(scores, pool), key=lambda x: -x[0])] + h[POOL:]
            r = run("hybrid-neural+rerank", qid, reranked)
            systems["hybrid-neural+rerank blended"][qid] = rrf([h, r], c=10)

    out = {}
    for split, keep in (("dev", 0), ("test", 1)):
        ids = [q for q in queries if int(q) % 2 == keep and any(judged[q].values())]
        hybrid = {q: ndcg(systems[f"hybrid-{label}"][q], judged[q]) for q in ids}
        base = {q: ndcg(systems["keyword"][q], judged[q]) for q in ids}
        for name, res in systems.items():
            scores = [ndcg(res[q], judged[q]) for q in ids]
            exact = [{p for p, g in judged[q].items() if g == 1} for q in ids]
            rec = [len(e & set(res[q][:POOL])) / min(len(e), POOL) for q, e in zip(ids, exact) if e]
            out.setdefault(name, {})[split] = {
                "queries": len(ids), "ndcg@10": round(float(np.mean(scores)), 3),
                "vs_keyword_95ci": interval([s - base[q] for s, q in zip(scores, ids)]),
                "vs_hybrid_95ci": interval([s - hybrid[q] for s, q in zip(scores, ids)]),
                "ndcg@4": round(float(np.mean([ndcg(res[q], judged[q], 4) for q in ids])), 3),
                "recall@50": round(float(np.mean(rec)), 3),
                "judged@10": round(float(np.mean([sum(p in judged[q] for p in res[q][:10]) / 10 for q in ids])), 2)}
        for name in took:
            out[name]["median_ms"] = round(float(np.median(took[name])), 1)
    print(json.dumps(out, indent=1))
    (Path(__file__).parent / f"results-search-{label}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
