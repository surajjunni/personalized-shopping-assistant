"""Hybrid retrieval: BM25 + dense vectors fused with RRF, over a pre-filtered id set."""
from __future__ import annotations

import hashlib
import re
import sqlite3
from typing import Protocol

import numpy as np

from .catalog import Catalog
from .models import Product

STOP = set("a an and are any for from i in is it me my of on or please show some something that the to want need with "
           "looking find get buy good best nice you have do can am im id like would made".split())


def tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        out.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


def index_text(p: Product) -> str:
    # No price or stock: those go stale the moment they are embedded.
    attrs = " ".join(sorted(p.values("color")) + sorted(p.values("material")))
    return f"{p.name}. {p.category}. {attrs}. {', '.join(p.features)}. {p.description}"


class Embedder(Protocol):
    name: str
    def documents(self, texts: list[str]) -> np.ndarray: ...
    def query(self, text: str) -> np.ndarray: ...


class HashEmbedder:
    """Offline stand-in: hashed words and character trigrams.

    Tolerates typos and word forms but does NOT know that 'jogging' means 'running'.
    """
    name = "hash-512-v1"
    dim = 512

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in tokens(text):
            padded = f"#{w}#"
            for g, weight in [(w, 1.0)] + [(padded[i:i + 3], 0.4) for i in range(len(padded) - 2)]:
                h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big")
                v[h % self.dim] += weight if (h >> 40) & 1 else -weight
        n = np.linalg.norm(v)
        return v / n if n else v

    def documents(self, texts): return np.stack([self._one(t) for t in texts])
    def query(self, text): return self._one(text)


class FastEmbedder:
    """Neural embeddings via ONNX on CPU. Downloads the model on first use."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding
        self.name = model
        self._m = TextEmbedding(model)

    @staticmethod
    def _unit(a: np.ndarray) -> np.ndarray:
        return (a / np.linalg.norm(a, axis=-1, keepdims=True)).astype(np.float32)

    def documents(self, texts): return self._unit(np.stack(list(self._m.passage_embed(texts))))
    def query(self, text): return self._unit(next(iter(self._m.query_embed(text))))


class HybridIndex:
    def __init__(self, conn: sqlite3.Connection, embedder: Embedder):
        self.conn, self.embedder = conn, embedder
        conn.executescript("""
          CREATE TABLE IF NOT EXISTS search_docs(id TEXT PRIMARY KEY, model TEXT, hash TEXT, vec BLOB);
          CREATE VIRTUAL TABLE IF NOT EXISTS search_fts USING fts5(id UNINDEXED, body);""")
        self._load()

    def _load(self) -> None:
        rows = self.conn.execute("SELECT id, vec FROM search_docs WHERE model=? ORDER BY id", (self.embedder.name,)).fetchall()
        self.ids = [r[0] for r in rows]
        self.matrix = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows]) if rows else np.zeros((0, 1), np.float32)

    def refresh(self, catalog: Catalog) -> dict[str, int]:
        """Re-embed only products whose indexed text (or embedding model) changed."""
        products = catalog.products()
        have = {r[0]: (r[1], r[2]) for r in self.conn.execute("SELECT id, model, hash FROM search_docs")}
        texts = {pid: index_text(p) for pid, p in products.items()}
        digest = {pid: hashlib.sha256(t.encode()).hexdigest() for pid, t in texts.items()}
        changed = [pid for pid in products if have.get(pid) != (self.embedder.name, digest[pid])]
        gone = [pid for pid in have if pid not in products]
        with self.conn:
            for pid in changed + gone:
                self.conn.execute("DELETE FROM search_fts WHERE id=?", (pid,))
            self.conn.executemany("DELETE FROM search_docs WHERE id=?", [(p,) for p in gone])
            if changed:
                vecs = self.embedder.documents([texts[p] for p in changed])
                self.conn.executemany("INSERT OR REPLACE INTO search_docs VALUES(?,?,?,?)",
                                      [(p, self.embedder.name, digest[p], v.astype(np.float32).tobytes()) for p, v in zip(changed, vecs)])
                self.conn.executemany("INSERT INTO search_fts VALUES(?,?)",
                                      [(p, " ".join(tokens(texts[p]))) for p in changed])
        self._load()
        return {"embedded": len(changed), "removed": len(gone), "unchanged": len(products) - len(changed)}

    def sparse(self, query: str, allowed: set[str], k: int) -> list[str]:
        toks = tokens(query)
        if not toks:
            return []
        match = " OR ".join(f'"{t}"' for t in dict.fromkeys(toks))
        rows = self.conn.execute("SELECT id FROM search_fts WHERE search_fts MATCH ? ORDER BY bm25(search_fts), id", (match,))
        out = []
        for (pid,) in rows:
            if pid in allowed:
                out.append(pid)
                if len(out) == k:
                    break
        return out

    def dense(self, query: str, allowed: set[str], k: int) -> list[str]:
        if not tokens(query) or not self.ids:
            return []
        rows = [i for i, pid in enumerate(self.ids) if pid in allowed]
        if not rows:
            return []
        scores = self.matrix[rows] @ self.embedder.query(query)
        return [self.ids[rows[i]] for i in np.argsort(-scores, kind="stable")[:k]]

    def search(self, query: str, allowed: set[str], k: int = 60) -> list[str]:
        return rrf([self.sparse(query, allowed, k), self.dense(query, allowed, k)])[:k]


def rrf(rankings: list[list[str]], c: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, pid in enumerate(ranking, 1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (c + rank)
    return sorted(scores, key=lambda p: (-scores[p], p))
