"""Reranking and verification (specs/004-ranking-verification.md)."""
from __future__ import annotations

import math
from typing import Iterable, Optional, Protocol

from .catalog import Catalog
from .models import Card, Constraint, LiveOffer, Product
from .retrieval import index_text

W_RELEVANCE, W_PREFERENCE, W_QUALITY = 0.70, 0.25, 0.05  # see RNK-4 before raising the last one


class Relevance(Protocol):
    def score(self, query: str, products: list[Product]) -> list[float]: ...


class RankRelevance:
    """No model: reuse the fused retrieval order."""

    def score(self, query, products):
        n = len(products)
        return [1 - i / n for i in range(n)]


class CrossEncoderRelevance:
    """Neural reranker via ONNX on CPU. Downloads the model on first use."""

    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self._m = TextCrossEncoder(model)

    def score(self, query, products):
        return [1 / (1 + math.exp(-s)) for s in self._m.rerank(query, [index_text(p) for p in products])]


def quality(p: Product, prior: float = 4.0, weight: int = 20) -> float:
    smoothed = (prior * weight + p.rating * p.reviews) / (weight + p.reviews)
    return max(0.0, min(1.0, (smoothed - 3) / 2))


def _value_matches(p: Product, slot: str, value: str) -> bool:
    return value in p.values(slot)


def rerank(query: str, products: list[Product], offers: dict[str, LiveOffer], constraints: Iterable[Constraint], relevance: Relevance) -> list[Card]:
    constraints = list(constraints)
    soft = [c for c in constraints if c.polarity == "prefer" and c.slot in ("brand", "color", "material", "feature")]
    rel = relevance.score(query, products) if query and products else [0.0] * len(products)
    cards = []
    for p, r in zip(products, rel):
        liked = [c.value for c in soft if _value_matches(p, c.slot, c.value)]
        pref = len(liked) / len(soft) if soft else 0.0
        reason = f"matches your liking for {' and '.join(liked)}" if liked else p.rated()
        unlisted = sorted({c.slot for c in constraints if c.polarity == "avoid" and c.slot != "feature" and not p.values(c.slot)})
        if unlisted:
            reason += f"; {' and '.join(unlisted)} not listed, so check before buying"
        cards.append(Card(p, offers[p.id], W_RELEVANCE * r + W_PREFERENCE * pref + W_QUALITY * quality(p), reason))
    return sorted(cards, key=lambda c: (-c.score, c.product.id))


def pick(cards: list[Card], n: int, brand_cap: Optional[int] = 2) -> list[Card]:
    """Top n with a brand cap, backfilled from the overflow if the cap leaves gaps."""
    chosen, overflow, seen = [], [], {}
    for c in cards:
        b = c.product.brand
        if brand_cap and b and seen.get(b, 0) >= brand_cap:
            overflow.append(c)
        else:
            seen[b] = seen.get(b, 0) + 1
            chosen.append(c)
    return (chosen + overflow)[:n]


def violations(p: Product, offer: Optional[LiveOffer], category: Optional[str], constraints: Iterable[Constraint]) -> list[str]:
    """Second, independent implementation of the hard constraints. Deliberately shares no code with the SQL filter."""
    if offer is None or not offer.in_stock:
        return ["out of stock"]
    bad = []
    if category and p.category != category:
        bad.append(f"not {category}")
    wanted: dict[str, set[str]] = {}
    for c in constraints:
        if c.polarity == "prefer":
            continue
        ok = True
        if c.slot == "price_max":
            ok = offer.price is not None and offer.price <= float(c.value)
        elif c.slot == "price_min":
            ok = offer.price is not None and offer.price >= float(c.value)
        elif c.slot == "rating_min":
            ok = p.rating >= float(c.value)
        elif c.slot == "size":
            ok = offer.stock.get(c.value, 0) > 0
        elif c.polarity == "avoid":
            ok = not _value_matches(p, c.slot, c.value)
        elif c.slot == "feature":
            ok = c.value in p.features
        else:
            wanted.setdefault(c.slot, set()).add(c.value)
        if not ok:
            bad.append(c.label())
    bad += [f"{slot} not in {sorted(vals)}" for slot, vals in wanted.items() if not p.values(slot) & vals]
    return bad


def relaxations(catalog: Catalog, category: Optional[str], constraints: list[Constraint]) -> list[tuple[Constraint, int]]:
    """For each hard constraint, how many products would match without it. Most helpful first."""
    hard = [c for c in constraints if c.polarity != "prefer"]
    out = [(c, len(catalog.eligible(category, [o for o in hard if o is not c]))) for c in hard]
    return sorted([x for x in out if x[1]], key=lambda x: -x[1])
