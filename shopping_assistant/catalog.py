"""Product store: static content, live offers, and the deterministic hard filter."""
from __future__ import annotations

import json
import random
import sqlite3
from collections import defaultdict
from typing import Iterable, Optional

from .models import Constraint, LiveOffer, Product

SIZE_GROUP = {
    "running shoes": "shoes", "hiking boots": "shoes", "sneakers": "shoes",
    "jackets": "clothing", "t-shirts": "clothing",
    "backpacks": "", "headphones": "",
}
SIZES = {"shoes": [str(n) for n in range(6, 14)], "clothing": ["XS", "S", "M", "L", "XL", "XXL"], "": ["one size"]}

# Avoiding the key also avoids the values (RET-7).
MADE_OF = {"leather": ["suede"]}

MAX_FILTER_CATEGORIES = 50  # beyond this, category is a search term and not a filter (CAT-8)
ATTRS = ("brand", "color", "material", "feature")

SCHEMA = """
CREATE TABLE IF NOT EXISTS products(
  id TEXT PRIMARY KEY, name TEXT, category TEXT, brand TEXT, color TEXT, material TEXT,
  description TEXT, rating REAL, reviews INTEGER);
CREATE TABLE IF NOT EXISTS product_attrs(product_id TEXT, slot TEXT, value TEXT, PRIMARY KEY(product_id, slot, value));
CREATE TABLE IF NOT EXISTS live_price(product_id TEXT PRIMARY KEY, price REAL);
CREATE TABLE IF NOT EXISTS live_stock(product_id TEXT, size TEXT, qty INTEGER, PRIMARY KEY(product_id, size));
CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
"""


class Catalog:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        conn.executescript(SCHEMA)

    # --- writes ---
    def _put(self, p: Product) -> None:
        self.conn.execute("INSERT OR REPLACE INTO products VALUES(?,?,?,?,?,?,?,?,?)",
                          (p.id, p.name, p.category, p.brand, p.color, p.material, p.description, p.rating, p.reviews))
        self.conn.execute("DELETE FROM product_attrs WHERE product_id=?", (p.id,))
        self.conn.executemany("INSERT INTO product_attrs VALUES(?,?,?)", [(p.id, s, v) for s in ATTRS for v in sorted(p.values(s))])

    def upsert(self, p: Product) -> None:
        with self.conn:
            self._put(p)

    def set_offer(self, product_id: str, price: Optional[float] = None, stock: Optional[dict[str, int]] = None) -> None:
        with self.conn:
            if price is not None:
                self.conn.execute("INSERT OR REPLACE INTO live_price VALUES(?,?)", (product_id, price))
            for size, qty in (stock or {}).items():
                self.conn.execute("INSERT OR REPLACE INTO live_stock VALUES(?,?,?)", (product_id, size, qty))

    def bulk_load(self, rows: Iterable[tuple[Product, Optional[float], dict[str, int]]]) -> None:
        """Load many (product, price or None, stock) rows in one transaction."""
        with self.conn:
            for p, price, stock in rows:
                self._put(p)
                self.conn.execute("INSERT OR REPLACE INTO live_price VALUES(?,?)", (p.id, price))
                self.conn.executemany("INSERT OR REPLACE INTO live_stock VALUES(?,?,?)", [(p.id, s, q) for s, q in stock.items()])

    # --- reads ---
    def products(self, ids: Optional[Iterable[str]] = None) -> dict[str, Product]:
        where, args = "", []
        if ids is not None:
            args = [json.dumps(list(ids))]
            where = " WHERE {} IN (SELECT value FROM json_each(?))"
        attrs = defaultdict(lambda: defaultdict(list))
        sql = "SELECT product_id, slot, value FROM product_attrs" + where.format("product_id") + " ORDER BY value"
        for pid, slot, value in self.conn.execute(sql, args):
            attrs[pid][slot].append(value)
        rows = self.conn.execute(
            "SELECT id,name,category,brand,color,material,description,rating,reviews FROM products" + where.format("id"), args)
        return {r[0]: Product(*r[:6], features=tuple(attrs[r[0]]["feature"]), description=r[6], rating=r[7], reviews=r[8],
                              colors=tuple(attrs[r[0]]["color"]), materials=tuple(attrs[r[0]]["material"])) for r in rows}

    def offers(self, ids: Iterable[str]) -> dict[str, LiveOffer]:
        ids = json.dumps(list(ids))
        prices = dict(self.conn.execute(
            "SELECT product_id, price FROM live_price WHERE product_id IN (SELECT value FROM json_each(?))", (ids,)))
        stock: dict[str, dict[str, int]] = defaultdict(dict)
        for pid, size, qty in self.conn.execute(
                "SELECT product_id,size,qty FROM live_stock WHERE product_id IN (SELECT value FROM json_each(?))", (ids,)):
            stock[pid][size] = qty
        return {pid: LiveOffer(price, stock[pid]) for pid, price in prices.items()}

    def vocabulary(self) -> dict[str, list[str]]:
        v = {s: [r[0] for r in self.conn.execute("SELECT DISTINCT value FROM product_attrs WHERE slot=? ORDER BY 1", (s,))] for s in ATTRS}
        v["category"] = [r[0] for r in self.conn.execute("SELECT DISTINCT category FROM products WHERE category<>'' ORDER BY 1")]
        v["size"] = SIZES["shoes"] + SIZES["clothing"]
        return v

    def has_prices(self) -> bool:
        return bool(self.conn.execute("SELECT 1 FROM live_price WHERE price IS NOT NULL LIMIT 1").fetchone())

    def eligible(self, category: Optional[str], constraints: Iterable[Constraint]) -> set[str]:
        """Ids that satisfy every hard constraint right now. 'prefer' constraints are ignored here.

        Several required brands/colors/materials mean "any of these"; required features all apply.
        """
        sql = ["SELECT p.id FROM products p JOIN live_price lp ON lp.product_id=p.id WHERE 1=1"]
        args: list = []
        if category:
            sql.append("AND p.category=?"); args.append(category)
        any_of: dict[str, list[str]] = defaultdict(list)
        size: Optional[str] = None
        for c in constraints:
            if c.polarity == "prefer":
                continue
            if c.slot in ATTRS:
                if c.polarity == "require" and c.slot != "feature":
                    any_of[c.slot].append(c.value)
                else:
                    neg = "NOT " if c.polarity == "avoid" else ""
                    sql.append(f"AND {neg}EXISTS(SELECT 1 FROM product_attrs a WHERE a.product_id=p.id AND a.slot=? AND a.value=?)")
                    args += [c.slot, c.value]
            elif c.slot == "size":
                size = c.value
            elif c.slot == "price_max":
                sql.append("AND lp.price<=?"); args.append(float(c.value))
            elif c.slot == "price_min":
                sql.append("AND lp.price>=?"); args.append(float(c.value))
            elif c.slot == "rating_min":
                sql.append("AND p.rating>=?"); args.append(float(c.value))
            else:
                raise ValueError(f"unknown slot {c.slot}")
        for slot, values in any_of.items():
            sql.append(f"AND EXISTS(SELECT 1 FROM product_attrs a WHERE a.product_id=p.id AND a.slot=? AND a.value IN ({','.join('?' * len(values))}))")
            args += [slot, *values]
        stock = "AND EXISTS(SELECT 1 FROM live_stock s WHERE s.product_id=p.id AND s.qty>0"
        if size:
            stock += " AND s.size=?"; args.append(size)
        sql.append(stock + ")")
        return {r[0] for r in self.conn.execute(" ".join(sql), args)}


# --------------------------------------------------------------------------- demo data
BRANDS = ["Aerolith", "Bramblewood", "Cinderpeak", "Driftline", "Eastmark", "Fennoway", "Greyhollow", "Halcyra"]
COLORS = ["black", "white", "blue", "red", "green", "gray", "brown"]
SPEC = {
    "running shoes": (["mesh", "knit", "leather"], ["cushioned", "lightweight", "waterproof", "wide fit", "vegan", "reflective"], (55, 190),
                      ["easy daily miles", "long marathon training", "tempo runs and race day", "wet roads and trails"]),
    "hiking boots": (["leather", "suede", "nylon"], ["waterproof", "insulated", "wide fit", "lightweight", "vegan"], (80, 260),
                     ["multi-day backpacking", "muddy winter trails", "rocky alpine ridges", "casual day hikes"]),
    "sneakers": (["leather", "canvas", "suede", "knit"], ["cushioned", "vegan", "wide fit", "lightweight"], (40, 160),
                 ["everyday city walking", "smart casual offices", "all-day standing", "weekend outfits"]),
    "jackets": (["nylon", "wool", "leather", "cotton"], ["waterproof", "insulated", "packable", "lightweight", "vegan", "reflective"], (60, 340),
                ["rainy commutes", "freezing winter days", "windy hikes", "cool spring evenings"]),
    "t-shirts": (["cotton", "wool", "linen", "polyester"], ["moisture-wicking", "lightweight", "vegan", "reflective"], (12, 70),
                 ["hot summer days", "gym sessions", "layering under a jacket", "relaxed weekends"]),
    "backpacks": (["nylon", "canvas", "leather"], ["waterproof", "lightweight", "laptop sleeve", "vegan", "reflective"], (35, 230),
                  ["commuting with a laptop", "weekend travel", "school and books", "long hikes"]),
    "headphones": (["plastic", "aluminum"], ["noise-cancelling", "wireless", "lightweight", "foldable"], (30, 420),
                   ["noisy flights", "focused office work", "gym sessions", "studio listening"]),
}
MODELS = ["Arc", "Bolt", "Crest", "Dune", "Ember", "Flux", "Glide", "Haven", "Isle", "Jetty", "Knoll", "Lumen"]


def seed_demo(catalog: Catalog, per_category: int = 150, seed: int = 7) -> None:
    """Deterministic synthetic catalog with invented brands. Replace with your own feed."""
    rng = random.Random(seed)
    for ci, (cat, (materials, feats, (lo, hi), uses)) in enumerate(SPEC.items()):
        for i in range(per_category):
            brand, color, material = rng.choice(BRANDS), rng.choice(COLORS), rng.choice(materials)
            pool = [f for f in feats if not (f == "vegan" and material in ("leather", "suede", "wool"))]
            features = tuple(sorted(rng.sample(pool, rng.randint(1, 3))))
            use = rng.choice(uses)
            name = f"{brand} {rng.choice(MODELS)} {100 + i}"
            p = Product(f"P{ci}{i:03d}", name, cat, brand, color, material, features,
                        f"{color.capitalize()} {material} {cat} made for {use}. {', '.join(features).capitalize()}.",
                        round(rng.uniform(3.2, 4.9), 1), int(rng.paretovariate(0.8) * 5))
            catalog.upsert(p)
            stock = {s: (0 if rng.random() < 0.35 else rng.randint(1, 20)) for s in SIZES[SIZE_GROUP[cat]]}
            catalog.set_offer(p.id, round(rng.uniform(lo, hi), 2), stock)
