"""Loader for the WANDS furniture dataset (Wayfair, MIT license): python -m shopping_assistant.wands [--db wands.db]

WANDS has no prices, brands or stock levels. Prices and brands stay unknown (CAT-2, CAT-4).
Every product is treated as available, because the dataset does not say otherwise.
"""
from __future__ import annotations

import argparse
import csv
import re
import sqlite3
import urllib.request
from collections import defaultdict
from pathlib import Path

from .catalog import Catalog
from .models import Product

DATA = Path(__file__).resolve().parent.parent / "data" / "wands"
URL = "https://raw.githubusercontent.com/wayfair/WANDS/main/dataset/{}.csv"

COLOR_KEYS = ["color", "upholsterycolor", "framecolor", "basecolor", "topcolor", "finish"]
MATERIAL_KEYS = ["upholsterymaterial", "primarymaterial", "material", "framematerial", "basematerial", "topmaterial"]
STYLE_KEYS = ["dsprimaryproductstyle", "dssecondaryproductstyle", "style"]
COLORS = "black white gray brown blue green red pink yellow orange purple beige gold silver cream navy espresso walnut chrome clear".split()
MATERIALS = ["faux leather", "leather", "velvet", "linen", "cotton", "wool", "polyester", "manufactured wood", "wood", "metal", "glass", "plastic",
             "ceramic", "porcelain", "marble", "rattan", "jute", "bamboo", "stone", "polypropylene"]
COLOR_SYNONYMS = {"grey": "gray"}
MATERIAL_SYNONYMS = {"steel": "metal", "iron": "metal", "brass": "metal", "aluminum": "metal", "wicker": "rattan"}
FLAGS = {"outdooruse": "outdoor", "waterresistant": "water resistant", "foldable": "foldable", "stackable": "stackable", "upholstered": "upholstered",
         "drawersincluded": "drawers", "machinewashable": "machine washable", "adjustableheight": "adjustable height"}


def download() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name in ("product", "query", "label"):
        target = DATA / f"{name}.csv"
        if not target.exists():
            print("downloading", name)
            partial = target.with_suffix(".part")
            urllib.request.urlretrieve(URL.format(name), partial)
            partial.rename(target)


def parse_features(text: str) -> dict[str, list[str]]:
    out = defaultdict(list)
    for item in text.split("|"):
        key, _, value = item.partition(":")
        if key.strip() and value.strip():
            out[key.strip()].append(value.strip().lower())
    return out


def all_known(features: dict[str, list[str]], keys: list[str], known: list[str], synonyms: dict[str, str], name: str) -> tuple[str, ...]:
    """Every known word stated in these fields or in the product name, most important field first. () means unknown."""
    found: list[str] = []
    for value in [name.lower()] + [v for key in keys for v in features.get(key, [])]:
        rest = value
        for word, meaning in [(k, k) for k in known] + list(synonyms.items()):
            if re.search(rf"\b{re.escape(word)}\b", rest):
                rest = re.sub(rf"\b{re.escape(word)}\b", " ", rest)  # so 'faux leather' does not also count as leather
                found.append(meaning)
    return tuple(dict.fromkeys(found))


def to_product(row: dict[str, str]) -> Product:
    f = parse_features(row["product_features"] or "")
    flags = [name for key, name in FLAGS.items() if "yes" in f.get(key, [])]
    styles = [s for key in STYLE_KEYS for v in f.get(key, []) for s in re.split(r"\s*/\s*", v) if s and s not in ("style agnostic", "no style")]
    colors, materials = all_known(f, COLOR_KEYS, COLORS, COLOR_SYNONYMS, row["product_name"]), all_known(f, MATERIAL_KEYS, MATERIALS, MATERIAL_SYNONYMS, row["product_name"])
    return Product(
        id=row["product_id"], name=row["product_name"], category=(row["product_class"] or "").split("|")[0].lower(), brand="",
        color=next(iter(colors), ""), material=next(iter(materials), ""), colors=colors, materials=materials,
        features=tuple(sorted(set(flags + styles[:3]))), description=" ".join((row["product_description"] or "").split()[:120]),
        rating=float(row["average_rating"] or 0), reviews=int(float(row["review_count"] or 0)))


def load(catalog: Catalog) -> int:
    csv.field_size_limit(10 ** 8)
    with (DATA / "product.csv").open(newline="") as fh:
        rows = [to_product(r) for r in csv.DictReader(fh, delimiter="\t")]
    catalog.bulk_load((p, None, {"one size": 1}) for p in rows)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(prog="shopping_assistant.wands")
    ap.add_argument("--db", default="wands.db")
    a = ap.parse_args()
    download()
    print(f"loaded {load(Catalog(sqlite3.connect(a.db)))} products into {a.db}")


if __name__ == "__main__":
    main()
