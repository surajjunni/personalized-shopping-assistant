"""Offline evaluation: python -m evals.run_eval [--llm ollama:qwen3:8b] [--neural]

Numbers describe a synthetic catalog and a small hand-written case set. Use them to compare
versions of this code, not as evidence about real shoppers.
"""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

from shopping_assistant.models import Constraint
from shopping_assistant.pipeline import Session, build_assistant
from shopping_assistant.ranking import violations
from shopping_assistant.understanding import check_frame

USES = {
    "running in the rain": "wet roads and trails", "marathon preparation": "long marathon training", "backpacking for several days": "multi-day backpacking",
    "muddy winter walks": "muddy winter trails", "carry my laptop to work": "commuting with a laptop", "airplane travel headphones": "noisy flights",
    "warm coat for snow": "freezing winter days", "standing all day at work": "all-day standing", "concentrate in the office": "focused office work",
    "summer heat shirt": "hot summer days",
}


def understanding(bot, detail: list | None = None) -> dict:
    """direct, indirect and holdout have been looked at while fixing things. fresh was written before any model saw it."""
    out = {}
    for group, cases in json.loads((Path(__file__).parent / "cases.json").read_text()).items():
        tp = fp = fn = exact = 0
        ms, fast = [], 0
        for text, want in cases:
            t0 = time.perf_counter()
            frame = check_frame(bot._extract(Session("eval"), text, trace := {}), text, bot.vocab).frame
            ms.append((time.perf_counter() - t0) * 1000); fast += trace["understood_by"] == "rules"
            took = ms[-1]
            got = {f"{o.slot}:{o.action}:{o.value or '*'}" + (":durable" if o.durable else "") for o in frame.ops}
            want = set(want)
            if detail is not None:
                detail.append({"group": group, "text": text, "ok": got == want, "missing": sorted(want - got), "extra": sorted(got - want),
                               "by": trace["understood_by"], "fallback": trace.get("extractor_fallback"), "ms": round(took)})
            tp += len(got & want); fp += len(got - want); fn += len(want - got); exact += got == want
        out[group] = {"cases": len(cases), "exact": round(exact / len(cases), 2),
                      "precision": round(tp / (tp + fp), 2) if tp + fp else None, "recall": round(tp / (tp + fn), 2),
                      "answered_by_rules": fast, "median_ms": round(statistics.median(ms), 1)}
    return out


def supersession(bot, chains: int = 60) -> dict:
    """State a size, then change it n-1 times. Is the latest one used? Baseline: most similar remembered sentence."""
    rng, out = random.Random(3), {}
    emb = bot.index.embedder
    forms = ["I'm a size {}", "I wear a size {}", "my size is {}", "I'm now a size {}"]
    for depth in (1, 2, 4, 8):
        ok = base = 0
        for i in range(chains):
            sizes, user = rng.sample(range(6, 14), depth), f"chain-{depth}-{i}"
            said = [rng.choice(forms).format(s) for s in sizes]
            for text in said:
                visit = Session(user)
                bot.handle(visit, text)
                bot.handle(visit, "yes")
            got = [c.value for c in bot.effective(Session(user, category="sneakers"))[0] if c.slot == "size"]
            ok += got == [str(sizes[-1])]
            scores = emb.documents(said) @ emb.query("what shoe size does the shopper wear")
            base += int(scores.argmax()) == depth - 1
        out[f"{depth} statements"] = {"versioned": round(ok / chains, 2), "similarity_only": round(base / chains, 2)}
    return out


def filter_order(bot, trials: int = 200) -> dict:
    """How often does each order find a match, given that at least one exists?"""
    rng, v = random.Random(5), bot.vocab.values
    everything, products = set(bot.catalog.products()), bot.catalog.products()
    offers, n, pre, post = bot.catalog.offers(products), 0, 0, 0
    while n < trials:
        cat = rng.choice(v["category"])
        cs = [Constraint("color", rng.choice(v["color"]), "require"), Constraint("price_max", str(rng.randint(40, 150)), "require"),
              Constraint("brand", rng.choice(v["brand"]), "avoid")]
        ok = bot.catalog.eligible(cat, cs)
        if not ok:
            continue
        n += 1
        q = rng.choice(list(USES))
        pre += bool(bot.index.search(q, ok))
        post += any(not violations(products[i], offers[i], cat, cs) for i in bot.index.search(q, everything))
    return {"filter_first": round(pre / n, 2), "search_first": round(post / n, 2)}


def retrieval(bot) -> dict:
    products, ids = bot.catalog.products(), set(bot.catalog.products())
    out = {}
    for name, fn in {"bm25": bot.index.sparse, "dense": bot.index.dense, "hybrid": bot.index.search}.items():
        p10 = []
        for q, use in USES.items():
            top = fn(q, ids, 10)
            p10.append(sum(use in products[i].description for i in top) / 10)
        out[name] = round(statistics.mean(p10), 2)
    return out


def constraint_safety(bot, sessions: int = 80) -> dict:
    """Random multi-turn chats. Every shown product is checked against its constraints and live data."""
    rng, v = random.Random(11), bot.vocab.values
    shown = bad = 0
    ms = []
    for i in range(sessions):
        s = Session(f"safe-{i}")
        turns = [f"I never wear {rng.choice(v['material'])}", rng.choice(["yes", "no"]), f"I'm a size {rng.choice(v['size'])}", f"show me {rng.choice(v['category'])}",
                 f"under ${rng.randint(60, 250)}", f"in {rng.choice(v['color'])} or {rng.choice(v['color'])}", "cheaper", "any color is fine"]
        for t in turns:
            r = bot.handle(s, t)
            ms.append(r.trace["ms"])
            cs = bot.effective(s)[0]
            live = bot.catalog.offers(c.product.id for c in r.cards)
            shown += len(r.cards)
            bad += sum(bool(violations(c.product, live[c.product.id], s.category, cs)) for c in r.cards)
    ms.sort()
    return {"products_shown": shown, "violations": bad, "turn_ms_p50": ms[len(ms) // 2], "turn_ms_p95": ms[int(len(ms) * .95)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="rules", help="provider string, e.g. ollama:qwen3:8b")
    ap.add_argument("--neural", action="store_true")
    ap.add_argument("--only-understanding", action="store_true")
    a = ap.parse_args()
    rules = build_assistant(neural=a.neural)  # everything except understanding is measured without an LLM
    result = {"understanding": understanding(build_assistant(llm=a.llm) if a.llm != "rules" else rules)}
    if not a.only_understanding:
        result |= {"retrieval_precision_at_10": retrieval(rules), "match_found_rate": filter_order(rules),
                   "supersession_accuracy": supersession(rules), "constraint_safety": constraint_safety(rules)}
    print(json.dumps({"config": vars(a), **result}, indent=2))


if __name__ == "__main__":
    main()
