"""What asking first changes: python -m evals.confirm ollama:qwen3.5:9b

Counts misread brands that would have been acted on silently, the ones that now trigger a question, and the
questions that were not needed. brand_cases.json was written before any model saw it.
"""
import json
import sys
from pathlib import Path

from shopping_assistant.pipeline import Session, build_assistant
from shopping_assistant.understanding import check_frame

HERE = Path(__file__).parent


def main() -> None:
    spec, out = sys.argv[1], {}
    bot = build_assistant(llm=spec)
    old = [c for g in json.loads((HERE / "cases.json").read_text()).values() for c in g]
    for name, cases in {"seen_cases": old, "new_brand_cases": json.loads((HERE / "brand_cases.json").read_text())}.items():
        rows = []
        for text, want in cases:
            frame = check_frame(bot._extract(Session("eval"), text, trace := {}), text, bot.vocab).frame
            # Lasting or not is a separate matter, because saving always asks.
            got = {f"brand:{o.action}:{o.value or '*'}" for o in frame.ops if o.slot == "brand"}
            right = got == {w.removesuffix(":durable") for w in want if w.startswith("brand")}
            lasting = {f"{o.slot}:{o.action}:{o.value or '*'}:durable" for o in frame.ops if o.durable}
            rows.append({"text": text, "got": sorted(got), "right": right, "asked": bot.unsure_of_brand(Session("eval"), text, frame, trace),
                         "wrong_save": sorted(lasting - set(want)), "fallback": trace.get("extractor_fallback")})
        named = [r for r in rows if r["got"]]
        out[name] = {
            "messages": len(rows), "brand_was_read": len(named),
            "misread_brand": sum(not r["right"] for r in named), "misread_and_asked": sum(not r["right"] and r["asked"] for r in named),
            "read_right": sum(r["right"] for r in named), "read_right_but_asked": sum(r["right"] and r["asked"] for r in named),
            "brand_missed_entirely": sum(not r["got"] and not r["right"] for r in rows),
            "messages_with_a_wrong_save_now_asked": sum(bool(r["wrong_save"]) for r in rows),
            "details": [r for r in rows if not r["right"] or r["asked"] or r["wrong_save"]]}
        print(name, {k: v for k, v in out[name].items() if k != "details"}, flush=True)
    (HERE / "results-confirm.json").write_text(json.dumps({"model": spec, **out}, indent=1) + "\n")


if __name__ == "__main__":
    main()
