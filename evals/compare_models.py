"""Score several LLMs on the understanding cases: python -m evals.compare_models ollama:qwen3:8b ollama:gemma4:12b

Prints one row per model and writes every misread to evals/results-models.json. Existing rows for other models are kept.
"""
import json
import statistics
import sys
from pathlib import Path

from evals.run_eval import understanding
from shopping_assistant.pipeline import build_assistant
from shopping_assistant.providers import LLMUnusable
from shopping_assistant.understanding import Context

OUT = Path(__file__).parent / "results-models.json"


def main() -> None:
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for spec in sys.argv[1:]:
        bot = build_assistant(llm=spec)
        try:
            bot.extractor.extract("hello there", Context())  # load the model first, so loading is not counted
        except LLMUnusable as e:
            print(f"{spec}: warm-up failed ({e})", flush=True)
        detail: list = []
        groups = understanding(bot, detail)
        llm = [d for d in detail if d["by"] == "llm" or d["fallback"]]
        ms = sorted(d["ms"] for d in llm)
        results[spec] = {
            "exact": {g: f"{sum(d['ok'] for d in detail if d['group'] == g)}/{v['cases']}" for g, v in groups.items()},
            "median_s": round(statistics.median(ms) / 1000, 1), "slowest_s": round(ms[-1] / 1000, 1),
            "fell_back": sum(bool(d["fallback"]) for d in detail),
            "misread": [{k: d[k] for k in ("text", "missing", "extra", "fallback")} for d in detail if not d["ok"]]}
        OUT.write_text(json.dumps(results, indent=1) + "\n")
        print(spec, {k: v for k, v in results[spec].items() if k != "misread"}, flush=True)


if __name__ == "__main__":
    main()
