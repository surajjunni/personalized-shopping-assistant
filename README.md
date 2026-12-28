# Personalized Shopping Assistant

A conversational shopping assistant that remembers what you like, notices when you change your mind, and never shows a product that breaks your rules.

An LLM is used to understand messages. Ordinary code handles filters, memory, ranking and routing, so those parts are predictable and testable. It runs on your own machine with [Ollama](https://ollama.com), and any other LLM can be plugged in.

> **Status:** working prototype on a synthetic catalog with invented brands. No checkout, login or web UI.

```
you> I'm a size 10 and I never wear leather
Noted: no leather.
Noted: size 10 (for shoes).

you> show me waterproof hiking boots under $200
From your saved preferences: no leather, size 10, no suede.
Here are 4 that fit: ...

you> I've gone up to a size 11
Noted: size 11 (for shoes). This replaces "size 10 (for shoes)".
```

## Quick start

Needs Python 3.10+ and, for the default setup, Ollama.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ollama pull qwen3:8b
python -m shopping_assistant --trace
```

To run without any LLM: `python -m shopping_assistant --llm rules`

## Choosing an LLM

| `--llm` | Connects to | Needs |
|---|---|---|
| `ollama` or `ollama:<model>` | Local Ollama (default) | `OLLAMA_HOST` if not on localhost |
| `openai:<model>` | Any OpenAI-style endpoint (vLLM, LM Studio and others) | `LLM_BASE_URL`, `LLM_API_KEY` |
| `anthropic` or `anthropic:<model>` | Claude API | `pip install -e ".[anthropic]"`, then `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart` |
| `rules` | No LLM | Nothing |

You can also set `SHOPPING_LLM`. With a hosted provider, messages and active preferences are sent to that provider.

To add another, implement one method:

```python
from shopping_assistant.providers import register_provider

class MyLLM:
    def __init__(self, model): ...
    def complete_json(self, system, content, schema):  # return a validated `schema` instance
        ...

register_provider("mine", MyLLM)   # then use --llm mine:model-name
```

## How a turn works

```
message ─► understand ─► check ─► update memory ─► filter ─► search ─► rerank ─► verify ─► reply
           rules, or     quotes    versioned        SQL on    BM25 +    relevance,  re-read
           the LLM if    must be   preferences      live      vectors   likes,      live price
           rules can't   real                       data      (RRF)     rating      and stock
```

- **Understanding.** Simple messages are parsed by rules in under a millisecond. The rest go to the LLM. Every extracted preference must quote your actual words, or it is thrown away.
- **Memory.** Preferences have a start, an end and a link to what replaced them. The current one is found by key and time, not by text similarity.
- **Filtering first.** Hard limits are applied before search, on live price and stock.
- **Verification.** Before replying, live data is read again and every rule is re-checked by separate code.
- **No silent compromises.** If nothing fits, it says how many products each single relaxation would unlock.

## Specs

This project is spec-driven. Numbered requirements live in [`specs/`](specs/README.md), each has a test, and a test fails if one is missing. The research behind the design, including claims that did not hold up, is in [`docs/research.md`](docs/research.md).

```bash
pytest
python -m evals.run_eval
python -m evals.run_eval --llm ollama:qwen3:8b
```

## Results

Measured on an Apple M5 with 16 GB. The catalog is synthetic and the case sets are small and hand-written, so use these to compare versions, not to predict results with real shoppers.

**Understanding: share of messages read exactly right**

| Cases | Rules only | Ollama `qwen3:8b` |
|---|---|---|
| Direct wording (8) | 100% | 100%, answered by rules in under 1 ms |
| Indirect wording, used while tuning (12) | 0% | 67% |
| Held-out wording, not used for tuning (10) | 10% | 50% |

An indirect message takes 6–7 seconds at the median on this machine, and up to 30 seconds was seen. **Half of the held-out messages were still misread in some way, so understanding is the weakest part.** Try a stronger model or fine-tune a small one before real use.

**Everything else (no LLM)**

| Check | Result |
|---|---|
| Hard-rule violations among 1,243 products shown | 0 |
| Finds a match when one exists: filter first / search first | 100% / 19% |
| Uses the current size after 8 successive statements: versioned memory / similarity search | 100% / 12% |

The memory row uses sentences the rules can parse, and its baseline is deliberately simple. It shows that the store works, not that every change of mind is understood.

## Using your own catalog

Load products with `Catalog.upsert` and `Catalog.set_offer`, then call `HybridIndex.refresh`, which re-embeds only what changed. Categories and their size systems are in `SIZE_GROUP`, and spelling variants in `ALIASES`.

## Limits

- The default embedder handles typos and word forms but not meaning. `--neural` switches to a neural embedder and reranker (`pip install -e ".[neural]"`, downloads two small models). That path has not been tested yet.
- Dense search scans every eligible vector. That suits thousands of products; use a vector database for millions.
- Anyone who can run the CLI can use any `--user`. Add real authentication before serving other people.
- English only.
