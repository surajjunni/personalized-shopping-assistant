# Personalized Shopping Assistant

A conversational shopping assistant that remembers what you like, notices when you change your mind, and never shows a product that breaks your rules.

An LLM is used to understand messages. Ordinary code handles filters, memory, ranking and routing, so those parts are predictable and testable. It runs on your own machine with [Ollama](https://ollama.com), and any other LLM can be plugged in.

> **Status:** working prototype. It ships with a small synthetic catalog and can load 42,994 real furniture products. It has a terminal chat and a local web page. No checkout or login.

```
you> I'm a size 10 and I never wear leather
Should I save this for next time: no leather; size 10 (for shoes)? (yes / no) It already applies to this visit.

you> yes
Saved: no leather.
Saved: size 10 (for shoes).

you> show me waterproof hiking boots under $200
From your saved preferences: no leather, size 10, no suede.
Here are 4 that fit: ...

you> Bramblewood boots gave me blisters, never again
I want to be sure about the brand. Should I leave out Bramblewood from now on? (yes / just this time / no)
```

## Quick start

Needs Python 3.10+ and, for the default setup, Ollama.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ollama pull qwen3.5:9b
python -m shopping_assistant.web        # web page, opens in your browser
python -m shopping_assistant --trace    # or chat in the terminal
```

The first start downloads a 67 MB embedding model. Add `--basic-search` to skip it.

### The web page

It shows products as cards, and every active filter as a chip you can remove. Chips say whether a filter comes from this search, this chat or your saved preferences. A side panel lists what is saved about you, in your own words, with a button to remove each item or delete everything.

The page works only on your own computer: the server refuses other addresses and other sites, because there is no login. It uses port 8765 unless you pass `--port`. The options below work for both the page and the terminal.

### With real products

```bash
python -m shopping_assistant.wands --db wands.db   # downloads WANDS, about 96 MB
python -m shopping_assistant.web --db wands.db     # first start embeds the catalog, about 10 minutes on an M5
```

[WANDS](https://github.com/wayfair/WANDS) is a furniture dataset published by Wayfair under the MIT license. It has no prices, brands or stock levels. Prices and brands are shown as unknown, not made up, and every product is treated as available.

To run without any LLM: `python -m shopping_assistant --llm rules`

## Choosing an LLM

| `--llm` | Connects to | Needs |
|---|---|---|
| `ollama` or `ollama:<model>` | Local Ollama (default, `qwen3.5:9b`) | `OLLAMA_HOST` if not on localhost |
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
- **Asking first.** Nothing you say is saved until you say yes. If the LLM and the rules read a brand differently, it asks before searching.
- **Filtering first.** Hard limits are applied before search, on live price and stock.
- **Verification.** Before replying, live data is read again and every rule is re-checked by separate code.
- **No silent compromises.** If nothing fits, it says how many products each single relaxation would unlock.

## Specs

This project is spec-driven. Numbered requirements live in [`specs/`](specs/README.md), each has a test, and a test fails if one is missing. The research behind the design, including claims that did not hold up, is in [`docs/research.md`](docs/research.md).

```bash
pytest
python -m evals.run_eval
python -m evals.compare_models ollama:qwen3.5:9b ollama:gemma4:12b   # understanding, several models
python -m evals.confirm ollama:qwen3.5:9b                             # what asking first catches
python -m evals.search_real --neural                                 # search, against human ratings
```

## Results

Measured on an Apple M5 with 16 GB. Raw output is in [`evals/`](evals).

### Search on real products

240 real shopper queries from WANDS, scored against human relevance ratings. Settings were chosen on the other 240 queries.

| Search | nDCG@10 (1.0 is perfect) | Difference from keywords (95% interval) |
|---|---|---|
| Keywords only | 0.707 | |
| Keywords + offline embedder (`--basic-search`) | 0.698 | -0.030 to +0.011 |
| **Keywords + neural (default)** | **0.749** | **+0.022 to +0.060** |
| Keywords + neural + reranker (`--rerank`) | 0.762 | +0.031 to +0.077 |

The reranker adds about 0.2 s per search. Its gain over the default is within the noise (-0.006 to +0.031), so it is optional.

### Understanding messages

Messages read exactly right. The *new* cases were written before any model saw them.

| Model | Direct (8) | Indirect (12) | Earlier held-out (10) | New (30) | Median time |
|---|---|---|---|---|---|
| **`qwen3.5:9b` (default)** | 8 | 9 | 6 | **21** | **3.0 s** |
| `qwen3:8b` | 8 | 8 | 6 | 19 | 7.0 s |
| `gemma4:12b` | 8 | 9 | 6 | 19 | 4.7 s |
| `qwen3:14b` | 8 | 9 | 7* | not tested | 10.9 s |
| `ministral-3:14b` | 8 | 7 | 6* | not tested | 11.7 s |

\* Scored before a parser fix that had cost every model one of these cases. The default was scored on the final prompt, the others on a slightly earlier one. Timings are rough, because other work was running.

The models are close, so speed is the clearer reason for the default. **About 3 in 10 of the new indirect messages are still misread in some way.** Many misses are about whether a preference is lasting or only for now, but some reverse the meaning. This is the weakest part of the system.

### Asking first

With `qwen3.5:9b`, on 76 messages (16 of them new, written to be about brands):

| Check | Result |
|---|---|
| Misread brands that would have changed the results | 2, both now questioned first |
| Correctly read brands that were questioned anyway | 12 of 22 |
| Messages where something wrong would have been saved | 4, all now need a yes |

The price is extra questions: just over half of the correct brand readings still trigger one, mostly indirect phrasing such as "done with Aerolith for good". Two misreadings is a small sample. If the LLM and the rules make the same mistake about a brand, no question is asked. Misread colors, materials and features are not questioned unless they would be saved.

### Everything else

On the synthetic catalog, with no LLM:

| Check | Result |
|---|---|
| Hard-rule violations among 1,322 products shown | 0 |
| Finds a match when one exists: filter first / search first | 100% / 19% |
| Uses the current size after 8 successive statements: versioned memory / similarity search | 100% / 12% |

The memory row uses sentences the rules can parse, and its baseline is deliberately simple. It shows that the store works, not that every change of mind is understood.

## Using your own catalog

Load products with `Catalog.upsert` and `Catalog.set_offer`, then call `HybridIndex.refresh`, which re-embeds only what changed. Categories and their size systems are in `SIZE_GROUP`, and spelling variants in `ALIASES`. For a complete example, see [`wands.py`](shopping_assistant/wands.py).

## Limits

- Vector search is a linear scan. It takes about 10 ms for 43,000 products and stays usable to a few hundred thousand. Use a vector database beyond that.
- The search benchmark covers furniture only.
- Anyone who can use your computer account can use any `--user`. Add real authentication before serving other people.
- The web page handles one message at a time, and open chats are lost when the server stops. Saved preferences are kept.
- English only.
