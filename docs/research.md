# Research notes

Checked December 2026. "Read" means the paper or its abstract page was opened. "Search only" means the claim comes from search summaries, so check it before relying on it.

## What shaped the design

| Source | Finding | Effect here | Checked |
|---|---|---|---|
| [Monotonic Retrieval Paradox](https://neurips.cc/virtual/2026/169579), NeurIPS 2026 workshop | A superseded statement keeps its retrieval score and can outrank its replacement. An LLM-extraction memory served outdated values in 46% of eight-relation conversations. A closed-family, single-slot state machine was 100% accurate at every tested depth. | Closed slots. Validity decided before ranking ([002](../specs/002-memory.md)). | Read (abstract) |
| [MemStrata](https://arxiv.org/abs/2606.26511) | A deterministic (subject, relation, object) supersession rule with a bi-temporal ledger, no LLM call. RAG served superseded values 15–40% of the time; this got to about 0%. | Same idea, with slot and scope as the key. | Read (abstract) |
| [Shopping Companion](https://arxiv.org/html/2603.14864v1) | Splitting preference identification from shopping helps. Light user correction raised GPT-5 success from 65.0% to 68.5–70.0%. Perfect preferences gave only 79.0%. | Every memory write is echoed for correction. Verification is a separate step. | Read |
| [LLM semantic search for conversational queries](https://arxiv.org/html/2601.16492v1) | A fine-tuned Flan-T5-small reached 99.4% exact match on filter extraction, on synthetic data in one category. | A small extractor is a realistic later step once real queries exist. | Read |
| [What Is Your AI Agent Buying?](https://arxiv.org/abs/2508.02630) | LLM shopping agents show strong position biases that vary by model and version. | No LLM picks the order ([RNK-1](../specs/004-ranking-verification.md)). | Search only |
| [MemRerank](https://arxiv.org/abs/2603.29247) | Distilled preference memory beat no-memory, raw-history and off-the-shelf memory baselines, by up to 10.61 points in 1-in-5 selection. | Compact preferences feed the reranker, not raw history. | Search only |
| [SmartSearch](https://arxiv.org/abs/2603.15599) | For recall over raw conversation, ranking mattered more than structure. | A counterpoint: it applies to open-ended recall, not to deciding which size is current. The original wording is kept as evidence. | Search only |

## Claims from the starting brief that did not hold up

- **"Flan-T5 and LLaMA-3-8B exceed 97% on filter extraction with low latency."** The paper found for this uses Flan-T5-small only, reports 99.4%, and gives no latency figures.
- **"Only 1 of 15 live shopping agents remembers across visits."** This comes from [Alhena](https://alhena.ai/blog/ai-agent-memory-across-sessions/), a vendor of such agents. No independent replication was found.
- **"QMemBench."** No benchmark with this name was found. [MemConflict](https://arxiv.org/html/2605.20926) and [MemoryAgentBench](https://arxiv.org/html/2507.05257v3) are the closest matches.
- **Not checked:** the DoorDash, TrueFoundry, Walmart, Wharton and CARE references.

## What real product data changed

Testing on [WANDS](https://github.com/wayfair/WANDS) overturned several choices that looked fine on the synthetic catalog:

- A hard category filter dropped 33% of the products people rated Exact, and lowered nDCG@10 from 0.70 to 0.65 on queries that name a category.
- Storing one color per product made a color filter drop 69% of them.
- The offline embedder added nothing over keywords.
- A 20% weight on star ratings undid more than half of the gain from neural search in the top four results.
- A feature the LLM guessed, used as a hard filter, turned a request for a rug into mattress pads.
