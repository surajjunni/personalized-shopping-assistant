# Specs

The specs are the source of truth. The order of work is **spec → test → code**.

1. Change or add a requirement here first. Each one has an ID such as `MEM-3`.
2. Add a test marked `@pytest.mark.spec("MEM-3")`.
3. Change the code until it passes.

`tests/test_traceability.py` fails if a requirement has no test, or a test cites a requirement that does not exist.

| Spec | Covers |
|---|---|
| [001-understanding](001-understanding.md) | Turning a message into a typed frame |
| [002-memory](002-memory.md) | Versioned preferences and supersession |
| [003-retrieval](003-retrieval.md) | Index, hybrid search, hard filters, live data |
| [004-ranking-verification](004-ranking-verification.md) | Reranking, verification, relaxation |
| [005-conversation](005-conversation.md) | Controller, session state, grounded replies |
| [006-llm-providers](006-llm-providers.md) | The adapter that lets any LLM plug in |
| [007-real-catalogs](007-real-catalogs.md) | Product data with gaps, and measuring search on real queries |
| [008-confirmation](008-confirmation.md) | Asking before saving, or acting on an uncertain brand |
| [009-web-ui](009-web-ui.md) | The local web page and its API |

Out of scope for v1: checkout and payment, authentication, learning from clicks or purchases, model training.
