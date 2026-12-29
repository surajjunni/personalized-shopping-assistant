# 003 Retrieval and live data

**Goal.** Find relevant products that satisfy every hard constraint now.

- **RET-1** Price and stock are never written to the search index. They are read from live tables at decision time.
- **RET-2** Hard constraints are applied in SQL before scoring, so a strict filter cannot empty a top-k list that had matches further down.
- **RET-3** BM25 and dense rankings are combined with reciprocal rank fusion. The CLI uses neural embeddings by default, because on real queries they beat keywords and the offline embedder did not ([results](../evals/results-search-neural.json)).
- **RET-4** Refreshing the index re-embeds only products whose indexed text, or the embedding model, changed. A price change re-embeds nothing.
- **RET-5** Several required brands, colors or materials mean "any of these". Required features must all be present.
- **RET-6** A size constraint means that size is in stock, not that the product exists in it.
- **RET-7** Avoiding a material also avoids materials made of it: "no leather" excludes suede. The implied rule is shown to the shopper, and "suede is fine" lifts it.
