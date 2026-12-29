# 004 Ranking and verification

- **RNK-1** Rank by relevance, soft-preference match and review-adjusted rating, with fixed visible weights. No LLM chooses the order, because LLM pickers are sensitive to list position.
- **RNK-4** Ratings are close to a tie-breaker: their weight is at most 5%. On real queries a 20% weight lowered nDCG@4 from 0.762 to 0.736.
- **RNK-2** Ratings are smoothed by review count, so one 5-star review does not beat hundreds of 4.6s.
- **RNK-3** At most two products per brand appear in a list, unless a brand was required, the brand is unknown, or there are too few alternatives.
- **VER-1** Just before replying, live offers are re-read and every hard constraint is re-checked in Python, independently of the SQL filter. Failures are dropped.
- **VER-2** If nothing matches, say so. Never relax a constraint silently.
- **VER-3** When nothing matches, report how many products would match if each single constraint were dropped.
