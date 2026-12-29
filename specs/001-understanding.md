# 001 Understanding

**Goal.** Convert one shopper message into a `TurnFrame`: intent, category, soft search text, and slot operations. Nothing downstream reads the raw message.

**Why.** One misread preference corrupts every later step, so what enters the system is checked by code, whichever extractor produced it.

- **UND-1** Slots are a closed set: brand, color, material, feature, size, price_max, price_min, rating_min. Each operation is `require`, `avoid`, `prefer` or `clear`.
- **UND-2** Every operation carries the shopper's exact words as evidence. An operation whose evidence is not in the latest message is discarded.
- **UND-3** Values are mapped to catalog vocabulary. A brand, color, material or size the shopper named that the catalog does not have is reported, never silently dropped or guessed. An unlisted feature the shopper named becomes a search word. Unknown values the shopper did not say are ignored.
- **UND-4** A price, rating or size must be supported by its evidence: the same number in digits, or a number in words. Otherwise it is discarded, so a value repeated from context cannot become a new memory.
- **UND-5** An operation is durable only when stated as a lasting fact ("I'm a size 10", "I never wear leather"). "Under $100" is for this search only.
- **UND-6** Extraction works offline with rules, and with any LLM provider ([006](006-llm-providers.md)) through the same `TurnFrame` contract. If the LLM fails for a transient reason or gives unusable output, the turn falls back to rules and the trace says so. Configuration errors are raised, not hidden.
- **UND-7** Fast path: when the rules account for every meaningful word and number in a message, the LLM is not called. Double negatives, "not only", and "but" or "except" constructions the rules do not know always go to the LLM. "Anything but white" means avoid white.
- **UND-8** LLM output is normalised by code: a comma-separated value becomes one operation per value, a message that only states lasting preferences is a `preference` rather than a search, and search text never contains avoided values.
- **UND-9** If a price or rating limit was given but could not be read, the reply says so. A limit is never dropped silently.
