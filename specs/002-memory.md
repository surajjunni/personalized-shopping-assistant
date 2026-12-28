# 002 Preference memory

**Goal.** Remember lasting preferences across sessions, and always act on the current one.

**Why.** Similarity search has no notion of "no longer true", so an old preference can outrank its replacement. Here validity is decided by keys and time, before any ranking.

- **MEM-1** Each preference stores slot, value, polarity, scope, evidence, session, and the interval in which it was valid.
- **MEM-2** Single-valued slots (size, prices, rating) hold one current value per scope. A new value closes the old one and links to it.
- **MEM-3** For other slots, a new statement about the same value replaces the old one: "I like suede" replaces "no suede".
- **MEM-4** Nothing is overwritten. `as_of(t)` returns what was believed at time `t`.
- **MEM-5** Scope is everything, a size group, or a category. On read, the narrowest applicable scope wins.
- **MEM-6** A newer, broader statement closes older, narrower ones on the same key: "no leather at all" ends "leather is fine for boots".
- **MEM-7** The shopper can list preferences and make the assistant stop using them. `erase_user` physically deletes everything held for that user.
- **MEM-8** Users are isolated from each other.
- **MEM-9** A lasting "only" statement ("I only buy Fennoway") replaces earlier "only" statements on that slot. Values named together in one message are all kept.
- **MEM-10** "X is fine for boots" while X is avoided in general is stored as a narrower exception. The general rule stays.
