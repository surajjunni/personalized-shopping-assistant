# 007 Real catalogs

**Goal.** Work on product data with gaps, without pretending to know what the data does not say. The reference dataset is [WANDS](https://github.com/wayfair/WANDS) (Wayfair, MIT license): 42,994 products, 480 shopper queries, about 233,000 human relevance ratings.

- **CAT-1** A loader converts the source files into the same catalog used everywhere else. No other module knows the source format.
- **CAT-2** Missing attributes are stored as unknown, never guessed. An unknown value does not satisfy a `require`.
- **CAT-3** When the shopper avoids something and a product does not state that attribute, the product may be shown, but its card says the attribute is not listed.
- **CAT-4** Missing prices stay missing. A product without a price never passes a price limit, its card says the price is not listed, and if nothing in the catalog has a price the reply says that instead of "nothing matches".
- **CAT-5** Categories that are not in the size table have no sizes, and the shopper is not asked for one.
- **CAT-6** Search quality is measured against human ratings with nDCG@10 and recall. Settings are chosen on one half of the queries and reported on the other half.
- **CAT-7** A product can have several colors and materials. `require` matches any of them, and `avoid` excludes a product if any of them matches, so "no leather" also catches leather trim.
- **CAT-8** With more than 50 categories, the product type is searched for and not used as a hard filter. On WANDS a hard category filter lost 33% of the products rated Exact.
- **CAT-9** In such a catalog, naming a different type of product starts a new search, like CON-2. Known product words decide this in code; for words the catalog does not use ("bookshelves" for "bookcases") the LLM's `new_search` flag decides.
- **CAT-10** In such a catalog, a required feature the shopper did not name is a guess, so it is treated as a preference. It can change the order but cannot remove products.
