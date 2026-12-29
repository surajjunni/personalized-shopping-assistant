import random

import pytest
from conftest import make_product

from shopping_assistant import ranking
from shopping_assistant.models import Card, Constraint, LiveOffer
from shopping_assistant.pipeline import Session
from shopping_assistant.ranking import RankRelevance, pick, quality, rerank, violations

OFFER = LiveOffer(50, {"10": 1})


@pytest.mark.spec("RNK-1")
def test_order_uses_soft_preferences_and_is_deterministic():
    ps = [make_product("A", color="red"), make_product("B", color="blue")]
    likes_blue = [Constraint("color", "blue", "prefer")]
    run = lambda: [c.product.id for c in rerank("", ps, {"A": OFFER, "B": OFFER}, likes_blue, RankRelevance())]
    assert run() == run() == ["B", "A"]


@pytest.mark.spec("RNK-2")
def test_few_reviews_do_not_beat_many():
    assert quality(make_product("A", rating=4.6, reviews=500)) > quality(make_product("B", rating=5.0, reviews=1))


@pytest.mark.spec("RNK-4")
def test_rating_only_breaks_near_ties():
    assert ranking.W_QUALITY <= 0.05
    ps = [make_product("A", rating=3.5, reviews=500), *(make_product(f"M{i}", rating=3.5, reviews=500) for i in range(9)), make_product("Z", rating=5, reviews=500)]
    order = [c.product.id for c in rerank("q", ps, {p.id: OFFER for p in ps}, [], RankRelevance())]
    assert order[0] == "A" and order[-1] == "Z"


@pytest.mark.spec("RNK-3")
def test_unknown_brands_are_not_capped():
    cards = [Card(make_product(str(i), brand=""), OFFER) for i in range(3)] + [Card(make_product("9", brand="Y"), OFFER)]
    assert [c.product.id for c in pick(cards, 3)] == ["0", "1", "2"]


@pytest.mark.spec("RNK-3")
def test_brand_cap_and_backfill():
    cards = [Card(make_product(str(i), brand="X"), OFFER) for i in range(4)] + [Card(make_product("9", brand="Y"), OFFER)]
    assert [c.product.id for c in pick(cards, 3)] == ["0", "1", "9"]
    assert len(pick(cards[:4], 3)) == 3


@pytest.mark.spec("VER-1")
def test_change_between_filter_and_reply_is_caught(small):
    small.add("A"); small.add("B")
    bot = small.assistant()
    real, calls = small.catalog.offers, []

    def offers(ids):  # A sells out after ranking has read it
        if len(calls) == 1:
            small.catalog.set_offer("A", stock={str(n): 0 for n in range(6, 14)})
        calls.append(1)
        return real(ids)

    small.catalog.offers = offers
    r = bot.handle(Session("u"), "sneakers")
    assert [c.product.id for c in r.cards] == ["B"]
    assert r.trace["rejected"] == {"A": ["out of stock"]}


@pytest.mark.spec("VER-1")
def test_verifier_and_sql_filter_agree(bot):
    """Differential test: two independent implementations over random constraint sets."""
    rng, vocab = random.Random(1), bot.vocab.values
    products = bot.catalog.products()
    offers = bot.catalog.offers(products)
    nonempty = 0
    for _ in range(300):
        cat = rng.choice(vocab["category"] + [None])
        cs = []
        for slot in rng.sample(["brand", "color", "material", "feature", "size", "price_max", "price_min", "rating_min"], rng.randint(0, 3)):
            if slot.startswith("price"):
                cs.append(Constraint(slot, str(rng.randint(20, 300)), "require"))
            elif slot == "rating_min":
                cs.append(Constraint(slot, str(rng.choice([3.5, 4, 4.5])), "require"))
            elif slot == "size":
                cs.append(Constraint(slot, rng.choice(vocab["size"]), "require"))
            else:
                pol = rng.choice(["require", "avoid", "prefer"])
                cs += [Constraint(slot, v, pol) for v in rng.sample(vocab[slot], rng.randint(1, 2))]
        by_sql = bot.catalog.eligible(cat, cs)
        assert by_sql == {i for i, p in products.items() if not violations(p, offers.get(i), cat, cs)}
        nonempty += bool(by_sql)
    assert nonempty > 100


@pytest.mark.spec("VER-2", "VER-3")
def test_no_match_is_honest_and_counts_alternatives(small):
    small.add("A", color="black", price=100)
    small.add("B", color="black", price=110)
    small.add("C", color="red", price=20)
    r = small.assistant().handle(Session("u"), "black sneakers under $50")
    assert r.cards == [] and "Nothing in stock" in r.text
    assert 'Without "at most $50" there would be 2.' in r.text
    assert 'Without "black" there would be 1.' in r.text
