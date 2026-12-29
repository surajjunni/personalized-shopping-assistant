import pytest

from shopping_assistant.models import Constraint, Product, SlotOp, TurnFrame
from shopping_assistant.pipeline import Session
from shopping_assistant.wands import to_product

ROW = {"product_id": "7", "product_name": "Kaylin gray armchair", "product_class": "Accent Chairs", "product_description": "a chair",
       "product_features": "upholsterycolor:navy|upholsterymaterial:faux leather|framematerial:solid wood|outdooruse:no|foldable : yes|dsprimaryproductstyle : modern",
       "average_rating": "4.5", "review_count": "12.0"}


@pytest.mark.spec("CAT-1", "CAT-7")
def test_loader_keeps_every_stated_value():
    p = to_product(ROW)
    assert (p.id, p.category, p.rating, p.reviews) == ("7", "accent chairs", 4.5, 12)
    assert p.values("color") == {"gray", "navy"}
    assert p.values("material") == {"faux leather", "wood"}  # not real leather
    assert p.values("feature") == {"foldable", "modern"}


@pytest.mark.spec("CAT-2")
def test_unknown_stays_unknown():
    p = to_product({**ROW, "product_name": "Kaylin chair", "product_features": "", "average_rating": "", "review_count": ""})
    assert p.color == p.material == p.brand == "" and p.values("color") == set() and p.rated() == "no reviews yet"


@pytest.mark.spec("CAT-2", "CAT-3")
def test_require_needs_a_fact_and_avoid_flags_a_gap(small):
    small.add("KNOWN", material="canvas"); small.add("BLANK", material=""); small.add("BAD", material="leather")
    bot = small.assistant()
    assert small.catalog.eligible(None, [Constraint("material", "canvas", "require")]) == {"KNOWN"}
    r = bot.handle(Session("u"), "sneakers, no leather")
    reasons = {c.product.id: c.reason for c in r.cards}
    assert set(reasons) == {"KNOWN", "BLANK"}
    assert "material not listed" in reasons["BLANK"] and "not listed" not in reasons["KNOWN"]


@pytest.mark.spec("CAT-4")
def test_missing_prices(small):
    p = small.add("A"); small.add("B", price=30)
    small.catalog.bulk_load([(p, None, {"10": 1})])
    bot, s = small.assistant(), Session("u")
    assert "price not listed" in bot.handle(s, "sneakers").text
    assert [c.product.id for c in bot.handle(s, "under $50").cards] == ["B"]
    small.catalog.bulk_load([(bot.catalog.products(["B"])["B"], None, {"10": 1})])
    assert "doesn't list prices" in bot.handle(s, "under $50").text
    assert bot.handle(s, "any price").cards


@pytest.mark.spec("CAT-7")
def test_avoid_catches_secondary_material(small):
    small.catalog.upsert(Product("T", "Trim", "sneakers", "X", "black", "canvas", (), "", 4, 9, materials=("canvas", "leather")))
    small.catalog.set_offer("T", 10, {"10": 1})
    assert small.catalog.eligible(None, [Constraint("material", "leather", "avoid")]) == set()
    assert small.catalog.eligible(None, [Constraint("material", "leather", "require")]) == {"T"}


@pytest.fixture
def furniture(small):
    for i in range(60):
        small.add(f"Z{i}", category=f"widget {i}s", desc="filler")
    small.add("SOFA", category="sofas", color="gray", material="leather", desc="gray sofa", features=("waterproof",)); small.add("RUG", category="area rugs", color="blue", desc="blue rug")
    return small.assistant()


@pytest.mark.spec("CAT-5", "CAT-8")
def test_many_categories_are_searched_not_filtered(furniture):
    assert furniture.vocab.values["category"] == [] and {"sofa", "rug"} <= furniture.vocab.type_words
    s = Session("u")
    r = furniture.handle(s, "sofa")
    assert s.category is None and r.cards[0].product.id == "SOFA" and "What size" not in r.text


@pytest.mark.spec("CAT-9")
def test_new_product_type_starts_over(furniture):
    s = Session("u")
    furniture.handle(s, "gray sofa")
    assert ("color", "gray", "require", "session") in furniture.handle(s, "waterproof").trace["constraints"]
    r = furniture.handle(s, "show me a rug")
    assert r.trace["query"] == "rug" and r.trace["constraints"] == [] and r.cards[0].product.id == "RUG"


@pytest.mark.spec("CAT-9")
def test_new_search_flag_covers_words_the_catalog_does_not_use(furniture):
    s = Session("u")
    furniture.handle(s, "blue rug")
    furniture.extractor = type("E", (), {"extract": lambda *_: TurnFrame(intent="search", search_text="bookshelves", new_search=True)})()
    r = furniture.handle(s, "what about bookshelves")
    assert r.trace["query"] == "bookshelves" and r.trace["constraints"] == []


@pytest.mark.spec("CAT-10")
def test_guessed_feature_only_reorders(furniture):
    guess = SlotOp(slot="feature", action="require", value="waterproof", evidence="hides stains")
    furniture.extractor = type("E", (), {"extract": lambda *_: TurnFrame(intent="search", search_text="rug", ops=[guess])})()
    r = furniture.handle(Session("u"), "a rug that hides stains")
    assert ("feature", "waterproof", "prefer", "session") in r.trace["constraints"] and "RUG" in {c.product.id for c in r.cards}
    r = furniture.handle(Session("u"), "waterproof sofa")
    assert ("feature", "waterproof", "require", "session") in r.trace["constraints"]


@pytest.mark.spec("CAT-1")
def test_colors_do_not_leak_into_materials():
    p = to_product({**ROW, "product_name": "grey steel stool", "product_features": "color:grey|material:grey fabric"})
    assert p.values("color") == {"gray"} and p.values("material") == {"metal"}


@pytest.mark.spec("CAT-6")
def test_ndcg_and_split():
    from evals.search_real import ndcg
    gains = {"a": 1.0, "b": 0.5, "c": 0.0}
    assert ndcg(["a", "b", "c"], gains) == 1.0
    assert ndcg(["c", "b", "a"], gains) < ndcg(["b", "a", "c"], gains) < 1
    assert ndcg(["x"], gains) == 0
