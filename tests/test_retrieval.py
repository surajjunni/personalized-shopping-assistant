import pytest

from shopping_assistant.models import Constraint
from shopping_assistant.retrieval import index_text, rrf


@pytest.mark.spec("RET-1")
def test_live_changes_show_without_reindexing(small):
    p = small.add("A", price=123.45)
    small.index()
    assert "123" not in index_text(p)
    small.catalog.set_offer("A", price=80)
    assert small.catalog.eligible(None, [Constraint("price_max", "90", "require")]) == {"A"}


@pytest.mark.spec("RET-2")
def test_filter_runs_before_scoring(small):
    for i in range(30):
        small.add(f"X{i:02}", price=500, desc="perfect rainy commute shoe")
    small.add("CHEAP", price=20, desc="plain")
    ok = small.catalog.eligible(None, [Constraint("price_max", "50", "require")])
    assert small.index().search("rainy commute", ok, k=5) == ["CHEAP"]


@pytest.mark.spec("RET-3")
def test_rrf_rewards_agreement():
    assert rrf([["a", "b", "c"], ["b", "d", "a"]])[0] == "b"
    assert rrf([[], ["x"]]) == ["x"]


@pytest.mark.spec("RET-4")
def test_delta_refresh(small):
    small.add("A"); small.add("B")
    ix = small.index()
    assert ix.refresh(small.catalog)["embedded"] == 0
    small.catalog.set_offer("A", price=1)
    assert ix.refresh(small.catalog)["embedded"] == 0
    small.add("A", desc="now for kayaking")
    assert ix.refresh(small.catalog) == {"embedded": 1, "removed": 0, "unchanged": 1}
    assert ix.sparse("kayaking", {"A", "B"}, 5) == ["A"]


@pytest.mark.spec("RET-5")
def test_any_brand_all_features(small):
    small.add("A", brand="Aerolith", features=("vegan", "cushioned"))
    small.add("B", brand="Fennoway", features=("vegan",))
    small.add("C", brand="Halcyra", features=("vegan", "cushioned"))
    brands = [Constraint("brand", b, "require") for b in ("Aerolith", "Fennoway")]
    feats = [Constraint("feature", f, "require") for f in ("vegan", "cushioned")]
    assert small.catalog.eligible(None, brands) == {"A", "B"}
    assert small.catalog.eligible(None, feats) == {"A", "C"}


@pytest.mark.spec("RET-6")
def test_size_means_in_stock(small):
    small.add("A", stock={"9": 3, "10": 0})
    small.add("B", stock={"10": 1})
    assert small.catalog.eligible("sneakers", [Constraint("size", "10", "require")]) == {"B"}


@pytest.mark.spec("RET-7")
def test_no_leather_excludes_suede_until_told_otherwise(say):
    r = say("I never wear leather, show me hiking boots")
    assert {c.product.material for c in r.cards} == {"nylon"} and "no suede" in r.text
    say("yes")
    r = say("I'm fine with suede these days")
    assert ("material", "suede", "avoid", "memory") not in r.trace["constraints"]
    assert ("material", "leather", "avoid", "memory") in r.trace["constraints"]
