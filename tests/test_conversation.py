import pytest

from shopping_assistant.llm import CardNote, Written
from shopping_assistant.pipeline import Session


def cons(r):
    return {(s, v, p) for s, v, p, _ in r.trace["constraints"]}


@pytest.mark.spec("CON-1")
def test_non_search_routes_do_not_search(bot, say, monkeypatch):
    shown = say("sneakers").cards
    monkeypatch.setattr(bot.index, "search", lambda *a, **k: pytest.fail("searched"))
    monkeypatch.setattr(bot.catalog, "eligible", lambda *a, **k: pytest.fail("filtered"))
    assert [c.product.id for c in say("compare 1 and 3").cards] == [shown[0].product.id, shown[2].product.id]
    assert [c.product.id for c in say("tell me more about the second one").cards] == [shown[1].product.id]
    assert "numbers" in say("compare 1 and 9").text
    assert "don't have any saved" in say("what do you know about me?").text


@pytest.mark.spec("CON-2")
def test_refine_then_change_category(say):
    say("black sneakers")
    assert cons(say("under $120")) == {("color", "black", "require"), ("price_max", "120", "require")}
    assert cons(say("make it red")) == {("color", "red", "require"), ("price_max", "120", "require")}
    assert cons(say("show me backpacks")) == set()


@pytest.mark.spec("CON-3")
def test_session_overrides_memory_without_changing_it(bot, say):
    say("I never wear leather and I'm a size 10"); say("yes")
    r = say("leather sneakers this time")
    assert "exception" in r.text and all(c.product.material == "leather" for c in r.cards) and r.cards
    assert {p.label() for p in bot.memory.current("u1")} == {"no leather", "size 10 (for shoes)"}
    later = say("sneakers", Session("u1"))
    assert all(c.product.material not in ("leather", "suede") for c in later.cards)
    assert "instead of your usual size 10" in say("in size 9").text


@pytest.mark.spec("CON-3")
def test_durable_change_mid_search_takes_effect(say):
    say("sneakers in size 9")
    r = say("I'm a size 12 now")
    assert ("size", "12", "require") in cons(r) and ("size", "9", "require") not in cons(r)


@pytest.mark.spec("CON-4")
def test_gift_mode_neither_reads_nor_writes_memory(bot, say):
    say("I'm a size 10 and I never wear leather"); say("yes")
    assert cons(say("sneakers for my dad")) == set()
    say("I love red")
    assert not any(p.value == "red" for p in bot.memory.current("u1"))
    assert ("size", "10", "require") in cons(say("now running shoes for me"))


@pytest.mark.spec("CON-5")
def test_asks_when_there_is_nothing_to_go_on(say):
    r = say("can you help me find something")
    assert r.cards == [] and r.text.count("?") == 1


@pytest.mark.spec("CON-6", "CON-7")
def test_writes_are_echoed_and_use_is_disclosed(say):
    say("I'm a size 10")
    assert "Saved: size 10" in say("yes").text
    assert 'replaces "size 10' in say("I'm now a size 11").text
    assert "Saved: size 11" in say("yes").text
    r = say("running shoes", Session("u1"))
    assert "From your saved preferences: size 11" in r.text and all(c.offer.stock["11"] > 0 for c in r.cards)


class Writer:
    def __init__(self, make):
        self.make = make

    def write(self, message, constraints, cards):
        return self.make(cards)


@pytest.mark.spec("CON-8")
def test_grounded_text_is_used(bot, say):
    bot.writer = Writer(lambda cs: Written(intro="Good picks for your walk.", notes=[CardNote(product_id=c.product.id, reason=f"It is {c.product.color}.") for c in cs]))
    r = say("sneakers")
    assert "Good picks for your walk." in r.text and "writer_fallback" not in r.trace


@pytest.mark.spec("CON-8")
@pytest.mark.parametrize("bad", [
    lambda cs: Written(intro="Only $1 today!", notes=[]),
    lambda cs: Written(intro="Nice.", notes=[CardNote(product_id="P999", reason="Great.")]),
    lambda cs: Written(intro="Nice.", notes=[CardNote(product_id=cs[0].product.id, reason="Fully noise-cancelling.")]),
    lambda cs: Written(intro="All are aluminum.", notes=[]),
])
def test_ungrounded_text_is_replaced(bot, say, bad):
    bot.writer = Writer(bad)
    r = say("sneakers")
    assert r.trace["writer_fallback"] and r.cards and r.text.startswith("Here are")


@pytest.mark.spec("CON-9")
def test_cheaper_is_computed_from_shown_prices(say):
    low = min(c.offer.price for c in say("sneakers").cards)
    assert all(c.offer.price < low for c in say("anything cheaper?").cards)


@pytest.mark.spec("CON-9")
def test_cheaper_with_nothing_shown_asks(say):
    assert "Cheaper than what?" in say("cheaper sneakers").text


def test_forget_all(bot, say):
    say("I love blue"); say("yes")
    assert "stopped using 1" in say("forget everything about me").text
    assert bot.memory.current("u1") == []
