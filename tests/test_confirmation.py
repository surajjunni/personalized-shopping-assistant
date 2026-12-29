import pytest

from shopping_assistant.confirm import read_answer
from shopping_assistant.models import SlotOp, TurnFrame
from shopping_assistant.pipeline import Session


def saved(bot):
    return {p.label() for p in bot.memory.current("u1")}


def cons(r):
    return {(s, v, p, src) for s, v, p, src in r.trace.get("constraints", [])}


def brands(r):
    return {(v, p) for s, v, p, _ in cons(r) if s == "brand"}


def reads(bot, msg, *ops, durable=False, **kw):
    """Make the 'LLM' return these brand operations for one message."""
    out = TurnFrame(intent=kw.pop("intent", "search"), ops=[SlotOp(slot="brand", action=a, value=v, durable=durable, evidence=msg) for a, v in ops], **kw)
    bot.extractor = type("E", (), {"extract": lambda *_: out})()


@pytest.mark.spec("ASK-1")
def test_saved_only_after_yes(bot, say):
    r = say("I never wear leather")
    assert "no leather" in r.text and "(yes / no)" in r.text and saved(bot) == set()
    assert "Saved: no leather" in say("yes").text and saved(bot) == {"no leather"}


@pytest.mark.spec("ASK-1")
def test_question_names_what_would_be_replaced(bot, say):
    say("I'm a size 10"); say("yes")
    assert 'replaces "size 10' in say("I'm a size 11 now").text and saved(bot) == {"size 10 (for shoes)"}
    say("no")
    assert saved(bot) == {"size 10 (for shoes)"}


@pytest.mark.spec("ASK-1")
def test_direct_commands_need_no_question(bot, say):
    say("I'm a size 10 and I never wear wool"); say("yes")
    r = say("forget my size")
    assert "(yes / no)" not in r.text and saved(bot) == {"no wool"}
    say("forget everything")
    assert saved(bot) == set()


@pytest.mark.spec("ASK-2")
@pytest.mark.parametrize("reply", ["no", "sneakers"])
def test_unsaved_statement_holds_all_visit_and_only_this_visit(bot, say, reply):
    say("I never wear leather and I'm a size 10")
    say(reply)
    r = say("sneakers")
    assert ("material", "leather", "avoid", "visit") in cons(r) and ("size", "10", "require", "visit") in cons(r)
    assert "saved preferences" not in r.text
    r = say("show me jackets")
    assert r.cards and ("material", "leather", "avoid", "visit") in cons(r) and not any(c[0] == "size" for c in cons(r))
    assert "For this visit only" in say("what do you remember about me?").text
    assert saved(bot) == set() and cons(say("sneakers", Session("u1"))) == set()


@pytest.mark.spec("ASK-2")
def test_unsaved_change_beats_saved_value_for_this_visit(bot, say):
    say("I'm a size 10"); say("yes")
    say("I'm a size 11 now"); say("no")
    assert ("size", "11", "require", "visit") in cons(say("sneakers"))
    assert ("size", "10", "require", "memory") in cons(say("sneakers", Session("u1")))


@pytest.mark.spec("ASK-3")
def test_disagreement_about_a_brand_is_asked_before_searching(bot, say, monkeypatch):
    msg = "Eastmark or Cinderpeak headphones, nobody else"
    reads(bot, msg, ("require", "Eastmark"), ("avoid", "Cinderpeak"), category="headphones")
    with monkeypatch.context() as m:
        m.setattr(bot.catalog, "eligible", lambda *a, **k: pytest.fail("searched"))
        r = say(msg)
    assert "show only Eastmark" in r.text and "leave out Cinderpeak" in r.text and r.cards == []
    r = say("yes")
    assert r.cards and brands(r) == {("Eastmark", "require"), ("Cinderpeak", "avoid")}


@pytest.mark.spec("ASK-3")
def test_no_drops_the_brand_and_keeps_the_rest(bot, say):
    msg = "Halcyra gave me blisters, waterproof hiking boots for snow"
    reads(bot, msg, ("require", "Halcyra"), category="hiking boots", search_text="snow")
    bot.extractor.extract(msg, None).ops.append(SlotOp(slot="feature", action="require", value="waterproof", evidence="waterproof"))
    bot.rules.explains = lambda *_: False
    bot.rules.extract = lambda *_: TurnFrame(intent="search")
    assert "Halcyra" in say(msg).text
    r = say("no")
    assert r.cards and brands(r) == set() and r.trace["query"] == "snow"
    assert ("feature", "waterproof", "require", "session") in cons(r)


@pytest.mark.spec("ASK-3")
def test_agreement_is_not_questioned(bot, say):
    msg = "Fennoway jackets for rainy commutes"
    reads(bot, msg, ("require", "Fennoway"), category="jackets", search_text="rainy commutes")
    r = say(msg)
    assert r.trace["understood_by"] == "llm" and r.cards and brands(r) == {("Fennoway", "require")}


@pytest.mark.spec("ASK-3")
def test_rules_alone_ask_when_they_did_not_understand_everything(bot, say):
    assert brands(say("Fennoway jackets")) == {("Fennoway", "require")}
    r = say("Bramblewood gave me blisters", Session("u1"))
    assert "Should I" in r.text and "asked" in r.trace


@pytest.mark.spec("ASK-4")
@pytest.mark.parametrize("text,want", [
    ("yes", ("yes", "")), ("Yes please!", ("yes", "")), ("ok", ("yes", "")), ("nope", ("no", "")), ("No thanks.", ("no", "")),
    ("don\u2019t save it", ("no", "")), ("just this time", ("once", "")), ("yes, but just for today", ("once", "")),
    ("yes, under $100", ("yes", "under $100")), ("no, I meant only Halcyra", ("no", "I meant only Halcyra")),
    ("yes but not wool", ("qualified", "")), ("no leather", (None, "no leather")), ("ok show me boots", (None, "ok show me boots")),
    ("no more than $50", (None, "no more than $50")), ("not black", (None, "not black")), ("sure-footed boots", (None, "sure-footed boots")),
])
def test_reading_answers(text, want):
    assert read_answer(text) == want


@pytest.mark.spec("ASK-4")
def test_answers_never_reach_the_llm_and_only_yes_saves(bot, say):
    bot.extractor = type("E", (), {"extract": lambda *_: pytest.fail("LLM called")})()
    for reply in ("no", "yes but not wool", "no suede"):
        say("I never wear leather and I hate wool")
        say(reply)
        assert saved(bot) == set()
    say("I never wear leather")
    r = say("yes, sneakers under $150")
    assert saved(bot) == {"no leather"} and r.cards and all(c.offer.price <= 150 for c in r.cards)


@pytest.mark.spec("ASK-5")
def test_one_question_never_repeated_unless_restated(bot, say):
    r = say("I never wear leather, show me sneakers")
    assert r.text.count("?") == 1
    r = say("in black")
    assert "for next time" not in r.text
    say("yes")
    assert saved(bot) == set()
    assert "for next time" in say("I never wear leather").text


@pytest.mark.spec("ASK-5")
def test_ignored_brand_question_is_disclosed(bot, say):
    msg = "gone right off Halcyra, sneakers"
    reads(bot, msg, ("avoid", "Halcyra"), category="sneakers")
    say(msg)
    r = say("under $150")
    assert "haven't filtered by Halcyra" in r.text and r.cards and brands(r) == set()


@pytest.mark.spec("ASK-6")
def test_no_question_when_nothing_would_change_or_for_a_gift(bot, say):
    say("I never wear leather"); say("yes")
    assert "for next time" not in say("I never wear leather").text
    say("sneakers for my dad")
    assert "for next time" not in say("I love red").text and saved(bot) == {"no leather"}


@pytest.mark.spec("ASK-7")
@pytest.mark.parametrize("reply,kept", [("yes", {"no Halcyra"}), ("just this time", set())])
def test_lasting_brand_can_be_saved_or_used_once(bot, say, reply, kept):
    msg = "I've gone right off Halcyra, sneakers"
    reads(bot, msg, ("avoid", "Halcyra"), durable=True, category="sneakers")
    assert "just this time" in say(msg).text
    r = say(reply)
    assert r.cards and brands(r) == {("Halcyra", "avoid")} and saved(bot) == kept
    assert "for next time" not in r.text


@pytest.mark.spec("ASK-3", "ASK-5")
def test_brand_question_comes_first_then_saving(bot, say):
    msg = "I'm vegan and gone right off Halcyra, sneakers"
    reads(bot, msg, ("avoid", "Halcyra"), category="sneakers")
    bot.extractor.extract(msg, None).ops.append(SlotOp(slot="feature", action="require", value="vegan", durable=True, evidence="I'm vegan"))
    assert "for next time" not in say(msg).text
    assert "for next time: only vegan" in say("yes").text
    say("yes")
    assert saved(bot) == {"only vegan"}


@pytest.mark.spec("ASK-6")
def test_dropping_a_brand_filter_only_asks_if_one_is_set(bot, say):
    msg = "doesn't matter who makes it"
    reads(bot, msg, ("clear", None))
    say("sneakers")
    assert "asked" not in say(msg).trace
    say("Fennoway sneakers")
    assert "asked" in say(msg).trace and brands(say("yes")) == set()
