import pytest
from pydantic import ValidationError

from shopping_assistant.llm import LLMExtractor
from shopping_assistant.models import SlotOp, TurnFrame
from shopping_assistant.providers import LLMConfigError, LLMUnusable
from shopping_assistant.understanding import Context, check_frame


def op(slot="material", action="avoid", value="leather", evidence="no leather", **kw):
    return SlotOp(slot=slot, action=action, value=value, evidence=evidence, **kw)


def frame(*ops, **kw):
    return TurnFrame(intent="search", ops=list(ops), **kw)


def extract(bot, text):
    return check_frame(bot.rules.extract(text, Context()), text, bot.vocab).frame


def slots(f):
    return {(o.slot, o.action, o.value) for o in f.ops}


@pytest.mark.spec("UND-1")
def test_slots_and_actions_are_closed():
    with pytest.raises(ValidationError):
        op(slot="mood")
    with pytest.raises(ValidationError):
        op(action="maybe")


@pytest.mark.spec("UND-2")
def test_invented_preference_is_discarded(bot):
    got = check_frame(frame(op(), op(value="wool", evidence="hates wool")), "Boots, no leather please", bot.vocab)
    assert slots(got.frame) == {("material", "avoid", "leather")}
    assert len(got.dropped) == 1


@pytest.mark.spec("UND-3")
def test_values_are_canonical_and_unknown_ones_reported(bot, say):
    got = check_frame(frame(op("color", "require", "Grey", "grey"), op("brand", "require", "Nike", "nike")), "grey nike", bot.vocab)
    assert slots(got.frame) == {("color", "require", "gray")}
    assert got.unknown == ["Nike"]
    bot.extractor = type("E", (), {"extract": lambda *_: frame(op("brand", "require", "Nike", "nike"), category="sneakers")})()
    assert 'don\'t have "Nike"' in say("nike sneakers").text


@pytest.mark.spec("UND-4")
def test_number_must_agree_with_evidence(bot):
    msg = "under $120"
    assert not check_frame(frame(op("price_max", "require", "100", msg)), msg, bot.vocab).frame.ops
    assert check_frame(frame(op("price_max", "require", "$120", msg)), msg, bot.vocab).frame.ops[0].value == "120"
    assert check_frame(frame(op("price_max", "require", "1200", "under 1,200")), "under 1,200", bot.vocab).frame.ops


@pytest.mark.spec("UND-5")
@pytest.mark.parametrize("text,durable", [
    ("I'm a size 10", True), ("I never wear leather", True), ("I love blue", True), ("I'm allergic to wool", True),
    ("under $100", False), ("in black", False), ("no leather", False), ("I'd like black", False), ("size 10", False),
    ("I never wear leather but today leather is fine", None),
])
def test_durability(bot, text, durable):
    ops = extract(bot, text).ops
    if durable is None:
        assert [o.durable for o in ops] == [True, False]
    else:
        assert ops and all(o.durable == durable for o in ops)


@pytest.mark.spec("UND-6")
@pytest.mark.parametrize("text,expected", [
    ("waterproof hiking boots under $150, no leather", {("feature", "require", "waterproof"), ("price_max", "require", "150"), ("material", "avoid", "leather")}),
    ("black or blue sneakers between $50 and $90", {("color", "require", "black"), ("color", "require", "blue"), ("price_min", "require", "50"), ("price_max", "require", "90")}),
    ("noise cancelling headphones, 4.5 stars or better", {("feature", "require", "noise-cancelling"), ("rating_min", "require", "4.5")}),
    ("ideally green", {("color", "prefer", "green")}),
    ("jackets in size M", {("size", "require", "M")}),
    ("jackets up to $99.50", {("price_max", "require", "99.5")}),
    ("any color is fine", {("color", "clear", None)}),
    ("I'm a 10k runner", set()),
])
def test_offline_rules(bot, text, expected):
    assert slots(extract(bot, text)) == expected


class FakeProvider:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.content = result, error, None

    def complete_json(self, system, content, schema):
        self.content = content
        if self.error:
            raise self.error
        return self.result


@pytest.mark.spec("UND-6")
def test_llm_path_uses_same_contract_and_falls_back(bot, say):
    provider = FakeProvider(frame(op("feature", "require", "waterproof", "keep my feet dry"), category="hiking boots"))
    bot.extractor = LLMExtractor(bot.vocab, provider)
    r = say("boots that keep my feet dry")
    assert r.cards and all("waterproof" in c.product.features for c in r.cards)
    assert "keep my feet dry" in provider.content

    bot.extractor = LLMExtractor(bot.vocab, FakeProvider(error=LLMUnusable("timeout")))
    r = say("snazzy sneakers")
    assert r.trace["extractor_fallback"] == "timeout" and r.cards


@pytest.mark.spec("UND-6")
def test_configuration_errors_are_not_hidden(bot, say):
    bot.extractor = LLMExtractor(bot.vocab, FakeProvider(error=LLMConfigError("no key")))
    with pytest.raises(LLMConfigError):
        say("snazzy sneakers")


@pytest.mark.spec("UND-7")
@pytest.mark.parametrize("text,fast", [
    ("black sneakers under $90", True), ("cheaper", True), ("I'm a size 10 and I never wear leather", True), ("compare 1 and 2", True), ("hello", True),
    ("my feet get soaked, need boots", False), ("I don't hate leather", False), ("not only black", False), ("black sneakers for 90", False),
    ("wool makes me itch", False), ("I used to love blue", False),
    ("nothing but black", False), ("anything but white", True),
])
def test_fast_path_only_when_fully_explained(bot, say, text, fast):
    provider = FakeProvider(frame())
    bot.extractor = LLMExtractor(bot.vocab, provider)
    say(text)
    assert (provider.content is None) == fast


@pytest.mark.spec("UND-8")
def test_llm_output_is_normalised(bot):
    msg = "leather, wool: none of those, ever"
    got = check_frame(frame(op(value="leather, wool", evidence=msg, durable=True), search_text="no wool materials"), msg, bot.vocab).frame
    assert slots(got) == {("material", "avoid", "leather"), ("material", "avoid", "wool")}
    assert (got.intent, got.search_text) == ("preference", "")
    msg = "warm jacket, no wool"
    got = check_frame(frame(op(value="wool", evidence="no wool"), category="jackets", search_text="warm wool"), msg, bot.vocab).frame
    assert got.search_text == "warm"


@pytest.mark.spec("UND-4", "UND-9")
def test_replay_of_live_model_mistakes(bot, say):
    """Seen from a real local model: a price with an operator in it, and a size repeated from context."""
    say("I'm a size 10"); say("yes")
    msg = "my feet get soaked on the way to work, need boots, nothing over 200"
    bot.extractor = LLMExtractor(bot.vocab, FakeProvider(frame(
        op("size", "require", "10", msg, durable=True, applies_to="hiking boots"),
        op("price_max", "require", "=>$200", "nothing over 200"), category="hiking boots")))
    r = say(msg)
    assert r.cards and all(c.offer.price <= 200 for c in r.cards)
    assert [p.label() for p in bot.memory.current("u1")] == ["size 10 (for shoes)"]


@pytest.mark.spec("UND-9")
def test_unreadable_limit_is_disclosed(bot, say):
    bot.extractor = LLMExtractor(bot.vocab, FakeProvider(frame(op("price_max", "require", "low", "a sensible sum"), category="sneakers")))
    assert "didn't catch your price limit" in say("sneakers for a sensible sum").text


@pytest.mark.spec("UND-4")
@pytest.mark.parametrize("slot,value,evidence,kept", [
    ("size", "12", "size twelve", True), ("size", "L", "a large", True), ("size", "10", "need boots", False), ("size", "M", "need a jacket", False),
    ("price_max", "150", "a hundred and fifty", True), ("price_max", "150", "not too much", False),
])
def test_number_support(bot, slot, value, evidence, kept):
    assert bool(check_frame(frame(op(slot, "require", value, evidence)), evidence, bot.vocab).frame.ops) == kept


def test_nothing_over_is_a_maximum(bot):
    assert slots(extract(bot, "nothing over $80")) == {("price_max", "require", "80")}


@pytest.mark.spec("UND-7")
@pytest.mark.parametrize("text", ["anything but white", "any color but white", "anything except white", "everything but white"])
def test_anything_but_means_avoid(bot, text):
    """All five models 'failed' this because the fast path answered first, with the opposite meaning."""
    assert slots(extract(bot, text)) == {("color", "avoid", "white")}


@pytest.mark.spec("UND-3")
def test_unlisted_features_become_search_words_and_invented_ones_vanish(bot):
    msg = "a snug jacket for a small flat"
    got = check_frame(frame(op("feature", "require", "snug", "snug"), op("feature", "prefer", "compact", "small flat"), search_text="jacket"), msg, bot.vocab)
    assert got.frame.search_text == "jacket snug" and got.unknown == [] and got.frame.ops == []
