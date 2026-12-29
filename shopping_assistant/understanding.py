"""Message -> TurnFrame (specs/001-understanding.md): an offline rule extractor and the gate every extractor goes through."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Protocol

from .catalog import MAX_FILTER_CATEGORIES
from .models import NUMERIC, SlotOp, TurnFrame
from .retrieval import tokens

ALIASES = {
    "category": {"runners": "running shoes", "trainers": "sneakers", "sneaker": "sneakers", "boots": "hiking boots", "boot": "hiking boots",
                 "running shoe": "running shoes", "jacket": "jackets", "coat": "jackets", "coats": "jackets", "tee": "t-shirts", "tees": "t-shirts",
                 "t-shirt": "t-shirts", "tshirt": "t-shirts", "tshirts": "t-shirts", "t shirt": "t-shirts", "backpack": "backpacks", "rucksack": "backpacks",
                 "headphone": "headphones", "earphones": "headphones"},
    "color": {"grey": "gray"},
    "feature": {"noise cancelling": "noise-cancelling", "noise canceling": "noise-cancelling", "noise-canceling": "noise-cancelling",
                "water resistant": "waterproof", "water-proof": "waterproof", "moisture wicking": "moisture-wicking", "laptop compartment": "laptop sleeve",
                "wide-fit": "wide fit", "light weight": "lightweight"},
    "material": {"aluminium": "aluminum"},
    "size": {"small": "S", "medium": "M", "large": "L", "extra large": "XL", "extra small": "XS"},
}


@dataclass
class Context:
    """What an extractor may know besides the message."""
    category: Optional[str] = None
    search_text: str = ""
    constraints: list[str] = field(default_factory=list)
    shown: list[str] = field(default_factory=list)
    recent: list[tuple[str, str]] = field(default_factory=list)


class Extractor(Protocol):
    def extract(self, message: str, ctx: Context) -> TurnFrame: ...


class Vocabulary:
    def __init__(self, values: dict[str, list[str]]):
        self.type_words: set[str] = set()  # words that name a kind of product, when categories are too many to filter by
        if len(values["category"]) > MAX_FILTER_CATEGORIES:
            for c in values["category"]:
                for part in re.split(r"\s*(?:&|,|/|\band\b)\s*", c):
                    if part:
                        self.type_words.add(tokens(part.split()[-1])[0] if tokens(part.split()[-1]) else part)
            values = {**values, "category": []}
        self.values = values
        self.lookup = {slot: {v.lower(): v for v in vs} | {a: c for a, c in ALIASES.get(slot, {}).items() if c in vs}
                       for slot, vs in values.items()}

    def canonical(self, slot: str, value: str) -> Optional[str]:
        return self.lookup[slot].get(value.strip().lower())

    def mentions(self, slot: str, text: str) -> list[tuple[int, int, str]]:
        terms = sorted(self.lookup[slot], key=len, reverse=True)
        if not terms:
            return []
        rx = r"(?<![\w-])(" + "|".join(map(re.escape, terms)) + r")(?![\w-])"
        return [(m.start(), m.end(), self.lookup[slot][m.group(1)]) for m in re.finditer(rx, text)]


    def types_in(self, text: str) -> set[str]:
        return {t for t in tokens(text) if t in self.type_words}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace("\u2019", "'")).strip(" \"'.,!?")


@dataclass
class Checked:
    frame: TurnFrame
    dropped: list[str] = field(default_factory=list)   # failed the evidence gate
    unknown: list[str] = field(default_factory=list)   # not in this catalog
    unread: list[str] = field(default_factory=list)    # limits that were given but not understood


NUMBER_WORDS = r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|\w+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)\b"


def _numbers_in(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]


def _supported(number: float, evidence: str) -> bool:
    """The evidence has this number in digits, or has no digits but spells some number out."""
    digits = _numbers_in(evidence)
    return number in digits if digits else bool(re.search(NUMBER_WORDS, evidence))


def check_frame(frame: TurnFrame, message: str, vocab: Vocabulary) -> Checked:
    """Reject operations the message does not support. Applied to rule and LLM output alike."""
    out, msg = Checked(frame), _norm(message)
    category = frame.category
    if category and not vocab.canonical("category", category):
        out.unknown.append(category)
        category = None
    elif category:
        category = vocab.canonical("category", category)
    ops, extra_words = [], []
    for op in _split_lists(frame.ops, vocab):
        ev = _norm(op.evidence)
        if not ev or ev not in msg:
            out.dropped.append(f"{op.slot}={op.value}: evidence not in message")
            continue
        value = op.value.strip() if op.value and op.value.strip() else None
        if value is None and op.action != "clear":
            out.dropped.append(f"{op.slot}: no value")
            continue
        if value and op.slot in NUMERIC and value != "cheaper":
            numbers = _numbers_in(value)  # models write "$120", "<= 120" and so on
            if len(numbers) != 1 or not _supported(numbers[0], ev):
                out.dropped.append(f"{op.slot}={value}: not supported by evidence")
                out.unread.append("rating" if op.slot == "rating_min" else "price")
                continue
            value = f"{numbers[0]:g}"
        elif value and op.slot not in NUMERIC:
            canonical = vocab.canonical(op.slot, value)
            if canonical is None:
                if re.search(rf"\b{re.escape(value.lower())}\b", msg):
                    if op.slot != "feature":
                        out.unknown.append(value)
                    elif op.action in ("require", "prefer"):
                        extra_words.append(value.lower())
                continue
            value = canonical
            if op.slot == "size":
                named = {v for _, _, v in vocab.mentions("size", ev)}
                if value not in named and not (value.isdigit() and _supported(float(value), ev)):
                    out.dropped.append(f"size={value}: not supported by evidence")
                    continue
        scope = vocab.canonical("category", op.applies_to) if op.applies_to else None
        if op.applies_to and scope is None:
            out.unknown.append(op.applies_to)
            continue
        guessed = op.slot == "feature" and op.action == "require" and value not in {v for _, _, v in vocab.mentions("feature", msg)}
        action = "prefer" if guessed and vocab.type_words else op.action
        ops.append(op.model_copy(update={"value": value, "action": action, "applies_to": scope}))
    intent, soft = frame.intent, frame.search_text.lower()
    soft = " ".join([soft, *(w for w in extra_words if w not in soft)])
    if intent == "search" and not category and ops and all(o.durable for o in ops) and not vocab.types_in(soft):
        intent = "preference"
    for op in ops:
        if op.action == "avoid":
            for start, end, value in reversed(vocab.mentions(op.slot, soft)):
                if value == op.value:
                    soft = soft[:start] + soft[end:]
    out.frame = frame.model_copy(update={"intent": intent, "category": category, "ops": ops,
                                         "search_text": " ".join(soft.split()) if intent == "search" else ""})
    return out


def _split_lists(ops: list[SlotOp], vocab: Vocabulary) -> list[SlotOp]:
    """'leather, suede' as one value becomes two operations, if every part is a known value."""
    out = []
    for op in ops:
        parts = [p for p in re.split(r"\s*(?:,|/|\bor\b|\band\b)\s*", op.value or "") if p]
        if op.slot not in NUMERIC and len(parts) > 1 and all(vocab.canonical(op.slot, p) for p in parts):
            out += [op.model_copy(update={"value": p}) for p in parts]
        else:
            out.append(op)
    return out


# --------------------------------------------------------------------------- offline rules
NEG = r"\b((?:any\w*|every\w*|all)(?: \w+)? (?:but|except)|no|not|without|avoid|hate|dislike|never|don't (?:like|want|wear|buy|need)|do not (?:like|want|wear|buy)|can't (?:stand|wear)|allergic to|except|skip|nothing in)\b"
NEGATORS = r"\b(?:not|no|never|without|hate|dislike|avoid)\b|n't\b"
FINE = r"\b(?:is|are|'s) (?:now )?(?:fine|ok|okay|good|alright)\b|\b(?:fine|ok|okay) with\b|\bdon't mind\b"
CLEAR = r"\b(no longer|forget|stop (?:avoiding|filtering|hiding))\b"
DURABLE = (r"\b(always|never|i (?:really |usually |generally |only |now )*(?:hate|love|like|dislike|avoid|prefer|wear|buy|take)|i don't (?:like|wear|buy)|i can't (?:stand|wear)|"
           r"allergic|no longer|from now on|in general|my favou?rite|these days|anymore|now fine|(?:fine|ok|okay) now|forget|stop (?:avoiding|filtering|hiding))\b")
ONE_OFF = r"\b(this time|today|just this once|for now|right now|for this one)\b"
LIKE = r"\b(i (?:really |usually |generally )*(?:love|like|prefer)|favou?rite|ideally|preferably|prefer|if possible|maybe)\b"
MONEY = r"\$?\s*(\d[\d,]*(?:\.\d+)?)"
SIZE = r"(\d{1,2}(?:\.5)?|xxl|xl|xs|s|m|l|extra large|extra small|small|medium|large)(?![\w.$-])"
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
SLOT_WORDS = {"color": "color", "colour": "color", "brand": "brand", "material": "material", "size": "size", "price": "price_max", "budget": "price_max"}
FILLER = set("""a about actually again all always also am an and another any anything are around as at avoid be better between brand bring brown but buy by can cheaper
 color colour compare could cost do does don't else ever expensive find fine first for forget from get gift give going good got great had hate have hello help her here hey hi him his how
 i i'd i'll i'm i've ideally if in instead is it its just kind least less like looking love made make max maximum may maybe me mind more most must my myself need never new next no not now of ok
 okay on one ones only option options or other out over pair please possible prefer preferably price rated really recommend right s second see shop shopping should show size small so some
 someone something star stars stop such suggest take than thanks that that's the them then these they thing things third this those time to today too under up us usually want was wear what
 what's when which who will with without would yes you your dad mom mum friend brother sister wife husband son daughter partner budget dollars bucks below above has been being large medium
 details tell stock compare versus vs difference anymore longer generally allergic hey thank both either""".split())


class RuleExtractor:
    """Baseline so the system runs with no API key. Good on direct phrasing, weak on indirect phrasing."""

    def __init__(self, vocab: Vocabulary):
        self.vocab = vocab

    def extract(self, message: str, ctx: Context) -> TurnFrame:
        text = message.lower().replace("\u2019", "'")
        ops: list[SlotOp] = []
        everywhere = bool(re.search(r"\b(from now on|in general)\b", text))
        soft = text
        cats = self.vocab.mentions("category", text)
        category = cats[0][2] if cats else None
        scoped_only = False

        # Decimal points and thousands separators do not end a clause.
        for clause in re.split(r"[;!?\n]|(?<!\d)[.,]|[.,](?!\d)|(?<!anything )(?<!everything )(?<!any color )(?<!any brand )(?<!all )\bbut\b|\binstead of\b", text):
            clause = clause.strip()
            if not clause:
                continue
            once = bool(re.search(ONE_OFF, clause))
            durable = (everywhere or bool(re.search(DURABLE, clause))) and not once
            scope = None
            m = re.search(r"\b(?:for|in|on) (?:my )?", clause)
            if durable and m:
                scoped = [c for s, _, c in self.vocab.mentions("category", clause) if s >= m.end()]
                if scoped:
                    scope, scoped_only = scoped[0], True

            def add(slot, action, value, dur=durable):
                ops.append(SlotOp(slot=slot, action=action, value=value, durable=dur, applies_to=scope, evidence=clause))

            for word, slot in SLOT_WORDS.items():
                if re.search(rf"\b(any {word}(?! but| except)|don't care about (?:the )?{word}|no {word} preference|forget (?:about )?my {word}|{word} doesn't matter)\b", clause):
                    add(slot, "clear", None)
            neg, clear = re.search(NEG, clause), re.search(CLEAR, clause)
            for slot in ("brand", "color", "material", "feature"):
                for start, end, value in self.vocab.mentions(slot, clause):
                    if clear and clear.start() < start or re.search(FINE, clause):
                        add(slot, "clear", value)
                    elif neg and neg.start() < start:
                        add(slot, "avoid", value)
                        soft = soft.replace(clause[start:end], " ")
                    elif re.search(LIKE, clause):
                        add(slot, "prefer", value)
                    else:
                        add(slot, "require", value)
            self._numbers(clause, add, once)

        intent, refs = self._intent(text, category, ops, scoped_only, self.vocab.types_in(text))
        other = True if re.search(r"\b(gift|for (?:my (?!self)(?:\w+)|him|her|them|someone|a friend))\b", text) and not re.search(
            r"\bfor my (commute|trip|run|runs|laptop|size|next|daily|gym|hikes?|office|work)\b", text) else None
        if re.search(r"\bfor (me|myself)\b", text):
            other = False
        return TurnFrame(intent=intent, category=None if scoped_only else category, search_text=self._soft(soft) if intent == "search" else "",
                         ops=ops, product_refs=refs, for_someone_else=other)

    def explains(self, message: str, frame: TurnFrame) -> bool:
        """True if the rules accounted for every meaningful word and number (UND-7)."""
        text = message.lower().replace("\u2019", "'")
        if frame.intent in ("show_preferences", "forget_all", "other"):
            return True
        if not (frame.ops or frame.category or frame.product_refs or self.vocab.types_in(text)) or self._unexplained(text):
            return False
        if re.search(r"\bnot (?:only|just)\b|\b(?:nothing|none|other|else|rather|less|instead)\b", text) or any(len(re.findall(NEGATORS, c)) > 1 for c in re.split(r"[,.;!?]|\band\b", text)):
            return False
        known = {float(o.value) for o in frame.ops if o.value and re.fullmatch(r"[\d.]+", o.value.replace(",", ""))} | {float(n) for n in frame.product_refs}
        return all(float(n.replace(",", "")) in known for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text))

    def _unexplained(self, text: str) -> list[str]:
        return [w for w in self._soft(text).split() if not self.vocab.types_in(w)]

    @staticmethod
    def _numbers(clause: str, add, once: bool) -> None:
        if m := re.search(r"(\d(?:\.\d)?)\s*(?:\+|or (?:higher|better|more|above))?[\s-]*stars?\b", clause):
            add("rating_min", "require", m.group(1))
            clause = clause.replace(m.group(0), " ")
        if m := re.search(rf"\bbetween {MONEY} and {MONEY}", clause):
            add("price_min", "require", m.group(1)); add("price_max", "require", m.group(2))
        else:
            if m := re.search(rf"\b(?:under|below|less than|max(?:imum)?(?: of)?|up to|at most|(?:no|not|never)(?: \w+)? more than|(?:nothing|not|no) (?:over|above)|cheaper than|within|budget (?:is|of)|around)\s*{MONEY}", clause):
                add("price_max", "require", m.group(1))
            elif re.search(r"\b(cheaper|less expensive)\b", clause):
                add("price_max", "require", "cheaper", False)
            elif m := re.search(rf"\b(?:over|above|more than|at least)\s*{MONEY}", clause):
                add("price_min", "require", m.group(1))
        m = re.search(rf"\bsize\s+(?:is\s+)?(?:an?\s+)?(?:now\s+)?{SIZE}", clause) or re.search(
            rf"\b(?:i'm|i am|i wear|i take)\s+(?:now\s+)?(?:an?\s+)?(?:size\s+)?{SIZE}", clause)
        if m and "one size" not in clause:
            mine = bool(re.search(r"\b(i'm|i am|i wear|i take|my size|i've|i now)\b", clause)) and not once
            add("size", "require", m.group(1), mine)

    def _soft(self, text: str) -> str:
        for slot in ("category", "brand", "color", "material", "feature"):
            for start, end, _ in reversed(self.vocab.mentions(slot, text)):
                text = text[:start] + " " * (end - start) + text[end:]
        words = re.findall(r"[a-z][a-z'-]+", text)
        return " ".join(w for w in words if w not in FILLER)

    @staticmethod
    def _intent(text: str, category: Optional[str], ops: list[SlotOp], scoped_only: bool, types: set[str]):
        refs = [ORD[w] for w in re.findall(r"\b(first|second|third|fourth|fifth)\b", text)] + [int(n) for n in re.findall(r"#\s?(\d+)", text)]
        if re.search(r"\b(forget everything|clear my (?:preferences|profile)|forget all)\b", text):
            return "forget_all", []
        if re.search(r"\b(what do you (?:know|remember)|(?:show|list|what are) (?:me )?my (?:preferences|profile))\b", text):
            return "show_preferences", []
        if re.search(r"\b(compare|versus|vs|difference between)\b", text):
            return "compare", refs or [int(n) for n in re.findall(r"\b([1-9])\b", text)]
        if refs and re.search(r"\b(tell me|details?|more about|what sizes|in stock|available)\b", text):
            return "details", refs
        durable = [o for o in ops if o.durable]
        asks = re.search(r"\b(show|find|need|want|looking|recommend|suggest|get me)\b", text)
        if durable and len(durable) == len(ops) and (scoped_only or not category) and not asks and not types:
            return "preference", refs
        if not ops and not category and not asks and re.fullmatch(r"\W*(hi|hello|hey|thanks|thank you|ok|okay|bye|yes|no)( there| you| so much| thanks)?\W*", text):
            return "other", refs
        return "search", refs
