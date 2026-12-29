"""The controller (specs/005-conversation.md). Control flow is plain code; the LLM never decides what runs or what is shown."""
from __future__ import annotations

import re
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from .catalog import MADE_OF, SIZE_GROUP, SIZES, Catalog, seed_demo
from .llm import LLMExtractor, LLMWriter, Written
from .memory import PreferenceMemory
from .models import SINGLE_VALUED, Card, Constraint, Reply, SlotOp, TurnFrame
from .providers import LLMUnusable, get_provider
from .ranking import RankRelevance, Relevance, pick, relaxations, rerank, violations
from .retrieval import FastEmbedder, HashEmbedder, HybridIndex
from .understanding import Context, Extractor, RuleExtractor, Vocabulary, check_frame

CANDIDATES, SHOWN = 60, 4


@dataclass
class Session:
    user_id: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    category: Optional[str] = None
    search_text: str = ""
    constraints: list[Constraint] = field(default_factory=list)
    masks: set[tuple[str, Optional[str]]] = field(default_factory=set)  # memory set aside for this search
    shown: list[Card] = field(default_factory=list)
    for_other: bool = False
    turns: list[tuple[str, str]] = field(default_factory=list)

    def reset_search(self) -> None:
        self.search_text, self.constraints, self.masks, self.shown = "", [], set(), []


class Assistant:
    def __init__(self, catalog: Catalog, index: HybridIndex, memory: PreferenceMemory, *, extractor: Optional[Extractor] = None,
                 writer=None, relevance: Optional[Relevance] = None):
        self.catalog, self.index, self.memory = catalog, index, memory
        self.vocab = Vocabulary(catalog.vocabulary())
        self.rules = RuleExtractor(self.vocab)
        self.extractor = extractor or self.rules
        self.writer = writer
        self.relevance = relevance or RankRelevance()

    # ------------------------------------------------------------------ one turn
    def handle(self, session: Session, message: str) -> Reply:
        started, trace = time.perf_counter(), {}
        checked = check_frame(self._extract(session, message, trace), message, self.vocab)
        frame = checked.frame
        trace.update(frame=frame.model_dump(), dropped=checked.dropped, unknown=checked.unknown)

        if frame.for_someone_else is not None and frame.for_someone_else != session.for_other:
            session.for_other = frame.for_someone_else
            session.reset_search()
        if frame.category and frame.category != session.category:
            if session.category:
                session.reset_search()
            session.category = frame.category

        types = self.vocab.types_in(frame.search_text)
        moved_on = types and not types & self.vocab.types_in(session.search_text)
        if session.search_text and not session.category and frame.search_text and (moved_on or (frame.new_search and not types)):
            session.reset_search()

        notes = [f"I don't have \"{v}\" in this catalog." for v in dict.fromkeys(checked.unknown)]
        notes += [f"I didn't catch your {kind} limit, so it isn't applied. Could you give it as a number, like \"{eg}\"?"
                  for kind, eg in (("price", "under $100"), ("rating", "4 stars")) if kind in checked.unread]
        notes += self._apply(session, frame)
        reply = self._route(session, frame, message, trace)
        reply.text = "\n".join([*notes, reply.text]).strip()
        trace["ms"] = round((time.perf_counter() - started) * 1000, 1)
        reply.trace = trace
        session.turns += [("shopper", message), ("assistant", reply.text)]
        return reply

    def _extract(self, session: Session, message: str, trace: dict) -> TurnFrame:
        ctx = Context(session.category, session.search_text, [c.label() for c in session.constraints],
                      [f"{i}. {c.product.name}, {c.offer.price_label()}" for i, c in enumerate(session.shown, 1)], session.turns)
        by_rules = self.rules.extract(message, ctx)
        if self.extractor is self.rules or self.rules.explains(message, by_rules):
            trace["understood_by"] = "rules"
            return by_rules
        try:
            frame = self.extractor.extract(message, ctx)
            trace["understood_by"] = "llm"
            return frame
        except LLMUnusable as e:
            trace.update(understood_by="rules", extractor_fallback=str(e))
            return by_rules

    # ------------------------------------------------------------------ state changes
    def _apply(self, session: Session, frame: TurnFrame) -> list[str]:
        notes, now, fresh = [], self.memory.clock(), set()
        for op in frame.ops:
            if op.value == "cheaper":
                pool = [session.shown[i - 1] for i in frame.product_refs if 0 < i <= len(session.shown)] or session.shown
                pool = [c for c in pool if c.offer.price is not None]
                if not pool:
                    notes.append("Cheaper than what? Show me a price or an item to beat.")
                    continue
                op = op.model_copy(update={"value": f"{min(c.offer.price for c in pool) - 0.01:.2f}", "durable": False})
            if op.durable and not session.for_other:
                notes += self._remember(session, op, now)
            else:
                self._constrain(session, op, fresh)
        return notes

    def _remember(self, session: Session, op: SlotOp, now: float) -> list[str]:
        scope = op.applies_to or ""
        if op.slot == "size" and op.value and not scope:
            scope = "group:" + next(g for g, s in SIZES.items() if op.value in s)
        # The lasting statement now speaks for this slot, so drop session state that would hide it.
        same = lambda slot, value: slot == op.slot and (op.slot in SINGLE_VALUED or op.value is None or value in (None, op.value))
        session.constraints = [c for c in session.constraints if not same(c.slot, c.value)]
        session.masks = {m for m in session.masks if not same(*m)}
        kw = dict(scope=scope, evidence=op.evidence, session_id=session.id)
        if op.action == "clear":
            touched = self.memory.retract(session.user_id, op.slot, op.value, **kw)
            implied = {m for p in self.memory.current(session.user_id) if p.slot == "material" and p.polarity == "avoid" for m in MADE_OF.get(p.value, [])}
            if not touched and op.slot == "material" and op.value in implied:
                touched = [self.memory.state(session.user_id, op.slot, op.value, "allow", at=now, **kw)]
                return [f"Noted: {touched[0].label()}."]
            where = f" for {op.applies_to}" if op.applies_to else ""
            return [f"Updated: I'll stop applying \"{p.label()}\"{where}." for p in touched]
        before = {p.id for p in self.memory.current(session.user_id)}
        p = self.memory.state(session.user_id, op.slot, op.value, op.action, at=now, **kw)
        if p.id in before:
            return []
        old = [h.label() for h in self.memory.history(session.user_id) if h.superseded_by == p.id]
        return [f"Noted: {p.label()}." + (f" This replaces \"{', '.join(old)}\"." if old else "")]

    @staticmethod
    def _constrain(session: Session, op: SlotOp, fresh: set[str]) -> None:
        if op.action == "clear":
            session.constraints = [c for c in session.constraints if c.slot != op.slot or (op.value and c.value != op.value)]
            session.masks.add((op.slot, op.value))
            return
        new = Constraint(op.slot, op.value, op.action, "session", op.evidence)
        # "black or blue" adds both; a later "make it red" replaces them.
        replaces = op.slot in SINGLE_VALUED or (op.action == "require" and op.slot != "feature" and op.slot not in fresh)
        session.constraints = [c for c in session.constraints if not (
            c.slot == op.slot and (c.value == op.value or (replaces and (op.slot in SINGLE_VALUED or c.polarity == "require"))))] + [new]
        if op.action == "require":
            fresh.add(op.slot)

    def effective(self, session: Session) -> tuple[list[Constraint], list[str]]:
        """Session constraints plus whatever memory they do not override."""
        now, notes = list(session.constraints), []
        saved = [] if session.for_other else self.memory.applicable(session.user_id, session.category)
        allowed = {p.value for p in saved if p.slot == "material" and p.polarity == "allow"}
        for p in saved:
            if p.polarity == "allow":
                continue
            if (p.slot, None) in session.masks or (p.slot, p.value) in session.masks:
                continue
            same_slot = [c for c in session.constraints if c.slot == p.slot]
            if p.slot in SINGLE_VALUED:
                clash = same_slot
                if p.slot == "price_max":
                    clash = clash or [c for c in session.constraints if c.slot == "price_min" and float(c.value) > float(p.value)]
                if p.slot == "price_min":
                    clash = clash or [c for c in session.constraints if c.slot == "price_max" and float(c.value) < float(p.value)]
                if clash:
                    if clash[0].value != p.value:
                        notes.append(f"Using {clash[0].label()} for this search instead of your usual {p.label()}.")
                    continue
            else:
                if any(c.value == p.value for c in same_slot):
                    if p.polarity == "avoid" and any(c.value == p.value and c.polarity != "avoid" for c in same_slot):
                        notes.append(f"You usually avoid {p.value}, so I'm making an exception for this search.")
                    continue
                if p.polarity != "avoid" and p.slot != "feature" and any(c.polarity == "require" for c in same_slot):
                    continue
            now.append(Constraint(p.slot, p.value, p.polarity, "memory", p.evidence))
        spoken = {c.value for c in now if c.slot == "material"} | allowed | {v for s, v in session.masks if s == "material"}
        for c in [c for c in now if c.slot == "material" and c.polarity == "avoid"]:
            now += [Constraint("material", m, "avoid", c.source, c.evidence) for m in MADE_OF.get(c.value, []) if m not in spoken]
        return now, notes

    # ------------------------------------------------------------------ routing
    def _route(self, session: Session, frame: TurnFrame, message: str, trace: dict) -> Reply:
        if frame.intent == "show_preferences":
            prefs = self.memory.current(session.user_id)
            if not prefs:
                return Reply("I don't have any saved preferences for you yet.")
            return Reply("Here's what I remember:\n" + "\n".join(f"- {p.label()}  (you said: \"{p.evidence}\")" for p in prefs))
        if frame.intent == "forget_all":
            n = self.memory.retract_all(session.user_id)
            session.reset_search()
            return Reply(f"Done. I've stopped using {n} saved preference{'s' * (n != 1)}.")
        if frame.intent in ("compare", "details"):
            return self._inspect(session, frame)
        if frame.intent == "other":
            return Reply("What are you shopping for? I can help with " + ", ".join(self.vocab.values["category"] or ["furniture", "rugs", "lighting", "decor"]) + ".")
        if frame.intent == "preference" and not session.category:
            return Reply("What would you like to look for?")
        return self._search(session, frame, message, trace)

    def _inspect(self, session: Session, frame: TurnFrame) -> Reply:
        cards = [session.shown[i - 1] for i in dict.fromkeys(frame.product_refs) if 0 < i <= len(session.shown)]
        if frame.intent == "compare" and not frame.product_refs:
            cards = session.shown[:3]
        if not cards or (frame.intent == "compare" and len(cards) < 2):
            return Reply("Which items do you mean? Use their numbers from the list, for example \"compare 1 and 3\".")
        offers = self.catalog.offers(c.product.id for c in cards)
        cards = [Card(c.product, offers[c.product.id], c.score, c.reason) for c in cards if c.product.id in offers]
        lines = []
        for c in cards:
            p, sizes = c.product, [s for s, q in c.offer.stock.items() if q > 0]
            order = SIZES[SIZE_GROUP.get(p.category, "")]
            lines.append(f"{p.name}: {', '.join([c.offer.price_label(), *p.summary(), p.rated()])}. "
                         + ("In stock." if sizes == ["one size"] else f"In stock: {', '.join(sorted(sizes, key=order.index)) or 'none'}."))
        return Reply("\n".join(lines), cards)

    def _search(self, session: Session, frame: TurnFrame, message: str, trace: dict) -> Reply:
        extra = [w for w in frame.search_text.split() if w not in session.search_text.split()]
        session.search_text = " ".join([session.search_text, *extra]).strip()
        constraints, notes = self.effective(session)
        if not session.category and not session.search_text and not constraints:
            return Reply("What kind of product are you after, and what will you use it for?")

        eligible = self.catalog.eligible(session.category, constraints)
        query = session.search_text
        ids = self.index.search(query, eligible, CANDIDATES) if query else []
        ids = ids or sorted(eligible)
        products, offers = self.catalog.products(ids), self.catalog.offers(ids)
        ranked = rerank(query, [products[i] for i in ids if i in offers], offers, constraints, self.relevance)

        cards, rejected = self._verify(ranked, session.category, constraints)
        trace.update(category=session.category, query=query, eligible=len(eligible), rejected=rejected,
                     constraints=[(c.slot, c.value, c.polarity, c.source) for c in constraints])
        remembered = [c.label() for c in constraints if c.source == "memory"]
        if remembered:
            notes.append(f"From your saved preferences: {', '.join(remembered)}.")
        session.shown = cards
        if not cards:
            return Reply("\n".join([*notes, self._no_match(session.category, constraints)]))

        intro = self._write(message, constraints, cards, trace) or f"Here {'are' if len(cards) > 1 else 'is'} {len(cards)} that fit{'s' * (len(cards) == 1)}:"
        lines = [f"{i}. {' | '.join([c.product.name, c.offer.price_label(), *c.product.summary()])}\n   {c.reason}"
                 for i, c in enumerate(cards, 1)]
        ask = []
        if SIZE_GROUP.get(session.category or "") and not any(c.slot == "size" for c in constraints):
            ask = ["What size? I'll check that it's in stock."]
        return Reply("\n".join([*notes, intro, *lines, *ask]), cards)

    def _verify(self, ranked: list[Card], category: Optional[str], constraints: list[Constraint]) -> tuple[list[Card], dict[str, list[str]]]:
        """Re-read live data and re-check every hard constraint; refill from the ranking if something fails."""
        cap = None if any(c.slot == "brand" and c.polarity == "require" for c in constraints) else 2
        rejected: dict[str, list[str]] = {}
        while True:
            chosen = pick([c for c in ranked if c.product.id not in rejected], SHOWN, cap)
            live = self.catalog.offers(c.product.id for c in chosen)
            bad = {c.product.id: v for c in chosen if (v := violations(c.product, live.get(c.product.id), category, constraints))}
            if not bad:
                return [Card(c.product, live[c.product.id], c.score, c.reason) for c in chosen], rejected
            rejected.update(bad)

    def _no_match(self, category: Optional[str], constraints: list[Constraint]) -> str:
        if any(c.slot.startswith("price") for c in constraints) and not self.catalog.has_prices():
            return "This catalog doesn't list prices, so I can't apply a price limit. Say \"any price\" to search without one."
        hard = [c.label() for c in constraints if c.polarity != "prefer"]
        text = f"Nothing in stock matches all of: {', '.join(([category] if category else []) + hard)}."
        options = relaxations(self.catalog, category, constraints)[:3]
        if options:
            text += " " + " ".join(f"Without \"{c.label()}\" there would be {n}." for c, n in options) + " Which one can give?"
        else:
            text += " Dropping any single one of these doesn't help, so we'd need to loosen at least two."
        return text

    # ------------------------------------------------------------------ generated text
    def _write(self, message: str, constraints: list[Constraint], cards: list[Card], trace: dict) -> Optional[str]:
        if not self.writer:
            return None
        try:
            written = self.writer.write(message, [c.label() for c in constraints], cards)
        except LLMUnusable as e:
            trace["writer_fallback"] = str(e)
            return None
        if problem := self.ungrounded(written, constraints, cards):
            trace["writer_fallback"] = problem
            return None
        by_id = {n.product_id: n.reason for n in written.notes}
        for c in cards:
            c.reason = by_id.get(c.product.id, c.reason)
        return written.intro

    def ungrounded(self, written: Written, constraints: list[Constraint], cards: list[Card]) -> Optional[str]:
        """First unsupported claim found, or None. Strict on purpose: a false alarm only costs a template reply."""
        by_id = {c.product.id: c for c in cards}
        limits = {float(c.value) for c in constraints if c.slot.startswith("price")}
        texts = [(written.intro, cards, True)]
        for n in written.notes:
            if n.product_id not in by_id:
                return f"unknown product {n.product_id}"
            texts.append((n.reason, [by_id[n.product_id]], False))
        for text, about, is_intro in texts:
            low = text.lower()
            allowed_prices = limits | {round(c.offer.price, 2) for c in about if c.offer.price is not None}
            for m in re.findall(r"\$\s?(\d[\d,]*(?:\.\d+)?)", text):
                if float(m.replace(",", "")) not in allowed_prices:
                    return f"unsupported price ${m}"
            for slot in ("brand", "color", "material", "feature"):
                # In the intro, talking about the shopper's own constraints ("no leather") is fine.
                ok = {c.value for c in constraints if c.slot == slot} if is_intro else set()
                for card in about:
                    ok |= card.product.values(slot)
                for _, _, value in self.vocab.mentions(slot, low):
                    if value not in ok:
                        return f"unsupported {slot} {value}"
        return None


def build_assistant(db: str = ":memory:", *, llm: str = "rules", write: bool = False, neural: bool = False, rerank_model: bool = False, per_category: int = 150) -> Assistant:
    """Wire everything up over one SQLite file, seeding demo data if the catalog is empty.

    llm is "rules" (no model) or a provider string such as "ollama:qwen3:8b".
    """
    conn = sqlite3.connect(db)
    catalog = Catalog(conn)
    if not conn.execute("SELECT 1 FROM products LIMIT 1").fetchone():
        seed_demo(catalog, per_category)
    index = HybridIndex(conn, FastEmbedder() if neural else HashEmbedder())
    index.refresh(catalog)
    relevance = None
    if rerank_model:
        from .ranking import CrossEncoderRelevance
        relevance = CrossEncoderRelevance()
    extractor = writer = None
    if llm != "rules":
        provider = get_provider(llm)
        extractor = LLMExtractor(Vocabulary(catalog.vocabulary()), provider)
        writer = LLMWriter(provider) if write else None
    return Assistant(catalog, index, PreferenceMemory(conn), extractor=extractor, writer=writer, relevance=relevance)
