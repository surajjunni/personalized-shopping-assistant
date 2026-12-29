"""Reading answers to the assistant's own yes/no questions (specs/008-confirmation.md). Plain code, on purpose."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Optional

from .models import SlotOp, TurnFrame

Answer = Literal["yes", "no", "once", "qualified"]

_POLITE = r"(?:,? (?:please|thanks|thank you))?"
_YES = rf"(?:yes|yeah|yep|yup|y|sure|ok|okay|correct|right|that's right|please do|go ahead|save it|save that|remember it|remember that|do it|of course|definitely){_POLITE}"
_NO = rf"(?:no|nope|nah|n|don't|do not|(?:please )?don't (?:save|remember) (?:it|that)|not really|wrong){_POLITE}"
_TIME = r"(?:this time|this once|today|now|this visit|this search|this one|once)"
_ONCE = rf"(?:(?:yes|yeah|no|nope)[,.]? )?(?:but )?(?:(?:just|only) (?:for )?{_TIME}|for {_TIME}|{_TIME} only)"


@dataclass
class Pending:
    """A question that has been asked. It lives for exactly one shopper message."""
    kind: Literal["brand", "save"]
    ops: list[SlotOp]
    at: float
    frame: Optional[TurnFrame] = None  # the request a brand question is holding up
    message: str = ""
    then_save: list[SlotOp] = field(default_factory=list)


def read_answer(message: str) -> tuple[Optional[Answer], str]:
    """(answer, whatever else was said). (None, message) if this is not clearly an answer."""
    text = message.strip()
    low = re.sub(r"\s+", " ", text.lower().replace("\u2019", "'")).strip(" .!")
    for answer, rx in (("once", _ONCE), ("yes", _YES), ("no", _NO)):
        if re.fullmatch(rx, low):
            return answer, ""
    # "yes show me boots" is clear. "no leather" is not a no, so "no" needs punctuation or "thanks" after it.
    if m := re.match(r"(?:yes|yeah|yep|yup)\b(?:,? please\b)?[\s,.;!:-]*", text, re.I):
        rest = text[m.end():]
        if re.match(r"(?:but|except|only|just|not|apart)\b", rest, re.I):
            return "qualified", ""
        return "yes", rest
    if m := re.match(r"(?:no|nope|nah)(?:\s*[,.;!:]\s*|,? (?:thanks|thank you)\b[\s,.;!:-]*)", text, re.I):
        return "no", text[m.end():]
    return None, message
