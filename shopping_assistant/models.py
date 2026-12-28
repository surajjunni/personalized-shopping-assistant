"""Shared types. TurnFrame is the contract between language understanding and everything else."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from pydantic import BaseModel, Field

Slot = Literal["brand", "color", "material", "feature", "size", "price_max", "price_min", "rating_min"]
Action = Literal["require", "avoid", "prefer", "clear"]
Intent = Literal["search", "compare", "details", "preference", "show_preferences", "forget_all", "other"]

# One current value per scope; stating a new one replaces the old one.
SINGLE_VALUED = {"size", "price_max", "price_min", "rating_min"}
NUMERIC = {"price_max", "price_min", "rating_min"}


class SlotOp(BaseModel):
    """One change to the shopper's constraints, tied to the words that justify it."""

    slot: Slot
    action: Action
    value: Optional[str] = Field(None, description="Allowed value for the slot; null only with 'clear' to drop the whole slot")
    durable: bool = Field(False, description="True only if stated as a lasting fact about the shopper, not just this search")
    applies_to: Optional[str] = Field(None, description="Category the statement is limited to, if the shopper limited it")
    evidence: str = Field(description="Exact words copied from the shopper's latest message")


class TurnFrame(BaseModel):
    intent: Intent
    category: Optional[str] = None
    search_text: str = Field("", description="Soft, descriptive needs to search for, e.g. 'rainy trail commute'")
    ops: list[SlotOp] = Field(default_factory=list)
    product_refs: list[int] = Field(default_factory=list, description="1-based positions in the last shown list")
    for_someone_else: Optional[bool] = Field(None, description="True: shopping for another person. False: back to self. null: not mentioned")


@dataclass(frozen=True)
class Constraint:
    slot: str
    value: str
    polarity: str  # require | avoid | prefer
    source: str = "session"  # session | memory
    evidence: str = ""

    def label(self) -> str:
        v = self.value
        if self.slot == "price_max":
            return f"at most ${float(v):g}"
        if self.slot == "price_min":
            return f"at least ${float(v):g}"
        if self.slot == "rating_min":
            return f"rated {float(v):g}+"
        if self.slot == "size":
            return f"size {v}"
        return f"{ {'avoid': 'no ', 'prefer': 'ideally '}.get(self.polarity, '') }{v}"


@dataclass
class Product:
    """Slow-changing content. Price and stock are deliberately absent: see LiveOffer."""

    id: str
    name: str
    category: str
    brand: str
    color: str
    material: str
    features: tuple[str, ...]
    description: str
    rating: float
    reviews: int


@dataclass
class LiveOffer:
    """Read from the live tables at decision time, never from the search index."""

    price: float
    stock: dict[str, int]

    @property
    def in_stock(self) -> bool:
        return any(q > 0 for q in self.stock.values())


@dataclass
class Card:
    product: Product
    offer: LiveOffer
    score: float = 0.0
    reason: str = ""


@dataclass
class Reply:
    text: str
    cards: list[Card] = field(default_factory=list)
    trace: dict = field(default_factory=dict)
