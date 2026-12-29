import sqlite3

import pytest

from shopping_assistant.catalog import SIZE_GROUP, SIZES, Catalog
from shopping_assistant.memory import PreferenceMemory
from shopping_assistant.models import Product
from shopping_assistant.pipeline import Assistant, Session, build_assistant
from shopping_assistant.retrieval import HashEmbedder, HybridIndex


def pytest_configure(config):
    config.addinivalue_line("markers", "spec(id): requirement in specs/ that this test covers")


class Clock:
    t = 1000.0

    def __call__(self):
        self.t += 1
        return self.t


@pytest.fixture
def memory():
    return PreferenceMemory(sqlite3.connect(":memory:"), Clock())


@pytest.fixture
def bot():
    return build_assistant(per_category=80)


@pytest.fixture
def session():
    return Session("u1")


@pytest.fixture
def say(bot, session):
    return lambda text, s=None: bot.handle(s or session, text)


def make_product(pid, category="sneakers", brand="Aerolith", color="black", material="canvas", features=("vegan",), rating=4.5, reviews=100, desc=""):
    return Product(pid, f"{brand} {pid}", category, brand, color, material, tuple(features), desc, rating, reviews)


@pytest.fixture
def small():
    """Empty catalog plus a helper to add products and build an assistant over them."""
    conn = sqlite3.connect(":memory:")
    cat = Catalog(conn)

    class Small:
        catalog = cat

        def add(self, pid, price=100.0, stock=None, **kw):
            p = make_product(pid, **kw)
            cat.upsert(p)
            cat.set_offer(pid, price, stock or {s: 5 for s in SIZES[SIZE_GROUP.get(p.category, "")]})
            return p

        def index(self):
            ix = HybridIndex(conn, HashEmbedder())
            ix.refresh(cat)
            return ix

        def assistant(self, **kw):
            return Assistant(cat, self.index(), PreferenceMemory(conn, Clock()), **kw)

    return Small()
