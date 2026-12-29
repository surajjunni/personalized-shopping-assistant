"""Versioned preference memory (specs/002-memory.md).

Currency is decided by key and time, never by similarity. Rows are closed, not overwritten.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from typing import Callable, Optional

from .catalog import SIZE_GROUP
from .models import SINGLE_VALUED, Constraint

SCHEMA = """
CREATE TABLE IF NOT EXISTS preferences(
  id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, slot TEXT NOT NULL, value TEXT NOT NULL,
  polarity TEXT NOT NULL CHECK(polarity IN ('require','avoid','prefer','allow')),
  scope TEXT NOT NULL DEFAULT '', evidence TEXT NOT NULL, session_id TEXT NOT NULL,
  valid_from REAL NOT NULL, valid_to REAL, superseded_by INTEGER REFERENCES preferences(id));
CREATE INDEX IF NOT EXISTS idx_pref_user ON preferences(user_id, slot, valid_to);
"""


@dataclass(frozen=True)
class Preference:
    id: int
    user_id: str
    slot: str
    value: str
    polarity: str  # 'allow' = narrower exception to a broader rule
    scope: str     # '' = everything, 'group:shoes', or a category
    evidence: str
    session_id: str
    valid_from: float
    valid_to: Optional[float]
    superseded_by: Optional[int]

    def label(self) -> str:
        c = Constraint(self.slot, self.value, self.polarity)
        text = {"prefer": f"likes {self.value}", "allow": f"{self.value} is fine", "require": f"only {self.value}"}.get(
            self.polarity, c.label()) if self.slot not in SINGLE_VALUED else c.label()
        return text + (f" (for {self.scope.removeprefix('group:')})" if self.scope else "")


def scope_chain(category: Optional[str]) -> list[str]:
    """Scopes that apply to a category, narrowest first."""
    if not category:
        return [""]
    group = SIZE_GROUP.get(category)
    return [category] + ([f"group:{group}"] if group else []) + [""]


def covers(broad: str, narrow: str) -> bool:
    if broad in ("", narrow):
        return True
    return broad.startswith("group:") and broad in scope_chain(narrow)


class PreferenceMemory:
    COLS = "id,user_id,slot,value,polarity,scope,evidence,session_id,valid_from,valid_to,superseded_by"

    def __init__(self, conn: sqlite3.Connection, clock: Callable[[], float] = time.time):
        self.conn, self.clock = conn, clock
        conn.executescript(SCHEMA)

    def _open(self, user: str, slot: Optional[str] = None) -> list[Preference]:
        sql, args = f"SELECT {self.COLS} FROM preferences WHERE user_id=? AND valid_to IS NULL", [user]
        if slot:
            sql += " AND slot=?"; args.append(slot)
        return [Preference(*r) for r in self.conn.execute(sql + " ORDER BY id", args)]

    def state(self, user: str, slot: str, value: str, polarity: str, *, scope: str = "",
              evidence: str = "", session_id: str = "", at: Optional[float] = None) -> Preference:
        """Record a statement and close whatever it supersedes. Pass one `at` for a whole message."""
        now = self.clock() if at is None else at
        stale = []
        for p in self._open(user, slot):
            if not covers(scope, p.scope):
                continue
            same_key = slot in SINGLE_VALUED or p.value == value
            older_only = polarity == p.polarity == "require" and slot != "feature" and p.valid_from < now
            if same_key or older_only:
                if (p.value, p.polarity, p.scope) == (value, polarity, scope):
                    return p  # restating the same thing is not a change
                stale.append(p.id)
        with self.conn:
            new_id = self.conn.execute(
                "INSERT INTO preferences(user_id,slot,value,polarity,scope,evidence,session_id,valid_from) VALUES(?,?,?,?,?,?,?,?)",
                (user, slot, value, polarity, scope, evidence, session_id, now)).lastrowid
            self.conn.executemany("UPDATE preferences SET valid_to=?, superseded_by=? WHERE id=?",
                                  [(now, new_id, i) for i in stale])
        return Preference(*self.conn.execute(f"SELECT {self.COLS} FROM preferences WHERE id=?", (new_id,)).fetchone())

    def retract(self, user: str, slot: str, value: Optional[str] = None, *, scope: str = "",
                evidence: str = "", session_id: str = "") -> list[Preference]:
        """Stop applying a preference. A broader rule survives; the narrower scope gets an 'allow' exception."""
        now, touched = self.clock(), []
        for p in self._open(user, slot):
            if value is not None and p.value != value:
                continue
            if covers(scope, p.scope):
                with self.conn:
                    self.conn.execute("UPDATE preferences SET valid_to=? WHERE id=?", (now, p.id))
                touched.append(p)
            elif covers(p.scope, scope) and p.polarity != "allow":
                self.state(user, slot, p.value, "allow", scope=scope, evidence=evidence, session_id=session_id, at=now)
                touched.append(p)
        return touched

    def drop(self, user: str, slot: str, value: str, polarity: str, scope: str) -> bool:
        """Stop using exactly this preference. Returns whether it was there."""
        with self.conn:
            return bool(self.conn.execute(
                "UPDATE preferences SET valid_to=? WHERE user_id=? AND slot=? AND value=? AND polarity=? AND scope=? AND valid_to IS NULL",
                (self.clock(), user, slot, value, polarity, scope)).rowcount)

    def retract_all(self, user: str) -> int:
        with self.conn:
            return self.conn.execute("UPDATE preferences SET valid_to=? WHERE user_id=? AND valid_to IS NULL",
                                     (self.clock(), user)).rowcount

    def erase_user(self, user: str) -> int:
        """Physically delete everything held for this user, history included."""
        with self.conn:
            return self.conn.execute("DELETE FROM preferences WHERE user_id=?", (user,)).rowcount

    def current(self, user: str) -> list[Preference]:
        return self._open(user)

    def snapshot(self, user: str) -> "PreferenceMemory":
        """A throwaway copy of what is currently believed, for trying out statements that are not saved."""
        copy = PreferenceMemory(sqlite3.connect(":memory:", check_same_thread=False), self.clock)
        with copy.conn:
            copy.conn.executemany(f"INSERT INTO preferences({self.COLS}) VALUES({','.join('?' * 11)})",
                                  [tuple(vars(p).values()) for p in self._open(user)])
        return copy

    def as_of(self, user: str, t: float) -> list[Preference]:
        return [Preference(*r) for r in self.conn.execute(
            f"SELECT {self.COLS} FROM preferences WHERE user_id=? AND valid_from<=? AND (valid_to IS NULL OR valid_to>?) ORDER BY id",
            (user, t, t))]

    def history(self, user: str) -> list[Preference]:
        return [Preference(*r) for r in self.conn.execute(
            f"SELECT {self.COLS} FROM preferences WHERE user_id=? ORDER BY id", (user,))]

    def applicable(self, user: str, category: Optional[str]) -> list[Preference]:
        """Current preferences for a category, keeping only the narrowest scope for each key.

        'allow' rows are included so the caller can see explicit exceptions.
        """
        chain, best = scope_chain(category), {}
        for p in self._open(user):
            if p.scope not in chain:
                continue
            key = p.slot if p.slot in SINGLE_VALUED else (p.slot, p.value)
            if key not in best or chain.index(p.scope) < chain.index(best[key].scope):
                best[key] = p
        return list(best.values())
