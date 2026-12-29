"""The assistant as a local web page (specs/009-web-ui.md): python -m shopping_assistant.web"""
from __future__ import annotations

import json
import re
import sys
import threading
import traceback
import uuid
import webbrowser
from collections import OrderedDict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

from .catalog import SIZE_GROUP, SIZES
from .models import Reply
from .pipeline import Assistant, Session
from .providers import LLMConfigError

STATIC = Path(__file__).parent / "static"
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
MAX_CHATS, MAX_BODY, MAX_MESSAGE = 50, 20_000, 1_000
LOCAL_NAMES = {"localhost", "127.0.0.1"}


class BadRequest(Exception):
    pass


@dataclass
class Chat:
    session: Session
    log: list[dict] = field(default_factory=list)  # what the page showed, so a reload can show it again


class App:
    """Everything the page can do, without the HTTP part."""

    def __init__(self, bot: Assistant, user: str, about: str = ""):
        self.bot, self.user, self.about = bot, user, about
        self.chats: OrderedDict[str, Chat] = OrderedDict()
        self.lock = threading.Lock()  # one turn at a time: the database connection and the LLM are shared

    def call(self, name: str, data: dict) -> dict:
        action = {"open": self.open, "message": self.message, "drop_filter": self.drop_filter,
                  "forget": self.forget, "erase": self.erase}.get(name)
        if not action:
            raise BadRequest("unknown action")
        with self.lock:
            return action(data)

    # ------------------------------------------------------------------ actions
    def open(self, data: dict) -> dict:
        """Continue a chat if it still exists, otherwise start one."""
        key = data.get("chat")
        chat = self.chats.get(key) if isinstance(key, str) else None
        if chat is None:
            chat = Chat(Session(self.user))
            chat.session.id = key = uuid.uuid4().hex
            self.chats[key] = chat
            while len(self.chats) > MAX_CHATS:
                self.chats.popitem(last=False)
        return {"chat": key, "user": self.user, "about": self.about, "log": chat.log, "examples": self.examples(), **self.state(chat.session)}

    def message(self, data: dict) -> dict:
        chat, text = self._chat(data), _text(data, "message").strip()
        if not text or len(text) > MAX_MESSAGE:
            raise BadRequest(f"A message needs 1 to {MAX_MESSAGE} characters.")
        return self._reply(chat, {"you": text}, self.bot.handle(chat.session, text))

    def drop_filter(self, data: dict) -> dict:
        chat, slot, value = self._chat(data), _text(data, "slot"), _text(data, "value")
        found = next((c for c in self.bot.effective(chat.session)[0] if (c.slot, c.value) == (slot, value)), None)
        if not found:
            raise BadRequest("That filter is no longer active.")
        return self._reply(chat, {"did": f"Removed filter: {found.label()}"}, self.bot.drop_filter(chat.session, slot, value))

    def forget(self, data: dict) -> dict:
        chat = self._chat(data)
        key = [_text(data, k) for k in ("slot", "value", "polarity", "scope")]
        gone = self.bot.memory.drop(self.user, *key)
        for other in self.chats.values():  # no open chat may keep using it
            if other.session.draft and (gone or other is chat):
                other.session.draft.drop(self.user, *key)
        return self.state(chat.session)

    def erase(self, data: dict) -> dict:
        chat = self._chat(data)
        self.bot.memory.erase_user(self.user)
        self.chats.clear()  # chats quote what was said, so they go too
        return self.open({})

    # ------------------------------------------------------------------ what the page shows
    def state(self, s: Session) -> dict:
        saved = self.bot.memory.current(self.user)
        key = lambda p: (p.slot, p.value, p.polarity, p.scope)
        known = {key(p) for p in saved}
        visit = [p for p in s.draft.current(self.user) if key(p) not in known] if s.draft else []
        pref = lambda p: {"label": p.label(), "said": p.evidence, "slot": p.slot, "value": p.value, "polarity": p.polarity, "scope": p.scope}
        searching = bool(s.category or s.search_text or s.constraints)
        filters = self.bot.effective(s)[0] if searching else []
        return {"saved": [pref(p) for p in saved], "visit": [pref(p) for p in visit],
                "topic": " \u00b7 ".join(x for x in (s.category, s.search_text) if x),
                "filters": [{"slot": c.slot, "value": c.value, "label": c.label(), "source": c.source} for c in filters],
                "question": self._question(s)}

    @staticmethod
    def _question(s: Session) -> Optional[dict]:
        if not s.pending:
            return None
        lasting = s.pending.kind == "brand" and not s.for_other and all(o.durable for o in s.pending.ops)
        return {"kind": s.pending.kind, "answers": ["yes", "just this time", "no"] if lasting else ["yes", "no"]}

    def examples(self) -> list[str]:
        if self.bot.vocab.type_words:
            return ["Something comfy to read in by the window", "A rug for the kids' bedroom that hides stains", "I never want leather in my house"]
        return ["Waterproof hiking boots under $180", "I'm a size 10 and I never wear leather", "Headphones for a noisy office"]

    def _reply(self, chat: Chat, entry: dict, reply: Reply) -> dict:
        text = re.sub(r" \(yes / (?:just this time / )?no\)", "", reply.text) if chat.session.pending else reply.text  # the page has buttons
        before, _, after = text.partition(reply.listing) if reply.listing else (text, "", "")
        turn = {**entry, "before": before.strip(), "after": after.strip(), "cards": [_card(c) for c in reply.cards],
                "searched": "constraints" in reply.trace, "ms": reply.trace.get("ms"), "read_by": reply.trace.get("understood_by"),
                "warning": "The language model gave no usable answer, so basic parsing was used for this message." if reply.trace.get("extractor_fallback") else ""}
        chat.log.append(turn)
        return {"turn": turn, **self.state(chat.session)}

    def _chat(self, data: dict) -> Chat:
        chat = self.chats.get(_text(data, "chat"))
        if not chat:
            raise BadRequest("This chat has ended. Start a new one.")
        self.chats.move_to_end(data["chat"])
        return chat


def _text(data: dict, key: str) -> str:
    if not isinstance(data.get(key), str):
        raise BadRequest(f"missing {key}")
    return data[key]


def _card(c) -> dict[str, Any]:
    p, order = c.product, SIZES[SIZE_GROUP.get(c.product.category, "")]
    sizes = sorted((s for s, q in c.offer.stock.items() if q > 0), key=order.index)
    return {"id": p.id, "name": p.name, "price": c.offer.price_label(), "priced": c.offer.price is not None, "color": p.color, "material": p.material,
            "features": list(p.features), "rating": p.rating if p.reviews else None, "reviews": p.reviews, "reason": c.reason,
            "sizes": [] if sizes == ["one size"] else sizes}


def make_server(app: App, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if not self._local():
                return self._send(403, {"error": "This page only works on this computer."})
            if self.path not in FILES:
                return self._send(404, {"error": "not found"})
            name, kind = FILES[self.path]
            self._send(200, (STATIC / name).read_bytes(), kind)

        def do_POST(self):
            # A JSON content type cannot be sent by another site without a permission check that we never grant.
            if not self._local() or self.headers.get_content_type() != "application/json":
                self.close_connection = True
                return self._send(403, {"error": "This page only works on this computer."})
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if not 0 < size <= MAX_BODY:
                    self.close_connection = True
                    raise BadRequest("The request is empty or too large.")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise BadRequest("expected an object")
                self._send(200, app.call(self.path.removeprefix("/api/"), data))
            except (BadRequest, json.JSONDecodeError, UnicodeDecodeError) as e:
                self._send(400, {"error": str(e)})
            except LLMConfigError as e:
                self._send(503, {"error": f"The language model isn't ready: {e}"})
            except Exception:
                traceback.print_exc()
                self._send(500, {"error": "Something went wrong with that message. The terminal has the details."})

        def _local(self) -> bool:
            """Refuse other host names (DNS rebinding) and other sites."""
            here = self.server.server_address[1]
            host = urlsplit("//" + self.headers.get("Host", ""))
            origin = self.headers.get("Origin")
            try:
                ok = host.hostname in LOCAL_NAMES and (host.port or 80) == here
            except ValueError:
                return False
            return ok and origin in (None, f"http://{self.headers.get('Host')}")

        def _send(self, status: int, body, kind: str = "application/json") -> None:
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):  # messages are private, so requests are not logged
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


def main() -> None:
    from .__main__ import start
    args, bot = start("shopping_assistant.web", web=True)
    try:
        server = make_server(App(bot, args.user, about=args.llm), args.port)
    except OSError as e:
        sys.exit(f"Port {args.port} can't be used ({e.strerror}). Try --port {args.port + 1}.")
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"Ready: {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
