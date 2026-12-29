import http.client
import json
import re
import threading

import pytest

from shopping_assistant import web
from shopping_assistant.pipeline import Session, build_assistant
from shopping_assistant.providers import LLMConfigError


@pytest.fixture
def app():
    return web.App(build_assistant(per_category=80), "u1", about="rules")


@pytest.fixture
def server(app):
    s = web.make_server(app, 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown(); s.server_close()


@pytest.fixture
def ask(server):
    port = server.server_address[1]

    def ask(path, data=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        h = {"Content-Type": "application/json", **{k.replace("_", "-"): v for k, v in headers.items()}}
        c.request("GET" if data is None else "POST", path, None if data is None else data if isinstance(data, bytes) else json.dumps(data), h)
        r = c.getresponse()
        body = r.read().decode()
        c.close()
        return r, json.loads(body) if "json" in r.headers["Content-Type"] else body
    return ask


@pytest.fixture
def chat(ask):
    key = ask("/api/open", {})[1]["chat"]

    def chat(action, **data):
        r, body = ask(f"/api/{action}", {"chat": key, **data})
        assert r.status == 200, body
        return body
    chat.key = key
    chat.say = lambda text: chat("message", message=text)
    return chat


def labels(items):
    return {i["label"] for i in items}


@pytest.mark.spec("WEB-1")
def test_only_this_computer_and_only_this_page(server, ask):
    assert server.server_address[0] == "127.0.0.1"
    port = server.server_address[1]
    assert ask("/")[0].status == 200 and ask("/", Host=f"localhost:{port}")[0].status == 200
    for path, data in (("/", None), ("/api/open", {})):
        assert ask(path, data, Host=f"evil.example:{port}")[0].status == 403
        assert ask(path, data, Origin="https://evil.example")[0].status == 403
    assert ask("/api/open", {}, Origin=f"http://127.0.0.1:{port}")[0].status == 200
    assert ask("/api/open", {}, Content_Type="text/plain")[0].status == 403


@pytest.mark.spec("WEB-2")
def test_same_answer_as_the_terminal_in_structured_form(app, chat):
    text = "waterproof hiking boots under $180"
    got, plain = chat.say(text), app.bot.handle(Session("someone-else"), text)
    turn = got["turn"]
    assert [c["id"] for c in turn["cards"]] == [c.product.id for c in plain.cards] and len(turn["cards"]) == 4
    assert turn["cards"][0]["name"] not in turn["before"] + turn["after"]
    assert "that fit" in turn["before"] and turn["after"] == "What size? I'll check that it's in stock."
    assert labels(got["filters"]) == {"waterproof", "at most $180"}
    more = chat.say("compare 1 and 3")["turn"]
    assert [c["id"] for c in more["cards"]] == [turn["cards"][0]["id"], turn["cards"][2]["id"]] and not more["searched"]


@pytest.mark.spec("WEB-2")
def test_open_question_comes_with_its_answers(app, chat):
    got = chat.say("I never wear leather")
    assert got["question"] == {"kind": "save", "answers": ["yes", "no"]} and "yes / no" not in got["turn"]["before"]
    got = chat.say("yes")
    assert got["question"] is None and labels(got["saved"]) == {"no leather"}
    got = chat.say("I always avoid Halcyra, it squeaks")
    assert got["question"] == {"kind": "brand", "answers": ["yes", "just this time", "no"]}


@pytest.mark.spec("WEB-3")
def test_filters_show_their_source_and_can_be_dropped(app, chat):
    chat.say("I never wear leather"); chat.say("yes")
    chat.say("I hate wool"); chat.say("no")
    got = chat.say("black sneakers under $150")
    assert {f["label"]: f["source"] for f in got["filters"]} == {
        "black": "session", "at most $150": "session", "no leather": "memory", "no suede": "memory", "no wool": "visit"}
    got = chat("drop_filter", slot="color", value="black")
    assert "black" not in labels(got["filters"]) and got["turn"]["cards"] and got["turn"]["did"] == "Removed filter: black"
    got = chat("drop_filter", slot="material", value="leather")
    assert not {"no leather", "no suede"} & labels(got["filters"]) and labels(got["saved"]) == {"no leather"}


@pytest.mark.spec("WEB-4")
def test_memory_can_be_seen_removed_and_erased(app, ask, chat):
    chat.say("I never wear leather and I'm a size 10"); chat.say("yes")
    got = chat.say("I hate wool")
    assert labels(got["saved"]) == {"no leather", "size 10 (for shoes)"} and labels(got["visit"]) == {"no wool"}
    pref = next(p for p in got["saved"] if p["label"] == "no leather")
    assert pref["said"].lower() == "i never wear leather and i'm a size 10"
    got = chat("forget", **{k: pref[k] for k in ("slot", "value", "polarity", "scope")})
    assert labels(got["saved"]) == {"size 10 (for shoes)"}
    assert "no leather" not in labels(chat.say("sneakers")["filters"])
    got = chat("erase")
    assert got["saved"] == [] and got["log"] == [] and app.bot.memory.history("u1") == []
    assert ask("/api/message", {"chat": chat.key, "message": "hi"})[0].status == 400


@pytest.mark.spec("WEB-5")
def test_reload_new_chat_and_limit(app, ask, chat, monkeypatch):
    chat.say("I'm a size 10"); chat.say("yes"); chat.say("sneakers")
    again = ask("/api/open", {"chat": chat.key})[1]
    assert again["chat"] == chat.key and [t["you"] for t in again["log"]] == ["I'm a size 10", "yes", "sneakers"]
    new = ask("/api/open", {"chat": None})[1]
    assert new["log"] == [] and new["filters"] == [] and labels(new["saved"]) == {"size 10 (for shoes)"}
    monkeypatch.setattr(web, "MAX_CHATS", 2)
    ask("/api/open", {})
    assert len(app.chats) == 2


@pytest.mark.spec("WEB-6")
def test_page_is_self_contained_and_never_builds_html(ask):
    page, code, style = (ask(p)[1] for p in ("/", "/app.js", "/style.css"))
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(", code)
    assert not re.search(r"https?://|//cdn|@import", page + code + style)
    policy = ask("/")[0].headers["Content-Security-Policy"]
    assert "default-src 'none'" in policy and "unsafe" not in policy
    assert ask("/../pipeline.py")[0].status == 404


@pytest.mark.spec("WEB-7")
def test_problems_are_explained_and_the_chat_goes_on(app, ask, chat, monkeypatch, capsys):
    say = lambda text: ask("/api/message", {"chat": chat.key, "message": text})
    normal = app.bot.handle

    def broken(error):
        def handle(*_):
            raise error
        return handle
    monkeypatch.setattr(app.bot, "handle", broken(LLMConfigError("start Ollama")))
    r, body = say("boots")
    assert r.status == 503 and "start Ollama" in body["error"]
    monkeypatch.setattr(app.bot, "handle", broken(RuntimeError("secret detail")))
    r, body = say("boots")
    assert r.status == 500 and "secret detail" not in body["error"]
    monkeypatch.setattr(app.bot, "handle", normal)
    assert say("hiking boots")[1]["turn"]["cards"]
    for bad in ({"chat": chat.key, "message": "  "}, {"chat": chat.key, "message": "x" * 1001}, {"chat": chat.key}, {"chat": "nope", "message": "hi"}, b"[1]", b"{"):
        assert ask("/api/message", bad)[0].status == 400


@pytest.mark.spec("WEB-7")
def test_simultaneous_messages_do_not_mix(ask):
    results, words = {}, ["sneakers", "headphones", "backpacks", "jackets"]

    def one(word):
        key = ask("/api/open", {})[1]["chat"]
        for _ in range(5):
            results.setdefault(word, []).append(ask("/api/message", {"chat": key, "message": word})[1]["topic"])
    threads = [threading.Thread(target=one, args=(w,)) for w in words]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert results == {w: [w] * 5 for w in words}
