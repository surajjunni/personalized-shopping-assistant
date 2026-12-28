import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from pydantic import BaseModel

from shopping_assistant import providers
from shopping_assistant.providers import (AnthropicProvider, LLMConfigError, LLMUnusable, OllamaProvider, OpenAICompatibleProvider,
                                          get_provider, register_provider)

PKG = Path(providers.__file__).parent


class Answer(BaseModel):
    n: int
    note: str = ""


@pytest.fixture
def server():
    """A real local HTTP server whose next reply the test sets."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            s = self.server
            s.path, s.headers_in = self.path, dict(self.headers)
            s.body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            status, body = s.reply
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    s = HTTPServer(("127.0.0.1", 0), Handler)
    s.url = f"http://127.0.0.1:{s.server_port}"
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


def ollama_says(text, **kw):
    return 200, {"message": {"content": text}, "done_reason": "stop", **kw}


def openai_says(text, finish="stop"):
    return 200, {"choices": [{"message": {"content": text}, "finish_reason": finish}]}


@pytest.mark.spec("LLM-1")
def test_vendor_names_stay_in_the_adapter():
    for f in PKG.glob("*.py"):
        if f.name not in ("providers.py", "__main__.py"):
            code = re.sub(r'""".*?"""', "", f.read_text(), flags=re.S)
            assert not re.search(r"ollama|openai|anthropic|claude", code, re.I), f.name


@pytest.mark.spec("LLM-2")
def test_selection_and_registration():
    assert get_provider("ollama:qwen3:8b").model == "qwen3:8b"
    register_provider("mine", lambda model: ("mine", model))
    try:
        assert get_provider("mine:x") == ("mine", "x")
    finally:
        providers._REGISTRY.pop("mine")


@pytest.mark.spec("LLM-3")
def test_default_is_ollama_and_all_three_work(server):
    assert isinstance(get_provider(), OllamaProvider)

    server.reply = ollama_says('{"n": 1}')
    assert OllamaProvider("m", server.url).complete_json("sys", "hi", Answer).n == 1
    assert server.path == "/api/chat" and server.body["format"]["required"] == ["n", "note"]

    server.reply = openai_says('{"n": 2}')
    assert OpenAICompatibleProvider("m", server.url + "/v1", "k").complete_json("sys", "hi", Answer).n == 2
    assert server.path == "/v1/chat/completions" and server.headers_in["Authorization"] == "Bearer k"

    assert AnthropicProvider("m", client=FakeSDKClient(Answer(n=3))).complete_json("sys", "hi", Answer).n == 3


class FakeSDKClient:
    def __init__(self, result=None, error=None, stop="end_turn"):
        self.beta = self.messages = self
        self.result, self.error, self.stop = result, error, stop

    def parse(self, **kw):
        if self.error:
            raise self.error
        return type("R", (), {"stop_reason": self.stop, "parsed_output": self.result})()


def sdk_error(name, status):
    anthropic, httpx2 = pytest.importorskip("anthropic"), pytest.importorskip("httpx2")
    return getattr(anthropic, name)("x", response=httpx2.Response(status, request=httpx2.Request("POST", "https://example.test")), body=None)


@pytest.mark.spec("LLM-4")
def test_transient_failures(server):
    ask = lambda p: p.complete_json("s", "c", Answer)
    for reply in [(500, {}), (429, {}), ollama_says('{"n": 1}', done_reason="length")]:
        server.reply = reply
        with pytest.raises(LLMUnusable):
            ask(OllamaProvider("m", server.url))
    server.reply = openai_says('{"n"', finish="length")
    with pytest.raises(LLMUnusable):
        ask(OpenAICompatibleProvider("m", server.url))
    with pytest.raises(LLMUnusable, match="cannot reach"):
        ask(OllamaProvider("m", "http://127.0.0.1:9"))
    for client in (FakeSDKClient(error=sdk_error("RateLimitError", 429)), FakeSDKClient(Answer(n=1), stop="refusal")):
        with pytest.raises(LLMUnusable):
            ask(AnthropicProvider("m", client=client))


@pytest.mark.spec("LLM-8")
def test_output_is_capped(server):
    server.reply = ollama_says('{"n": 1}')
    OllamaProvider("m", server.url).complete_json("s", "c", Answer)
    assert 0 < server.body["options"]["num_predict"] <= 1000


@pytest.mark.spec("LLM-5")
def test_mistakes_say_how_to_fix_them(server):
    with pytest.raises(LLMConfigError, match="Available: anthropic, ollama, openai"):
        get_provider("nope")
    server.reply = (404, {"error": "model not found"})
    with pytest.raises(LLMConfigError, match="ollama pull m"):
        OllamaProvider("m", server.url).complete_json("s", "c", Answer)
    with pytest.raises(LLMConfigError):
        AnthropicProvider("m", client=FakeSDKClient(error=sdk_error("AuthenticationError", 401))).complete_json("s", "c", Answer)


@pytest.mark.spec("LLM-6")
@pytest.mark.parametrize("text", ["not json", '{"n": "many"}', "", "{}"])
def test_output_is_validated_locally(server, text):
    server.reply = ollama_says(text)
    with pytest.raises(LLMUnusable):
        OllamaProvider("m", server.url).complete_json("s", "c", Answer)


@pytest.mark.spec("LLM-7")
def test_key_comes_from_env_and_does_not_leak(server, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sekret-value")
    server.reply = (401, {"error": "bad key sekret-value"})
    with pytest.raises(LLMConfigError) as e:
        OpenAICompatibleProvider("m", server.url).complete_json("s", "c", Answer)
    assert server.headers_in["Authorization"] == "Bearer sekret-value"
    assert "sekret-value" not in str(e.value)
