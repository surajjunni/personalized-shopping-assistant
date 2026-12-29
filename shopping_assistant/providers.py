"""LLM adapter (specs/006-llm-providers.md). The only module that knows about specific LLM vendors."""
from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.request
from typing import Callable, Optional, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)
DEFAULT_PROVIDER = "ollama"
MAX_OUTPUT_TOKENS = 700  # real frames need under 300; a looping model should fail fast


class LLMUnusable(Exception):
    """Transient failure or unusable output. Callers fall back to a deterministic path."""


class LLMConfigError(Exception):
    """Something a person has to fix. Never swallowed."""


class LLMProvider(Protocol):
    def complete_json(self, system: str, content: str, schema: type[T]) -> T: ...


# --------------------------------------------------------------------------- shared helpers
def strict_schema(schema: type[BaseModel]) -> dict:
    """JSON schema with every property required, so small models state each field instead of skipping it."""
    def walk(node):
        if isinstance(node, dict):
            node = {k: walk(v) for k, v in node.items() if k != "default"}
            if node.get("type") == "object" and "properties" in node:
                node.update(required=list(node["properties"]), additionalProperties=False)
            return node
        return [walk(n) for n in node] if isinstance(node, list) else node
    return walk(schema.model_json_schema())


def validate(text: Optional[str], schema: type[T]) -> T:
    try:
        return schema.model_validate_json(text or "")
    except ValidationError as e:
        raise LLMUnusable(f"output did not match {schema.__name__}") from e


def with_schema(system: str, schema: dict) -> str:
    return f"{system}\n\nReply with one JSON object that follows this schema:\n{json.dumps(schema)}"


def post_json(url: str, body: dict, headers: dict[str, str], timeout: float) -> tuple[int, dict]:
    """POST and return (status, body). Network trouble and 5xx/429 become LLMUnusable."""
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code == 429 or e.code >= 500:
            raise LLMUnusable(f"HTTP {e.code}") from None
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, {}
    except (urllib.error.URLError, socket.timeout, ConnectionError) as e:
        raise LLMUnusable(f"cannot reach {url.split('/api')[0].split('/v1')[0]}: {type(e).__name__}") from None
    except ValueError:
        raise LLMUnusable("response was not JSON") from None


# --------------------------------------------------------------------------- providers
class OllamaProvider:
    """Local models through Ollama's native API. Nothing leaves the machine with the default host."""

    def __init__(self, model: Optional[str] = None, host: Optional[str] = None, timeout: float = 120):
        self.model = model or "qwen3.5:9b"  # best score and fastest in evals/results-models.json
        host = host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        self.host = (host if "://" in host else f"http://{host}").rstrip("/")
        self.timeout = timeout

    def complete_json(self, system, content, schema):
        js = strict_schema(schema)
        status, body = post_json(f"{self.host}/api/chat", {
            "model": self.model, "stream": False, "think": False, "format": js, "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": MAX_OUTPUT_TOKENS},
            "messages": [{"role": "system", "content": with_schema(system, js)}, {"role": "user", "content": content}],
        }, {}, self.timeout)
        if status == 404:
            raise LLMConfigError(f"Ollama has no model '{self.model}'. Run: ollama pull {self.model}")
        if status != 200:
            raise LLMConfigError(f"Ollama rejected the request (HTTP {status}): {body.get('error', '')}")
        if body.get("done_reason") == "length":
            raise LLMUnusable("output was cut off")
        return validate(body.get("message", {}).get("content"), schema)


class OpenAICompatibleProvider:
    """Any server with POST {base}/chat/completions. Set LLM_BASE_URL and, if needed, LLM_API_KEY."""

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None, api_key: Optional[str] = None, timeout: float = 60):
        if not model:
            raise LLMConfigError("Name a model, for example openai:<model>")
        self.model, self.timeout = model, timeout
        self.base = (base_url or os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self._key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")

    def complete_json(self, system, content, schema):
        js = strict_schema(schema)
        status, body = post_json(f"{self.base}/chat/completions", {
            "model": self.model,
            "messages": [{"role": "system", "content": with_schema(system, js)}, {"role": "user", "content": content}],
            "response_format": {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": js, "strict": True}},
        }, {"Authorization": f"Bearer {self._key}"} if self._key else {}, self.timeout)
        if status in (401, 403):
            raise LLMConfigError(f"{self.base} rejected the credentials (HTTP {status}). Check LLM_API_KEY.")
        if status != 200:
            raise LLMConfigError(f"{self.base} rejected the request for model '{self.model}' (HTTP {status}).")
        choice = (body.get("choices") or [{}])[0]
        if choice.get("finish_reason") not in ("stop", None):
            raise LLMUnusable(f"finish_reason={choice.get('finish_reason')}")
        return validate((choice.get("message") or {}).get("content"), schema)


class AnthropicProvider:
    """Claude through the official SDK, which finds credentials itself. Needs: pip install '.[anthropic]'"""

    def __init__(self, model: Optional[str] = None, client=None, effort: str = "low"):
        try:
            import anthropic
        except ImportError:
            raise LLMConfigError("The anthropic package is missing. Run: pip install '.[anthropic]'") from None
        self._sdk = anthropic
        self.client = client or anthropic.Anthropic(timeout=30.0)
        self.model, self.effort = model or "claude-opus-5-6", effort

    def complete_json(self, system, content, schema):
        a = self._sdk
        try:
            r = self.client.beta.messages.parse(
                model=self.model, max_tokens=16000,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": content}],
                output_format=schema, output_config={"effort": self.effort},
                # If a safety classifier declines, the API retries on a model it picks.
                betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        except (a.AuthenticationError, a.PermissionDeniedError) as e:
            raise LLMConfigError(f"Anthropic rejected the credentials (HTTP {e.status_code}).") from None
        except (a.RateLimitError, a.InternalServerError, a.APIConnectionError) as e:
            raise LLMUnusable(type(e).__name__) from e
        except a.APIStatusError as e:
            raise LLMConfigError(f"Anthropic rejected the request for model '{self.model}' (HTTP {e.status_code}).") from e
        except ValueError as e:  # malformed JSON or schema mismatch
            raise LLMUnusable("invalid structured output") from e
        if r.stop_reason != "end_turn" or r.parsed_output is None:
            raise LLMUnusable(f"stop_reason={r.stop_reason}")
        return r.parsed_output


# --------------------------------------------------------------------------- registry
_REGISTRY: dict[str, Callable[[Optional[str]], LLMProvider]] = {}


def register_provider(name: str, factory: Callable[[Optional[str]], LLMProvider]) -> None:
    """factory receives the model name, or None when the user gave only the provider."""
    _REGISTRY[name] = factory


register_provider("ollama", OllamaProvider)
register_provider("openai", OpenAICompatibleProvider)
register_provider("anthropic", AnthropicProvider)


def get_provider(spec: str = DEFAULT_PROVIDER) -> LLMProvider:
    """'ollama', 'ollama:qwen3:8b', 'openai:<model>', 'anthropic' ... Only the first colon separates."""
    name, _, model = spec.partition(":")
    if name not in _REGISTRY:
        raise LLMConfigError(f"Unknown LLM provider '{name}'. Available: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[name](model or None)
