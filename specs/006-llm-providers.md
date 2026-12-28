# 006 LLM providers

**Goal.** Swap the LLM without touching the rest of the system. Ollama is the default.

- **LLM-1** The pipeline depends on one method, `complete_json(system, content, schema)`, which returns a validated object. No provider name or SDK appears outside `providers.py`.
- **LLM-2** A provider is chosen with one string, `provider:model`, for example `ollama:qwen3:8b`. New providers are added with `register_provider`.
- **LLM-3** Built in: `ollama` (default, local, no extra package), `openai` (any server with an OpenAI-style chat endpoint) and `anthropic`.
- **LLM-4** Transient failures and unusable output raise `LLMUnusable`, and the turn falls back to rules or templates. The shopper-facing CLI says when that happened.
- **LLM-8** Output length is capped, so a model that loops fails quickly and the turn falls back.
- **LLM-5** Mistakes that need a person (unknown provider, missing model, rejected key) raise `LLMConfigError` with the fix in the message.
- **LLM-6** Every response is validated against the schema locally, whatever the provider promises.
- **LLM-7** Keys come only from environment variables, and never appear in errors or traces.
