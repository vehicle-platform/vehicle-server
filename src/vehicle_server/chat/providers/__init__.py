"""LLM providers behind POST /chat (D-124): one `Provider` interface, two adapters.

`OpenAICompatibleProvider` covers the local llama-server and every OpenAI-compatible
distributor; `AnthropicProvider` uses the official SDK. `presets` is pure data (importable
without the `chat` extra); the adapters import `httpx` / `anthropic` and are loaded lazily.
"""
