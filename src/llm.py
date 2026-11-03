"""
llm.py — Which LLM the agent talks to, and how to reach it.

Both options speak the same OpenAI "chat completions" protocol, so one client
library covers them:

  groq   Groq's cloud API (free tier). Needs GROQ_API_KEY.
  local  A model server running on your own machine, for example Ollama
         (https://ollama.com). Needs no API key and sends no data off the machine.

Everything is configured with environment variables (see .env.example), so
switching from cloud to local — or to a newer model when a provider retires an
old one — never needs a code change:

  LLM_PROVIDER   "groq" or "local".  Default: "groq" if GROQ_API_KEY is set, else "local".
  LLM_MODEL      Model name.         Default: see DEFAULT_MODELS below.
  LLM_BASE_URL   Server address.     Default: Groq's cloud URL, or Ollama on localhost.
  LLM_API_KEY    Key for the server. Default: GROQ_API_KEY for groq, a dummy value for local.
  LLM_TIMEOUT    Seconds to wait for one model reply. Default: 60 for groq, 600 for local
                 (small local models on a CPU can take minutes).
"""

import os
from dataclasses import dataclass

from openai import OpenAI   # works with any server that implements the OpenAI chat API

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
LOCAL_BASE_URL = "http://localhost:11434/v1"    # Ollama's OpenAI-compatible address

# Models known to support tool calling on each provider. Groq retires models from
# time to time (llama-3.3-70b-versatile is gone), so keep LLM_MODEL overridable.
DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "local": "qwen2.5:7b",     # smaller option for weak PCs: "qwen2.5:3b" (much less accurate)
}


@dataclass(frozen=True)
class LLMConfig:
    """Everything needed to build a client. Immutable so it can be shared safely."""
    provider: str      # "groq" or "local"
    base_url: str      # where the server lives
    api_key: str       # sent as a bearer token (local servers ignore it)
    model: str         # model name the server should use
    timeout: float     # seconds to wait for one reply

    @property
    def label(self) -> str:
        """Short text for logs, the UI badge and the README, e.g. 'groq · openai/gpt-oss-120b'."""
        return f"{self.provider} · {self.model}"


def load_config(env=None) -> LLMConfig:
    """
    Read the LLM settings from environment variables.

    `env` defaults to os.environ; tests pass a plain dict instead.
    Raises RuntimeError with a plain-English fix if the setup is incomplete.
    """
    env = os.environ if env is None else env
    provider = (env.get("LLM_PROVIDER") or "").strip().lower()
    if not provider:
        provider = "groq" if env.get("GROQ_API_KEY") else "local"
    if provider not in DEFAULT_MODELS:
        raise RuntimeError(f"LLM_PROVIDER must be 'groq' or 'local', not {provider!r}.")

    if provider == "groq":
        api_key = env.get("LLM_API_KEY") or env.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "No Groq API key found. Set GROQ_API_KEY (free at https://console.groq.com), "
                "or set LLM_PROVIDER=local to use a model on your own machine."
            )
        base_url = env.get("LLM_BASE_URL") or GROQ_BASE_URL
        model = env.get("LLM_MODEL") or env.get("GROQ_MODEL") or DEFAULT_MODELS["groq"]
        default_timeout = "60"
    else:
        api_key = env.get("LLM_API_KEY") or "local-no-key"   # the client library requires some value
        base_url = env.get("LLM_BASE_URL") or LOCAL_BASE_URL
        model = env.get("LLM_MODEL") or DEFAULT_MODELS["local"]
        default_timeout = "600"

    try:
        timeout = float(env.get("LLM_TIMEOUT") or default_timeout)
    except ValueError:
        raise RuntimeError("LLM_TIMEOUT must be a number of seconds.") from None

    return LLMConfig(provider=provider, base_url=base_url.rstrip("/"), api_key=api_key,
                     model=model, timeout=timeout)


def make_client(config: LLMConfig) -> OpenAI:
    """Build the HTTP client for the chosen provider."""
    return OpenAI(base_url=config.base_url, api_key=config.api_key, timeout=config.timeout)


def describe_config() -> dict:
    """
    Safe summary for the health endpoint and UI badge. Never raises and never
    includes the API key — a broken setup shows up as an 'error' note instead.
    """
    try:
        cfg = load_config()
    except RuntimeError as e:
        return {"provider": None, "model": "not configured", "error": str(e)}
    return {"provider": cfg.provider, "model": cfg.model, "label": cfg.label}
