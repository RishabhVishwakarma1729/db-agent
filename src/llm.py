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

import os  # read environment variables
from dataclasses import dataclass  # for the small, unchangeable config object

from openai import OpenAI   # works with any server that implements the OpenAI chat API

GROQ_BASE_URL = "https://api.groq.com/openai/v1"  # Groq's OpenAI-compatible address
LOCAL_BASE_URL = "http://localhost:11434/v1"    # Ollama's OpenAI-compatible address

# Models known to support tool calling on each provider. Groq retires models from
# time to time (llama-3.3-70b-versatile is gone), so keep LLM_MODEL overridable.
DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "local": "qwen2.5:7b",     # smaller option for weak PCs: "qwen2.5:3b" (much less accurate)
}


@dataclass(frozen=True)
class LLMConfig:  # one bundle holding everything needed to reach a model
    """Everything needed to build a client. Immutable so it can be shared safely."""
    provider: str      # "groq" or "local"
    base_url: str      # where the server lives
    api_key: str       # sent as a bearer token (local servers ignore it)
    model: str         # model name the server should use
    timeout: float     # seconds to wait for one reply

    @property
    def label(self) -> str:  # short readable name used in logs and the UI badge
        """Short text for logs, the UI badge and the README, e.g. 'groq · openai/gpt-oss-120b'."""
        return f"{self.provider} · {self.model}"  # e.g. 'groq · openai/gpt-oss-120b'


def load_config(env=None) -> LLMConfig:  # read the settings from environment variables
    """
    Read the LLM settings from environment variables.

    `env` defaults to os.environ; tests pass a plain dict instead.
    Raises RuntimeError with a plain-English fix if the setup is incomplete.
    """
    env = os.environ if env is None else env  # tests can pass a plain dict instead of the real environment
    provider = (env.get("LLM_PROVIDER") or "").strip().lower()  # tidy the provider name: trim spaces, lower-case
    if not provider:  # nothing chosen explicitly, so we have to guess
        provider = "groq" if env.get("GROQ_API_KEY") else "local"  # a Groq key means cloud, otherwise assume a local server
    if provider not in DEFAULT_MODELS:  # only 'groq' and 'local' are supported
        raise RuntimeError(f"LLM_PROVIDER must be 'groq' or 'local', not {provider!r}.")  # stop early with a message that says what to fix

    if provider == "groq":  # cloud setup
        api_key = env.get("LLM_API_KEY") or env.get("GROQ_API_KEY")  # a generic key wins, otherwise the Groq-specific one
        if not api_key:  # cloud mode cannot work without a key
            raise RuntimeError(  # explain both ways out: get a key, or go local
                "No Groq API key found. Set GROQ_API_KEY (free at https://console.groq.com), "
                "or set LLM_PROVIDER=local to use a model on your own machine."
            )
        base_url = env.get("LLM_BASE_URL") or GROQ_BASE_URL  # allow overriding the address, default to Groq
        model = env.get("LLM_MODEL") or env.get("GROQ_MODEL") or DEFAULT_MODELS["groq"]  # LLM_MODEL first, then the old GROQ_MODEL name, then our default
        default_timeout = "60"  # cloud replies come back quickly
    else:
        api_key = env.get("LLM_API_KEY") or "local-no-key"   # the client library requires some value
        base_url = env.get("LLM_BASE_URL") or LOCAL_BASE_URL  # default to Ollama running on this machine
        model = env.get("LLM_MODEL") or DEFAULT_MODELS["local"]  # default local model
        default_timeout = "600"  # a CPU-only machine can take minutes per reply

    try:  # the timeout has to be a number
        timeout = float(env.get("LLM_TIMEOUT") or default_timeout)  # use the user's value if given, otherwise this provider's default
    except ValueError:
        raise RuntimeError("LLM_TIMEOUT must be a number of seconds.") from None  # 'from None' hides the confusing inner traceback

    return LLMConfig(provider=provider, base_url=base_url.rstrip("/"), api_key=api_key,  # build the final config (drop a trailing slash from the address)
                     model=model, timeout=timeout)


def make_client(config: LLMConfig) -> OpenAI:  # create the HTTP client for the chosen server
    """Build the HTTP client for the chosen provider."""
    return OpenAI(base_url=config.base_url, api_key=config.api_key, timeout=config.timeout)  # the same client class works for Groq and for local servers


def describe_config() -> dict:  # safe summary for the health endpoint and the UI badge
    """
    Safe summary for the health endpoint and UI badge. Never raises and never
    includes the API key — a broken setup shows up as an 'error' note instead.
    """
    try:  # a broken setup must not crash the health check
        cfg = load_config()  # read the real settings
    except RuntimeError as e:
        return {"provider": None, "model": "not configured", "error": str(e)}  # report the problem as text instead of raising it
    return {"provider": cfg.provider, "model": cfg.model, "label": cfg.label}  # note: the API key is deliberately left out
