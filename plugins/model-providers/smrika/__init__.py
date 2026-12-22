"""Smrika Brain model-provider plugin (local Apple Silicon Mac bridge).

Connects Hermes Agent to Mithilesh's local Smrika brain server (smrika_brain.server),
which exposes an OpenAI-compatible /v1/chat/completions API backed by SmrikaLM
(~/BABY/baby/smrika_lm_chat.py + smrika_lm/best.pt on Apple MPS) with optional
local Ollama hybrid routing for structured tool-calling turns.

Like LM Studio, base_url is intentionally left empty on the profile so loopback
URL->provider inference never hijacks Ollama, llama.cpp, or vLLM endpoints.
"""

from __future__ import annotations

from providers import register_provider
from providers.base import ProviderProfile

DEFAULT_SMRIKA_BASE_URL = "http://127.0.0.1:8788/v1"


def normalize_smrika_base_url(base_url: str) -> str:
    """Return a normalized OpenAI-compatible .../v1 base URL for the Smrika bridge."""
    root = str(base_url or "").strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1"):
        if root.endswith(suffix):
            root = root[: -len(suffix)].rstrip("/")
            break
    return (root or "http://127.0.0.1:8788") + "/v1"


class SmrikaProfile(ProviderProfile):
    """Local Smrika brain provider with normalized loopback base URL."""

    def runtime_base_url(self, *, api_key: str, default: str, env_url: str) -> str:
        return normalize_smrika_base_url(env_url.rstrip("/") if env_url else (default or DEFAULT_SMRIKA_BASE_URL))


register_provider(
    SmrikaProfile(
        name="smrika",
        aliases=("smrika-brain", "smrika-lm"),
        display_name="Smrika Brain (Local Mac)",
        description="Local Smrika brain bridge (SmrikaLM + Ollama hybrid for Apple Silicon)",
        env_vars=("SMRIKA_API_KEY", "SMRIKA_BASE_URL"),
        supports_model_listing=True,
        supports_health_check=True,
        supports_streaming=True,
        default_aux_model="smrika-ollama",
    )
)
