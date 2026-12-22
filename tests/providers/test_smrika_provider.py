"""Tests for the Smrika Brain model-provider plugin and Mac M2 8 GB preset."""

from pathlib import Path

import pytest
import yaml

from providers import get_provider_profile, list_providers


def test_smrika_provider_discovered_and_aliased():
    profile = get_provider_profile("smrika")
    assert profile is not None
    assert profile.name == "smrika"
    assert profile.display_name == "Smrika Brain (Local Mac)"
    assert profile.base_url == ""  # Must stay empty so loopback inference doesn't hijack Ollama/vLLM
    assert "SMRIKA_API_KEY" in profile.env_vars
    assert "SMRIKA_BASE_URL" in profile.env_vars

    for alias in ("smrika-brain", "smrika-lm"):
        aliased = get_provider_profile(alias)
        assert aliased is not None
        assert aliased.name == "smrika"

    assert "smrika" in {p.name for p in list_providers()}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", "http://127.0.0.1:8788/v1"),
        ("http://127.0.0.1:8788", "http://127.0.0.1:8788/v1"),
        ("http://127.0.0.1:8788/", "http://127.0.0.1:8788/v1"),
        ("http://127.0.0.1:8788/v1", "http://127.0.0.1:8788/v1"),
        ("http://127.0.0.1:8788/v1/chat/completions", "http://127.0.0.1:8788/v1"),
        ("http://localhost:9000/chat/completions", "http://localhost:9000/v1"),
    ],
)
def test_smrika_runtime_base_url_normalization(raw, expected):
    profile = get_provider_profile("smrika")
    assert profile is not None
    assert profile.runtime_base_url(api_key="smrika-local", default="", env_url=raw) == expected


def test_mac_m2_8gb_preset_yaml_is_valid():
    cfg_path = Path(__file__).resolve().parents[2] / "configs" / "mac-m2-8gb-smrika.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert data["model"]["provider"] == "smrika"
    assert data["model"]["default"] == "smrika-hybrid"
    assert data["model"]["base_url"] == "http://127.0.0.1:8788/v1"
    assert data["model"]["context_length"] == 65536
    assert data["max_concurrent_sessions"] == 2
    assert data["browser"]["inactivity_timeout"] == 60
    assert data["stt"]["enabled"] is False
    assert data["compression"]["enabled"] is True
    assert data["compression"]["threshold"] == 0.45
