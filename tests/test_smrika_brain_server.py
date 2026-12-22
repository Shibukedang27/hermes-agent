"""Unit and HTTP integration tests for the Smrika Brain OpenAI-compatible bridge."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

from smrika_brain.server import (
    BridgeConfig,
    SmrikaBrainBridge,
    build_chat_completion_response,
    create_server,
    messages_to_smrika_turn,
    needs_tool_capable_backend,
)


class _FakeSmrikaLM:
    def __init__(self, reply_text: str | None = "Hey ra! Ready to help.") -> None:
        self.reply_text = reply_text
        self.last_how = "model (happy)"
        self.calls: list[tuple[str, list[tuple[str, str]]]] = []

    def reply(self, text: str, history=()):
        self.calls.append((text, list(history)))
        return self.reply_text


def test_messages_to_smrika_turn_extracts_history_and_multimodal():
    messages = [
        {"role": "system", "content": "ignored system prompt"},
        {"role": "user", "content": "Hey Smrika"},
        {"role": "assistant", "content": "Hi Mithilesh!"},
        {
            "role": "user",
            "content": [{"type": "text", "text": "em chesthunnav?"}],
        },
    ]
    user_text, history = messages_to_smrika_turn(messages)
    assert user_text == "em chesthunnav?"
    assert history == [("Mithilesh", "Hey Smrika"), ("Smrika", "Hi Mithilesh!")]


def test_needs_tool_capable_backend():
    assert not needs_tool_capable_backend({"messages": [{"role": "user", "content": "hi"}]})
    assert needs_tool_capable_backend(
        {"messages": [{"role": "user", "content": "list files"}], "tools": [{"type": "function"}]}
    )
    assert needs_tool_capable_backend(
        {"messages": [{"role": "tool", "content": "ok"}]}
    )
    assert needs_tool_capable_backend(
        {"messages": [{"role": "user", "content": "json"}], "response_format": {"type": "json_object"}}
    )


def test_hybrid_routing_chat_vs_tools_and_idle_unload():
    fake_lm = _FakeSmrikaLM("All set on your Mac!")
    ollama_calls: list[str] = []

    def fake_ollama(payload, target_model):
        ollama_calls.append(target_model)
        return build_chat_completion_response(
            model=target_model,
            content="tool-plan",
            backend_info=f"ollama:{target_model}",
        )

    bridge = SmrikaBrainBridge(
        BridgeConfig(ollama_model="qwen3.5:2b", idle_unload_sec=10),
        smrika_loader=lambda: fake_lm,
        ollama_caller=fake_ollama,
    )

    # 1. Pure chat turn -> SmrikaLM
    chat_resp = bridge.complete(
        {"model": "smrika-hybrid", "messages": [{"role": "user", "content": "ela unnav?"}]}
    )
    assert chat_resp["choices"][0]["message"]["content"] == "All set on your Mac!"
    assert chat_resp["smrika_backend"].startswith("smrika_lm:")
    assert len(fake_lm.calls) == 1
    assert ollama_calls == []

    # 2. Tool-calling turn -> local Ollama
    tool_resp = bridge.complete(
        {
            "model": "smrika-hybrid",
            "messages": [{"role": "user", "content": "check disk space"}],
            "tools": [{"type": "function", "function": {"name": "terminal"}}],
        }
    )
    assert tool_resp["smrika_backend"] == "ollama:qwen3.5:2b"
    assert ollama_calls == ["qwen3.5:2b"]

    # 3. Direct ollama:<tag> override
    gemma_resp = bridge.complete(
        {"model": "ollama:gemma3:4b", "messages": [{"role": "user", "content": "summarize"}]}
    )
    assert gemma_resp["smrika_backend"] == "ollama:gemma3:4b"
    assert ollama_calls[-1] == "gemma3:4b"

    # 4. Idle unload releases loaded SmrikaLM
    assert bridge._smrika_model is not None
    assert bridge.unload_if_idle(now=bridge._last_smrika_use + 15) is True
    assert bridge._smrika_model is None


def test_http_bridge_endpoints_json_and_sse_streaming():
    fake_lm = _FakeSmrikaLM("Streaming from Smrika!")
    bridge = SmrikaBrainBridge(
        BridgeConfig(host="127.0.0.1", port=0, api_key="secret-token"),
        smrika_loader=lambda: fake_lm,
    )
    server = create_server(bridge)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # /health is unauthenticated
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["status"] == "ok"

        # /v1/models requires bearer token when custom api_key is configured
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5)
            raise AssertionError("expected 401")
        except urllib.error.HTTPError as err:
            assert err.code == 401

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/models",
            headers={"Authorization": "Bearer secret-token"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            models = json.loads(r.read().decode("utf-8"))
        ids = {m["id"] for m in models["data"]}
        assert {"smrika-hybrid", "smrika-lm", "smrika-ollama"}.issubset(ids)

        # Non-streaming chat completion
        body = json.dumps(
            {"model": "smrika-lm", "messages": [{"role": "user", "content": "hi"}]}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer secret-token",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            comp = json.loads(r.read().decode("utf-8"))
        assert comp["choices"][0]["message"]["content"] == "Streaming from Smrika!"

        # Streaming SSE chat completion
        stream_body = json.dumps(
            {"model": "smrika-lm", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=stream_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer secret-token",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            sse = r.read().decode("utf-8")
        assert "Streaming from Smrika!" in sse
        assert "data: [DONE]" in sse
    finally:
        server.shutdown()
        server.server_close()

# ---------------------------------------------------------------------------
# Fast casual routing + Groq / NVIDIA tool backends
# ---------------------------------------------------------------------------

import http.server
import os

import pytest

from smrika_brain.server import in_tool_loop, is_casual_message

TOOLS = [{"type": "function", "function": {"name": "terminal"}}]
CLOUD_ENV = (
    "GROQ_API_KEY", "NVIDIA_API_KEY", "GROQ_MODEL", "NVIDIA_MODEL", "GROQ_BASE_URL",
    "NVIDIA_BASE_URL", "SMRIKA_TOOL_BACKEND",
)
FAKE_GROQ = "fake-groq-value-for-tests"
FAKE_NVIDIA = "fake-nvidia-value-for-tests"


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for k in CLOUD_ENV:
        monkeypatch.delenv(k, raising=False)
    env_file = tmp_path / "hermes.env"
    env_file.write_text("SMRIKA_API_KEY=smrika-local\n")
    monkeypatch.setenv("SMRIKA_ENV_FILE", str(env_file))
    return env_file


def _make_bridge(fake_lm=None):
    calls = {"ollama": [], "cloud": []}

    def fake_ollama(payload, target_model):
        calls["ollama"].append(target_model)
        return build_chat_completion_response(
            model=target_model, content="ollama says hi", backend_info=f"ollama:{target_model}"
        )

    def fake_cloud(backend, payload, model):
        calls["cloud"].append(backend)
        return build_chat_completion_response(
            model=model,
            content="",
            tool_calls=[{"id": "call_1", "type": "function",
                         "function": {"name": "terminal", "arguments": "{\"command\": \"ls\"}"}}],
            backend_info=f"{backend}:{model}",
        )

    bridge = SmrikaBrainBridge(
        BridgeConfig(ollama_model="qwen3.5:2b", env_file=os.environ["SMRIKA_ENV_FILE"]),
        smrika_loader=lambda: fake_lm or _FakeSmrikaLM("Hey ra! Bagunnanu."),
        ollama_caller=fake_ollama,
        cloud_caller=fake_cloud,
    )
    return bridge, calls


def test_is_casual_message_detection():
    for t in ("hi", "em chesthunnav?", "ela unnav?", "thanks bro", "who are you?"):
        assert is_casual_message(t), t
    for t in (
        "list files in ~/hermes-agent", "run pytest", "read README.md", "open https://example.com",
        "check disk space", "```ls```", "git status", "delete the old file",
    ):
        assert not is_casual_message(t), t


def test_in_tool_loop_only_after_latest_user_message():
    assert in_tool_loop([
        {"role": "user", "content": "list files"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "a.py"},
    ])
    # Earlier tool loop finished, then a new casual user message -> not mid-loop.
    assert not in_tool_loop([
        {"role": "user", "content": "list files"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "a.py"},
        {"role": "assistant", "content": "a.py"},
        {"role": "user", "content": "hi"},
    ])


@pytest.mark.parametrize("text", ["hi", "em chesthunnav?"])
def test_casual_chat_with_tools_attached_goes_to_smrika_lm(clean_env, monkeypatch, text):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_GROQ)
    bridge, calls = _make_bridge()
    resp = bridge.complete({
        "model": "smrika-hybrid",
        "messages": [{"role": "system", "content": "You are Hermes"},
                     {"role": "user", "content": text}],
        "tools": TOOLS,
    })
    assert resp["smrika_backend"].startswith("smrika_lm:")
    assert calls["cloud"] == [] and calls["ollama"] == []


def _action_payload(text="list files in ~/hermes-agent"):
    return {"model": "smrika-hybrid", "messages": [{"role": "user", "content": text}], "tools": TOOLS}


def test_action_turn_routes_to_groq_when_configured(clean_env, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_GROQ)
    monkeypatch.setenv("NVIDIA_API_KEY", FAKE_NVIDIA)
    bridge, calls = _make_bridge()
    for text in ("list files in ~/hermes-agent", "run pytest"):
        resp = bridge.complete(_action_payload(text))
        assert resp["smrika_backend"] == "groq:openai/gpt-oss-120b"
        assert resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "terminal"
    assert calls["cloud"] == ["groq", "groq"]


def test_mid_tool_loop_routes_to_tool_backend(clean_env, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_GROQ)
    bridge, calls = _make_bridge()
    resp = bridge.complete({
        "model": "smrika-hybrid",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ],
        "tools": TOOLS,
    })
    assert resp["smrika_backend"].startswith("groq:")


def test_action_turn_falls_back_to_nvidia_then_ollama(clean_env, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", FAKE_NVIDIA)
    bridge, calls = _make_bridge()
    resp = bridge.complete(_action_payload("run pytest"))
    assert resp["smrika_backend"] == "nvidia:nvidia/nemotron-3.5-lightning-30b-a3b"

    monkeypatch.delenv("NVIDIA_API_KEY")
    bridge, calls = _make_bridge()
    resp = bridge.complete(_action_payload("run pytest"))
    assert resp["smrika_backend"] == "ollama:qwen3.5:2b"
    assert calls["cloud"] == []


def test_groq_failure_falls_back_to_nvidia(clean_env, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_GROQ)
    monkeypatch.setenv("NVIDIA_API_KEY", FAKE_NVIDIA)
    bridge, calls = _make_bridge()

    def flaky(backend, payload, model):
        if backend == "groq":
            raise RuntimeError("groq down")
        calls["cloud"].append(backend)
        return build_chat_completion_response(model=model, content="nvidia ok")

    bridge._cloud_caller = flaky
    resp = bridge.complete(_action_payload())
    assert resp["smrika_backend"].startswith("nvidia:")
    assert resp["smrika_fallback_errors"]


def test_keys_and_backend_read_from_hermes_env_file(clean_env, monkeypatch):
    clean_env.write_text(
        "SMRIKA_API_KEY=smrika-local\n"
        f"export GROQ_API_KEY='{FAKE_GROQ}'\n"
        "GROQ_MODEL=\"openai/gpt-oss-20b\"\n"
    )
    bridge, calls = _make_bridge()
    assert bridge.health()["groq_configured"] is True
    resp = bridge.complete(_action_payload())
    assert resp["smrika_backend"] == "groq:openai/gpt-oss-20b"

    clean_env.write_text(f"NVIDIA_API_KEY={FAKE_NVIDIA}\nSMRIKA_TOOL_BACKEND=ollama\n")
    os.utime(clean_env, (1, 1))  # force a different mtime
    bridge, calls = _make_bridge()
    h = bridge.health()
    assert h["nvidia_configured"] is True and h["groq_configured"] is False
    assert h["tool_backend"] == "ollama"
    assert bridge.complete(_action_payload())["smrika_backend"] == "ollama:qwen3.5:2b"


def test_explicit_smrika_groq_and_nvidia_models(clean_env, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_GROQ)
    monkeypatch.setenv("NVIDIA_API_KEY", FAKE_NVIDIA)
    bridge, calls = _make_bridge()
    msgs = [{"role": "user", "content": "hi"}]
    assert bridge.complete({"model": "smrika-groq", "messages": msgs})["smrika_backend"].startswith("groq:")
    assert bridge.complete({"model": "smrika-nvidia", "messages": msgs})["smrika_backend"].startswith("nvidia:")
    ids = {m["id"] for m in bridge.list_models()["data"]}
    assert {"smrika-groq", "smrika-nvidia"}.issubset(ids)


def _serve(bridge):
    server = create_server(bridge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def _post(port, body):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read().decode(), r.headers


def test_health_reports_backend_booleans_without_leaking_keys(clean_env, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_GROQ)
    monkeypatch.setenv("NVIDIA_API_KEY", FAKE_NVIDIA)
    bridge, _ = _make_bridge()
    server, port = _serve(bridge)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            raw = r.read().decode()
        health = json.loads(raw)
        assert health["groq_configured"] is True
        assert health["nvidia_configured"] is True
        assert health["tool_backend"] == "groq"
        assert FAKE_GROQ not in raw and FAKE_NVIDIA not in raw
    finally:
        server.shutdown()
        server.server_close()


def test_streaming_casual_chat_with_tools_comes_from_smrika_lm(clean_env, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_GROQ)
    bridge, calls = _make_bridge(_FakeSmrikaLM("Streaming from Smrika!"))
    server, port = _serve(bridge)
    try:
        sse, headers = _post(port, {
            "model": "smrika-hybrid", "stream": True,
            "messages": [{"role": "user", "content": "hi"}], "tools": TOOLS,
        })
        assert "Streaming from Smrika!" in sse
        assert "data: [DONE]" in sse
        assert calls["cloud"] == []
    finally:
        server.shutdown()
        server.server_close()


class _FakeUpstream(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    received: list[dict] = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).received.append({"body": body, "auth": self.headers.get("Authorization"), "ua": self.headers.get("User-Agent")})
        chunks = [
            {"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
            {"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_a", "type": "function", "function": {"name": "terminal", "arguments": ""}}]}, "finish_reason": None}]},
            {"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\"command\":\"ls\"}"}}]}, "finish_reason": None}]},
            {"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        ]
        data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        raw = data.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def test_streaming_tool_turn_passes_through_groq_tool_call_deltas(clean_env, monkeypatch):
    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeUpstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    _FakeUpstream.received = []
    monkeypatch.setenv("GROQ_API_KEY", FAKE_GROQ)
    monkeypatch.setenv("GROQ_BASE_URL", f"http://127.0.0.1:{upstream.server_address[1]}/openai/v1")
    bridge = SmrikaBrainBridge(
        BridgeConfig(env_file=os.environ["SMRIKA_ENV_FILE"]),
        smrika_loader=lambda: _FakeSmrikaLM(),
    )
    server, port = _serve(bridge)
    try:
        sse, headers = _post(port, {**_action_payload(), "stream": True})
        assert headers.get("Transfer-Encoding") == "chunked"
        assert sse.count("tool_calls") >= 3
        assert '\\"command\\":\\"ls\\"' in sse
        assert "finish_reason\": \"tool_calls" in sse
        assert sse.rstrip().endswith("data: [DONE]")
        sent = _FakeUpstream.received[-1]
        assert sent["auth"] == f"Bearer {FAKE_GROQ}"
        assert sent["body"]["model"] == "openai/gpt-oss-120b"
        assert sent["body"]["stream"] is True
        assert sent["body"]["tools"] == TOOLS
        # Cloudflare in front of Groq bans urllib default Python-urllib signature.
        assert sent["ua"] == "smrika-brain/1.0"
    finally:
        server.shutdown()
        server.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_default_cloud_models_are_current(clean_env, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_GROQ)
    monkeypatch.setenv("NVIDIA_API_KEY", FAKE_NVIDIA)
    bridge, _ = _make_bridge()
    health = bridge.health()
    assert health["groq_model"] == "openai/gpt-oss-120b"
    assert health["nvidia_model"] == "nvidia/nemotron-3.5-lightning-30b-a3b"
