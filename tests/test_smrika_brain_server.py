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
