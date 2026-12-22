#!/usr/bin/env python3
"""OpenAI-compatible local HTTP bridge connecting Smrika's brain to Hermes Agent.

Endpoints:
  GET  /health               -> bridge status, SmrikaLM availability, Ollama reachability
  GET  /v1/models            -> available Smrika brain modes (smrika-hybrid, smrika-lm, smrika-ollama)
  POST /v1/chat/completions  -> OpenAI-compatible chat completions (streaming + non-streaming)

Modes (selected via the OpenAI model field):
  - smrika-hybrid (default): Uses SmrikaLM (~/BABY/baby/smrika_lm_chat.py) for direct
    conversational turns, and routes tool-calling / tool-result turns (or fallback turns) to
    local Ollama (qwen3.5:2b or gemma3:4b) with 8 GB Mac memory guardrails.
  - smrika-lm: Uses SmrikaLM directly (with optional Ollama fallback if SmrikaLM is
    unavailable or declines).
  - smrika-ollama (or ollama:<model>): Routes directly to local Ollama with Smrika's
    concise persona prompt and 8 GB Mac memory caps (num_ctx=4096, keep_alive="2m").
"""

from __future__ import annotations

import argparse
import dataclasses
import http.server
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable


SMRIKA_SYSTEM_PROMPT = (
    "You are Smrika, Mithilesh's local AI brain running inside Hermes Agent on his Mac. "
    "Be warm, direct, practical, and concise. Match his language (English or Telugu-English / "
    "Tenglish). Never claim you ran a command, checked a file, or sent a message unless a tool "
    "result in this session actually confirms it. When tools are available and a task requires "
    "Mac or coding actions, use the tools cleanly."
)


@dataclasses.dataclass
class BridgeConfig:
    host: str = "127.0.0.1"
    port: int = 8788
    smrika_home: str = dataclasses.field(
        default_factory=lambda: os.path.expanduser(os.environ.get("SMRIKA_HOME", "~/BABY/baby"))
    )
    ollama_url: str = dataclasses.field(
        default_factory=lambda: os.environ.get("SMRIKA_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    )
    ollama_model: str = dataclasses.field(
        default_factory=lambda: os.environ.get("SMRIKA_OLLAMA_MODEL", "qwen3.5:2b")
    )
    ollama_num_ctx: int = dataclasses.field(
        default_factory=lambda: int(os.environ.get("SMRIKA_OLLAMA_NUM_CTX", "4096"))
    )
    ollama_keep_alive: str = dataclasses.field(
        default_factory=lambda: os.environ.get("SMRIKA_OLLAMA_KEEP_ALIVE", "2m")
    )
    idle_unload_sec: int = dataclasses.field(
        default_factory=lambda: int(os.environ.get("SMRIKA_IDLE_UNLOAD_SEC", "600"))
    )
    api_key: str = dataclasses.field(
        default_factory=lambda: os.environ.get("SMRIKA_API_KEY", "")
    )
    request_timeout: int = dataclasses.field(
        default_factory=lambda: int(os.environ.get("SMRIKA_REQUEST_TIMEOUT", "120"))
    )


def extract_text_content(content: Any) -> str:
    """Flatten OpenAI string or multimodal list message content into plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return ""


def messages_to_smrika_turn(messages: list[dict[str, Any]]) -> tuple[str, list[tuple[str, str]]]:
    """Convert OpenAI chat messages into (latest_user_text, smrika_history).

    SmrikaLM.reply(text, history) expects history as a sequence of
    (speaker, text) pairs where speaker starts with "Smrika" for assistant turns.
    """
    convo: list[tuple[str, str]] = []
    for msg in messages:
        role = str(msg.get("role", "")).lower()
        if role not in ("user", "assistant"):
            continue
        text = extract_text_content(msg.get("content"))
        if not text:
            continue
        speaker = "Smrika" if role == "assistant" else "Mithilesh"
        convo.append((speaker, text))

    if not convo:
        return "", []

    last_user_idx = -1
    for i in range(len(convo) - 1, -1, -1):
        if convo[i][0] == "Mithilesh":
            last_user_idx = i
            break

    if last_user_idx == -1:
        return convo[-1][1], convo[:-1][-6:]

    return convo[last_user_idx][1], convo[:last_user_idx][-6:]


def needs_tool_capable_backend(payload: dict[str, Any]) -> bool:
    """Return True when the OpenAI request requires tool-calling or structured output."""
    if payload.get("tools") or payload.get("functions"):
        return True
    if payload.get("response_format"):
        return True
    for msg in payload.get("messages") or []:
        role = str(msg.get("role", "")).lower()
        if role == "tool" or msg.get("tool_calls"):
            return True
    return False


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def build_chat_completion_response(
    *,
    model: str,
    content: str,
    prompt_text: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
    backend_info: str = "",
) -> dict[str, Any]:
    """Construct an OpenAI-compatible chat.completion JSON payload."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"

    prompt_tokens = _estimate_tokens(prompt_text)
    completion_tokens = _estimate_tokens(content)
    resp: dict[str, Any] = {
        "id": f"chatcmpl-smrika-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    if backend_info:
        resp["smrika_backend"] = backend_info
    return resp


def completion_to_sse_chunks(completion: dict[str, Any]) -> list[bytes]:
    """Convert a standard completion dict into OpenAI SSE data frames."""
    choice = completion["choices"][0]
    msg = choice["message"]
    cid = completion["id"]
    created = completion["created"]
    model = completion["model"]
    finish_reason = choice.get("finish_reason", "stop")

    frames: list[dict[str, Any]] = [
        {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
    ]

    content = msg.get("content") or ""
    if content:
        frames.append(
            {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
            }
        )

    tool_calls = msg.get("tool_calls")
    if tool_calls:
        delta_calls = []
        for idx, tc in enumerate(tool_calls):
            delta_calls.append(
                {
                    "index": idx,
                    "id": tc.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                    "type": tc.get("type", "function"),
                    "function": tc.get("function", {}),
                }
            )
        frames.append(
            {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"tool_calls": delta_calls}, "finish_reason": None}],
            }
        )

    frames.append(
        {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
    )

    encoded = [f"data: {json.dumps(f)}\n\n".encode("utf-8") for f in frames]
    encoded.append(b"data: [DONE]\n\n")
    return encoded


class SmrikaBrainBridge:
    """Thread-safe coordinator between SmrikaLM and local Ollama."""

    def __init__(
        self,
        config: BridgeConfig | None = None,
        *,
        smrika_loader: Callable[[], Any] | None = None,
        ollama_caller: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
    ) -> None:
        self.config = config or BridgeConfig()
        self._smrika_loader = smrika_loader
        self._ollama_caller = ollama_caller
        self._lock = threading.Lock()
        self._smrika_model: Any | None = None
        self._smrika_error: str | None = None
        self._last_smrika_use: float = 0.0

    def smrika_files_present(self) -> bool:
        home = Path(self.config.smrika_home)
        return (home / "smrika_lm_chat.py").is_file() and (home / "smrika_lm" / "best.pt").is_file()

    def _load_smrika_locked(self) -> Any | None:
        if self._smrika_model is not None:
            return self._smrika_model
        if self._smrika_loader is not None:
            self._smrika_model = self._smrika_loader()
            return self._smrika_model
        if not self.smrika_files_present():
            self._smrika_error = f"SmrikaLM files not found under {self.config.smrika_home}"
            return None
        home = str(Path(self.config.smrika_home).resolve())
        if home not in sys.path:
            sys.path.insert(0, home)
        try:
            import smrika_lm_chat  # type: ignore[import-not-found]

            self._smrika_model = smrika_lm_chat.SmrikaLM(path=os.path.join(home, "smrika_lm"))
            self._smrika_error = None
            return self._smrika_model
        except Exception as exc:
            self._smrika_error = f"{type(exc).__name__}: {exc}"
            return None

    def unload_if_idle(self, now: float | None = None) -> bool:
        """Release SmrikaLM weights and Apple MPS cache after idle timeout."""
        if self.config.idle_unload_sec <= 0:
            return False
        ts = time.monotonic() if now is None else now
        with self._lock:
            if self._smrika_model is None:
                return False
            if ts - self._last_smrika_use < self.config.idle_unload_sec:
                return False
            self._smrika_model = None
            try:
                import gc

                gc.collect()
                import torch  # type: ignore[import-not-found]

                if hasattr(torch, "mps") and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except Exception:
                pass
            return True

    def _call_smrika_lm(self, text: str, history: list[tuple[str, str]]) -> tuple[str | None, str]:
        with self._lock:
            model = self._load_smrika_locked()
            if model is None:
                return None, self._smrika_error or "smrika_lm unavailable"
            self._last_smrika_use = time.monotonic()
            reply = model.reply(text, history=history)
            how = str(getattr(model, "last_how", "") or "smrika_lm")
            return reply, how

    def _call_ollama(self, payload: dict[str, Any], target_model: str) -> dict[str, Any]:
        if self._ollama_caller is not None:
            return self._ollama_caller(payload, target_model)

        messages = list(payload.get("messages") or [])
        has_system = any(str(m.get("role", "")).lower() == "system" for m in messages)
        if not has_system:
            messages.insert(0, {"role": "system", "content": SMRIKA_SYSTEM_PROMPT})

        body: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.config.ollama_keep_alive,
            "options": {
                "num_ctx": self.config.ollama_num_ctx,
            },
        }
        for passthrough in ("tools", "tool_choice", "temperature", "top_p", "max_tokens", "stop", "response_format"):
            if passthrough in payload and payload[passthrough] is not None:
                body[passthrough] = payload[passthrough]

        url = f"{self.config.ollama_url}/v1/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.request_timeout) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        data["smrika_backend"] = f"ollama:{target_model}"
        return data

    def check_ollama_models(self) -> list[str]:
        try:
            req = urllib.request.Request(f"{self.config.ollama_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        except Exception:
            return []

    def list_models(self) -> dict[str, Any]:
        now = int(time.time())
        models = [
            {"id": "smrika-hybrid", "object": "model", "created": now, "owned_by": "smrika"},
            {"id": "smrika-lm", "object": "model", "created": now, "owned_by": "smrika"},
            {"id": "smrika-ollama", "object": "model", "created": now, "owned_by": "smrika"},
        ]
        for name in self.check_ollama_models():
            models.append({"id": f"ollama:{name}", "object": "model", "created": now, "owned_by": "ollama"})
        return {"object": "list", "data": models}

    def health(self) -> dict[str, Any]:
        ollama_models = self.check_ollama_models()
        return {
            "status": "ok",
            "smrika_home": self.config.smrika_home,
            "smrika_files_present": self.smrika_files_present(),
            "smrika_loaded": self._smrika_model is not None,
            "smrika_error": self._smrika_error,
            "ollama_url": self.config.ollama_url,
            "ollama_model": self.config.ollama_model,
            "ollama_reachable": bool(ollama_models),
            "ollama_models": ollama_models,
            "ollama_num_ctx": self.config.ollama_num_ctx,
            "ollama_keep_alive": self.config.ollama_keep_alive,
        }

    def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        requested_model = str(payload.get("model") or "smrika-hybrid").strip()
        messages = list(payload.get("messages") or [])
        user_text, history = messages_to_smrika_turn(messages)

        if requested_model == "smrika-ollama" or requested_model.startswith("ollama:"):
            target = (
                requested_model.split(":", 1)[1]
                if requested_model.startswith("ollama:")
                else self.config.ollama_model
            )
            return self._call_ollama(payload, target)

        use_tools = needs_tool_capable_backend(payload)
        if requested_model == "smrika-hybrid" and use_tools:
            return self._call_ollama(payload, self.config.ollama_model)

        reply, how = self._call_smrika_lm(user_text, history)
        if reply:
            return build_chat_completion_response(
                model=requested_model,
                content=reply,
                prompt_text=user_text,
                backend_info=f"smrika_lm:{how}",
            )

        try:
            return self._call_ollama(payload, self.config.ollama_model)
        except Exception as exc:
            fallback_msg = (
                f"Smrika brain could not reach SmrikaLM ({how}) or Ollama "
                f"({self.config.ollama_url}: {type(exc).__name__}: {exc}). "
                "Start Ollama ('ollama serve') or set SMRIKA_HOME to your ~/BABY/baby folder."
            )
            return build_chat_completion_response(
                model=requested_model,
                content=fallback_msg,
                prompt_text=user_text,
                backend_info="smrika_fallback_error",
            )


def _make_handler(bridge: SmrikaBrainBridge) -> type[http.server.BaseHTTPRequestHandler]:
    class SmrikaHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            if os.environ.get("SMRIKA_BRIDGE_DEBUG") == "1":
                sys.stderr.write(f"[smrika-brain] {fmt % args}\n")

        def _authorized(self) -> bool:
            expected = bridge.config.api_key.strip()
            if not expected or expected == "smrika-local":
                return True
            auth = self.headers.get("Authorization", "")
            return auth == f"Bearer {expected}"

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in ("/", "/health"):
                self._send_json(200, bridge.health())
                return
            if path in ("/v1/models", "/models"):
                if not self._authorized():
                    self._send_json(401, {"error": {"message": "Unauthorized"}})
                    return
                self._send_json(200, bridge.list_models())
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"Not found: {path}"}})
                return
            if not self._authorized():
                self._send_json(401, {"error": {"message": "Unauthorized"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            try:
                completion = bridge.complete(payload)
            except urllib.error.URLError as exc:
                self._send_json(502, {"error": {"message": f"Upstream Ollama error: {exc}"}})
                return
            except Exception as exc:
                self._send_json(500, {"error": {"message": f"Smrika brain error: {exc}"}})
                return

            if payload.get("stream"):
                chunks = completion_to_sse_chunks(completion)
                body = b"".join(chunks)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self._send_json(200, completion)

    return SmrikaHandler


def create_server(bridge: SmrikaBrainBridge) -> http.server.ThreadingHTTPServer:
    handler = _make_handler(bridge)
    server = http.server.ThreadingHTTPServer((bridge.config.host, bridge.config.port), handler)
    server.daemon_threads = True
    return server


def _start_idle_reaper(bridge: SmrikaBrainBridge, stop_event: threading.Event) -> threading.Thread:
    def _loop() -> None:
        while not stop_event.wait(60):
            bridge.unload_if_idle()

    t = threading.Thread(target=_loop, daemon=True, name="smrika-idle-reaper")
    t.start()
    return t


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local Smrika Brain OpenAI-compatible bridge.")
    parser.add_argument("--host", default=os.environ.get("SMRIKA_BRIDGE_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SMRIKA_BRIDGE_PORT", "8788")))
    parser.add_argument("--smrika-home", default=os.path.expanduser(os.environ.get("SMRIKA_HOME", "~/BABY/baby")))
    parser.add_argument("--ollama-url", default=os.environ.get("SMRIKA_OLLAMA_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--ollama-model", default=os.environ.get("SMRIKA_OLLAMA_MODEL", "qwen3.5:2b"))
    parser.add_argument("--num-ctx", type=int, default=int(os.environ.get("SMRIKA_OLLAMA_NUM_CTX", "4096")))
    parser.add_argument("--keep-alive", default=os.environ.get("SMRIKA_OLLAMA_KEEP_ALIVE", "2m"))
    parser.add_argument("--idle-unload-sec", type=int, default=int(os.environ.get("SMRIKA_IDLE_UNLOAD_SEC", "600")))
    args = parser.parse_args(argv)

    try:
        os.nice(5)
    except OSError:
        pass

    cfg = BridgeConfig(
        host=args.host,
        port=args.port,
        smrika_home=args.smrika_home,
        ollama_url=args.ollama_url.rstrip("/"),
        ollama_model=args.ollama_model,
        ollama_num_ctx=args.num_ctx,
        ollama_keep_alive=args.keep_alive,
        idle_unload_sec=args.idle_unload_sec,
    )
    bridge = SmrikaBrainBridge(cfg)
    stop_event = threading.Event()
    _start_idle_reaper(bridge, stop_event)
    server = create_server(bridge)
    print(
        f"[smrika-brain] Listening on http://{cfg.host}:{cfg.port}/v1 "
        f"(smrika_home={cfg.smrika_home}, ollama={cfg.ollama_model}, num_ctx={cfg.ollama_num_ctx})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
