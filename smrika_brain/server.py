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
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator


SMRIKA_SYSTEM_PROMPT = (
    "You are Smrika, Mithilesh's local AI brain running inside Hermes Agent on his Mac. "
    "Be warm, direct, practical, and concise. Match his language (English or Telugu-English / "
    "Tenglish). Never claim you ran a command, checked a file, or sent a message unless a tool "
    "result in this session actually confirms it. When tools are available and a task requires "
    "Mac or coding actions, use the tools cleanly."
)



# Default cloud models. The previous defaults (llama-3.3-70b-versatile on Groq,
# meta/llama-3.3-70b-instruct on NVIDIA NIM) were retired by the providers.
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
# Groq sits behind Cloudflare, which rejects urllib's default User-Agent
# ("Python-urllib/x.y") with HTTP 403 / Cloudflare error 1010.
BRIDGE_USER_AGENT = "smrika-brain/1.0"

# Keys that may be read from ~/.hermes/.env (process env always wins).
ENV_FILE_KEYS = (
    "GROQ_API_KEY",
    "GROQ_BASE_URL",
    "GROQ_MODEL",
    "NVIDIA_API_KEY",
    "NVIDIA_BASE_URL",
    "NVIDIA_MODEL",
    "SMRIKA_TOOL_BACKEND",
    "SMRIKA_OLLAMA_THINK",
    "SMRIKA_CASUAL_MAX_CHARS",
    "SMRIKA_CASUAL_MAX_WORDS",
)


def default_env_file() -> str:
    explicit = os.environ.get("SMRIKA_ENV_FILE")
    if explicit:
        return os.path.expanduser(explicit)
    hermes_home = os.environ.get("HERMES_HOME")
    if hermes_home:
        return os.path.join(os.path.expanduser(hermes_home), ".env")
    return os.path.expanduser("~/.hermes/.env")


def read_env_file(path: str) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from a dotenv file (never logs values)."""
    values: dict[str, str] = {}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return values
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].strip()
        if key:
            values[key] = value
    return values


class Settings:
    """Merged view of process env + ~/.hermes/.env, re-read when the file changes."""

    def __init__(self, env_file: str | None = None) -> None:
        self.env_file = env_file or default_env_file()
        self._lock = threading.Lock()
        self._mtime: float | None = None
        self._file_values: dict[str, str] = {}

    def _refresh(self) -> None:
        try:
            mtime = os.path.getmtime(self.env_file)
        except OSError:
            mtime = None
        if mtime != self._mtime:
            self._file_values = read_env_file(self.env_file) if mtime is not None else {}
            self._mtime = mtime

    def get(self, key: str, default: str = "") -> str:
        env_val = os.environ.get(key)
        if env_val is not None and env_val.strip():
            return env_val.strip()
        if key in ENV_FILE_KEYS:
            with self._lock:
                self._refresh()
                file_val = self._file_values.get(key, "")
            if file_val.strip():
                return file_val.strip()
        return default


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
    env_file: str = dataclasses.field(default_factory=default_env_file)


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


# ---------------------------------------------------------------------------
# Routing: casual chat -> SmrikaLM, action / tool-loop turns -> tool backend
# ---------------------------------------------------------------------------

ACTION_VERBS = (
    "run", "read", "write", "search", "browse", "create", "edit", "delete", "install",
    "check", "find", "list", "open", "email", "schedule", "cron", "profile", "fix",
    "build", "test", "debug", "fetch", "download",
    # common inflections / close synonyms
    "running", "execute", "reading", "writing", "save", "rename", "move", "remove",
    "kill", "restart", "start", "stop", "launch", "deploy", "commit", "push", "pull",
    "clone", "grep", "show", "send", "upload", "update", "upgrade", "make", "generate",
    "compile", "setup", "configure", "uninstall", "inspect", "summarize", "summarise",
    "analyze", "analyse",
)
_ACTION_RE = re.compile(r"\b(?:" + "|".join(sorted(set(ACTION_VERBS))) + r")\b", re.IGNORECASE)
_URL_RE = re.compile(
    r"(https?://|www\.|\b[a-z0-9-]+\.(?:com|in|org|net|io|ai|dev|app)\b)", re.IGNORECASE
)
_PATH_RE = re.compile(
    r"(^|\s)(~|\.{1,2})?/[^\s]*"
    r"|(^|\s)~/?\w"
    r"|\b[\w-]+\.(?:py|js|ts|tsx|jsx|md|txt|json|ya?ml|toml|sh|csv|log|pdf|html|css|env|lock|cfg|ini|sql|png|jpe?g|gif|zip|tar|gz)\b",
    re.IGNORECASE,
)
_COMMAND_RE = re.compile(
    r"```|`[^`]+`"
    r"|(^|\s)\$\s"
    r"|\b(?:sudo|pip3?|npm|npx|pnpm|yarn|brew|git|curl|wget|pytest|python3?|uv|ls|cd|cat|mkdir|rm|mv|cp|chmod|docker|ollama|hermes|launchctl|killall)\b"
    r"|--[a-z][\w-]+",
    re.IGNORECASE,
)
_ACTION_PHRASE_RE = re.compile(
    r"\b(?:terminal|shell|command|script|folder|directory|repo|repository|file|files)\b",
    re.IGNORECASE,
)


def is_casual_message(text: str, *, max_chars: int = 160, max_words: int = 24) -> bool:
    """True when a user message is short/casual chat that needs no tools or actions."""
    t = (text or "").strip()
    if not t:
        return False
    if len(t) > max_chars or len(t.split()) > max_words:
        return False
    if len(t.splitlines()) > 2:
        return False
    if _URL_RE.search(t) or _PATH_RE.search(t) or _COMMAND_RE.search(t):
        return False
    if _ACTION_RE.search(t) or _ACTION_PHRASE_RE.search(t):
        return False
    return True


def in_tool_loop(messages: list[dict[str, Any]]) -> bool:
    """True when the current turn is mid tool-loop: after the latest user message there is
    a tool result or an assistant tool_calls message."""
    last_user = -1
    for i, msg in enumerate(messages):
        if str(msg.get("role", "")).lower() == "user":
            last_user = i
    tail = messages[last_user + 1:] if last_user >= 0 else messages
    for msg in tail:
        role = str(msg.get("role", "")).lower()
        if role == "tool" or msg.get("tool_calls"):
            return True
    return False


def latest_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if str(msg.get("role", "")).lower() == "user":
            return extract_text_content(msg.get("content"))
    return ""


def needs_tool_capable_backend(
    payload: dict[str, Any], *, max_chars: int = 160, max_words: int = 24
) -> bool:
    """Return True when the request should go to the tool-capable backend.

    Hermes attaches its tool schemas to every request, so merely having ``tools`` is not
    enough: mid tool-loop turns and action-like user messages need tools; short casual
    chat goes to SmrikaLM even when tools are attached.
    """
    messages = list(payload.get("messages") or [])
    if in_tool_loop(messages):
        return True
    if payload.get("response_format"):
        return True
    has_tools = bool(payload.get("tools") or payload.get("functions"))
    if not has_tools:
        # Without tool schemas attached, tool/tool_calls anywhere in history counts.
        for msg in messages:
            if str(msg.get("role", "")).lower() == "tool" or msg.get("tool_calls"):
                return True
        return False
    return not is_casual_message(
        latest_user_text(messages), max_chars=max_chars, max_words=max_words
    )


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


class UpstreamError(RuntimeError):
    """Upstream backend failure; its message never contains credentials."""


def _describe_http_error(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        detail = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
            parsed = json.loads(body)
            err = parsed.get("error", parsed) if isinstance(parsed, dict) else parsed
            detail = err.get("message", "") if isinstance(err, dict) else str(err)
        except Exception:
            detail = ""
        return f"HTTP {exc.code}" + (f": {detail[:300]}" if detail else "")
    return f"{type(exc).__name__}: {exc}"


def iter_sse_events(resp: Any) -> Iterator[bytes]:
    """Yield raw SSE event blocks (terminated by a blank line) from an upstream stream."""
    buf: list[bytes] = []
    for raw_line in resp:
        line = raw_line if isinstance(raw_line, bytes) else str(raw_line).encode("utf-8")
        if line.strip() == b"":
            if buf:
                yield b"".join(buf) + b"\n"
                buf = []
            continue
        buf.append(line if line.endswith(b"\n") else line + b"\n")
    if buf:
        yield b"".join(buf) + b"\n"


def sse_event_data(event: bytes) -> str | None:
    datas = []
    for line in event.decode("utf-8", errors="replace").splitlines():
        if line.startswith("data:"):
            datas.append(line[5:].lstrip())
    return "\n".join(datas) if datas else None


class SmrikaBrainBridge:
    """Thread-safe coordinator between SmrikaLM, cloud tool backends, and local Ollama."""

    def __init__(
        self,
        config: BridgeConfig | None = None,
        *,
        smrika_loader: Callable[[], Any] | None = None,
        ollama_caller: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
        cloud_caller: Callable[[str, dict[str, Any], str], dict[str, Any]] | None = None,
    ) -> None:
        self.config = config or BridgeConfig()
        self.settings = Settings(self.config.env_file)
        self._smrika_loader = smrika_loader
        self._ollama_caller = ollama_caller
        self._cloud_caller = cloud_caller
        self._last_tool_backend: str | None = None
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

    # -- Tool backends ------------------------------------------------------
    def groq_key(self) -> str:
        return self.settings.get("GROQ_API_KEY")

    def nvidia_key(self) -> str:
        return self.settings.get("NVIDIA_API_KEY")

    def tool_backend_preference(self) -> str:
        pref = self.settings.get("SMRIKA_TOOL_BACKEND", "auto").lower()
        return pref if pref in ("auto", "groq", "nvidia", "ollama") else "auto"

    def tool_backend_chain(self, force: str | None = None) -> list[str]:
        """Ordered tool backends to try: Groq -> NVIDIA -> Ollama (configurable).

        ``force`` ("groq" / "nvidia") puts that provider first when it is configured.
        Cloud providers without a key are skipped; Ollama is always the last resort.
        """
        available = {"groq": bool(self.groq_key()), "nvidia": bool(self.nvidia_key())}
        pref = force or self.tool_backend_preference()
        if pref == "ollama":
            return ["ollama"]
        if pref == "nvidia":
            order = ["nvidia", "groq", "ollama"]
        else:
            order = ["groq", "nvidia", "ollama"]
        return [b for b in order if b == "ollama" or available[b]]

    def active_tool_backend(self) -> str:
        chain = self.tool_backend_chain()
        return chain[0] if chain else "ollama"

    def _cloud_settings(self, backend: str) -> tuple[str, str, str]:
        """Return (base_url, api_key, model) for a cloud backend."""
        if backend == "groq":
            return (
                self.settings.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/"),
                self.groq_key(),
                self.settings.get("GROQ_MODEL", DEFAULT_GROQ_MODEL),
            )
        return (
            self.settings.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/"),
            self.nvidia_key(),
            self.settings.get("NVIDIA_MODEL", DEFAULT_NVIDIA_MODEL),
        )

    @staticmethod
    def _prepare_messages(payload: dict[str, Any]) -> list[dict[str, Any]]:
        messages = [dict(m) for m in (payload.get("messages") or []) if isinstance(m, dict)]
        has_system = any(str(m.get("role", "")).lower() == "system" for m in messages)
        if not has_system:
            messages.insert(0, {"role": "system", "content": SMRIKA_SYSTEM_PROMPT})
        for m in messages:
            if m.get("content") is None and str(m.get("role", "")).lower() == "assistant":
                m["content"] = ""
        return messages

    def _build_upstream_body(
        self, payload: dict[str, Any], model: str, *, stream: bool, backend: str
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": self._prepare_messages(payload),
            "stream": stream,
        }
        for passthrough in (
            "tools", "tool_choice", "temperature", "top_p", "max_tokens", "stop",
            "response_format", "parallel_tool_calls", "seed",
        ):
            if payload.get(passthrough) is not None:
                body[passthrough] = payload[passthrough]
        if payload.get("max_completion_tokens") is not None and "max_tokens" not in body:
            body["max_tokens"] = payload["max_completion_tokens"]
        if not body.get("tools"):
            body.pop("tools", None)
            body.pop("tool_choice", None)
            body.pop("parallel_tool_calls", None)
        if backend == "ollama":
            body["keep_alive"] = self.config.ollama_keep_alive
            body["options"] = {"num_ctx": self.config.ollama_num_ctx}
            # Disable hidden reasoning tokens on thinking models (qwen3.5) so the
            # local fallback stays snappy.
            think = self.settings.get("SMRIKA_OLLAMA_THINK", "false").lower() in (
                "1", "true", "yes", "on",
            )
            body["think"] = think
            body["reasoning_effort"] = "medium" if think else "none"
        return body

    def _open_upstream(
        self, backend: str, payload: dict[str, Any], target_model: str | None, *, stream: bool
    ) -> tuple[Any, str]:
        if backend == "ollama":
            model = target_model or self.config.ollama_model
            url = f"{self.config.ollama_url}/v1/chat/completions"
            headers = {"Content-Type": "application/json", "User-Agent": BRIDGE_USER_AGENT}
            label = f"ollama:{model}"
        else:
            base, key, model = self._cloud_settings(backend)
            if not key:
                raise UpstreamError(f"{backend} is not configured")
            url = f"{base}/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
                "User-Agent": BRIDGE_USER_AGENT,
            }
            label = f"{backend}:{model}"
        if stream:
            headers["Accept"] = "text/event-stream"
        body = self._build_upstream_body(payload, model, stream=stream, backend=backend)

        def _send(b: dict[str, Any]) -> Any:
            req = urllib.request.Request(
                url, data=json.dumps(b).encode("utf-8"), headers=headers, method="POST"
            )
            return urllib.request.urlopen(req, timeout=self.config.request_timeout)

        try:
            return _send(body), label
        except urllib.error.HTTPError as exc:
            desc = _describe_http_error(exc)
            # Some builds reject unknown fields such as "think"; retry without them.
            if backend == "ollama" and exc.code == 400 and "think" in body:
                body.pop("think", None)
                body.pop("reasoning_effort", None)
                try:
                    return _send(body), label
                except Exception as exc2:
                    raise UpstreamError(f"{label} failed ({_describe_http_error(exc2)})") from None
            raise UpstreamError(f"{label} failed ({desc})") from None
        except Exception as exc:
            raise UpstreamError(f"{label} failed ({_describe_http_error(exc)})") from None

    def _call_backend(
        self, backend: str, payload: dict[str, Any], target_model: str | None = None
    ) -> dict[str, Any]:
        if backend == "ollama" and self._ollama_caller is not None:
            data = self._ollama_caller(payload, target_model or self.config.ollama_model)
            data.setdefault("smrika_backend", f"ollama:{target_model or self.config.ollama_model}")
            return data
        if backend in ("groq", "nvidia") and self._cloud_caller is not None:
            _, _, model = self._cloud_settings(backend)
            data = self._cloud_caller(backend, payload, model)
            data.setdefault("smrika_backend", f"{backend}:{model}")
            return data
        resp, label = self._open_upstream(backend, payload, target_model, stream=False)
        with resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict) or not data.get("choices"):
            raise UpstreamError(f"{label} returned no choices")
        data["smrika_backend"] = label
        return data

    def _call_ollama(self, payload: dict[str, Any], target_model: str) -> dict[str, Any]:
        return self._call_backend("ollama", payload, target_model)

    def call_tool_backend(
        self, payload: dict[str, Any], *, force: str | None = None
    ) -> dict[str, Any]:
        """Try tool backends in priority order, falling back on failure."""
        errors: list[str] = []
        for backend in self.tool_backend_chain(force):
            try:
                data = self._call_backend(backend, payload)
                self._last_tool_backend = data.get("smrika_backend")
                if errors:
                    data["smrika_fallback_errors"] = errors
                    sys.stderr.write(
                        f"[smrika-brain] tool backend fallback -> {backend}: " + "; ".join(errors) + "\n"
                    )
                    sys.stderr.flush()
                return data
            except Exception as exc:
                errors.append(
                    str(exc) if isinstance(exc, UpstreamError)
                    else f"{backend}: {type(exc).__name__}: {exc}"
                )
        raise UpstreamError("; ".join(errors) or "no tool backend available")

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
            {"id": "smrika-groq", "object": "model", "created": now, "owned_by": "groq"},
            {"id": "smrika-nvidia", "object": "model", "created": now, "owned_by": "nvidia"},
        ]
        for name in self.check_ollama_models():
            models.append({"id": f"ollama:{name}", "object": "model", "created": now, "owned_by": "ollama"})
        return {"object": "list", "data": models}

    def health(self) -> dict[str, Any]:
        ollama_models = self.check_ollama_models()
        _, _, groq_model = self._cloud_settings("groq")
        _, _, nvidia_model = self._cloud_settings("nvidia")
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
            "tool_backend": self.active_tool_backend(),
            "tool_backend_preference": self.tool_backend_preference(),
            "tool_backend_chain": self.tool_backend_chain(),
            "last_tool_backend": self._last_tool_backend,
            "groq_configured": bool(self.groq_key()),
            "nvidia_configured": bool(self.nvidia_key()),
            "groq_model": groq_model,
            "nvidia_model": nvidia_model,
        }

    def _limits(self) -> tuple[int, int]:
        try:
            max_chars = int(self.settings.get("SMRIKA_CASUAL_MAX_CHARS", "160"))
        except ValueError:
            max_chars = 160
        try:
            max_words = int(self.settings.get("SMRIKA_CASUAL_MAX_WORDS", "24"))
        except ValueError:
            max_words = 24
        return max_chars, max_words

    def route_for(self, payload: dict[str, Any]) -> str:
        """Return the route kind: 'ollama-direct', 'groq', 'nvidia', 'tools', or 'smrika'."""
        requested_model = str(payload.get("model") or "smrika-hybrid").strip()
        if requested_model == "smrika-ollama" or requested_model.startswith("ollama:"):
            return "ollama-direct"
        if requested_model in ("smrika-groq", "smrika-nvidia"):
            return requested_model.split("-", 1)[1]
        max_chars, max_words = self._limits()
        if requested_model == "smrika-hybrid" and needs_tool_capable_backend(
            payload, max_chars=max_chars, max_words=max_words
        ):
            return "tools"
        return "smrika"

    def _smrika_or_fallback(
        self, payload: dict[str, Any], requested_model: str, *, allow_fallback: bool = True
    ) -> dict[str, Any]:
        messages = list(payload.get("messages") or [])
        user_text, history = messages_to_smrika_turn(messages)
        how = "smrika_lm"
        try:
            reply, how = self._call_smrika_lm(user_text, history)
        except Exception as exc:
            reply, how = None, f"{type(exc).__name__}: {exc}"
        if reply:
            return build_chat_completion_response(
                model=requested_model,
                content=reply,
                prompt_text=user_text,
                backend_info=f"smrika_lm:{how}",
            )
        if allow_fallback:
            try:
                return self.call_tool_backend(payload)
            except Exception as exc:
                detail = str(exc)
        else:
            detail = "tool backends unavailable"
        fallback_msg = (
            f"Smrika brain could not reach SmrikaLM ({how}) or any tool backend ({detail}). "
            "Start Ollama ('ollama serve'), add GROQ_API_KEY / NVIDIA_API_KEY with "
            "scripts/set-smrika-keys.sh, or set SMRIKA_HOME to your ~/BABY/baby folder."
        )
        return build_chat_completion_response(
            model=requested_model,
            content=fallback_msg,
            prompt_text=user_text,
            backend_info="smrika_fallback_error",
        )

    def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        requested_model = str(payload.get("model") or "smrika-hybrid").strip()
        route = self.route_for(payload)

        if route == "ollama-direct":
            target = (
                requested_model.split(":", 1)[1]
                if requested_model.startswith("ollama:")
                else self.config.ollama_model
            )
            return self._call_ollama(payload, target)

        if route in ("groq", "nvidia"):
            return self.call_tool_backend(payload, force=route)

        if route == "tools":
            try:
                return self.call_tool_backend(payload)
            except Exception:
                # Last resort: answer with SmrikaLM rather than failing the turn.
                return self._smrika_or_fallback(payload, requested_model, allow_fallback=False)

        return self._smrika_or_fallback(payload, requested_model)

    # -- Streaming ----------------------------------------------------------
    def _stream_backend(
        self, backend: str, payload: dict[str, Any], target_model: str | None = None
    ) -> Iterator[bytes]:
        """Yield SSE event blocks from a backend, preserving tool call deltas."""
        injected = (backend == "ollama" and self._ollama_caller is not None) or (
            backend in ("groq", "nvidia") and self._cloud_caller is not None
        )
        if injected:
            data = self._call_backend(backend, payload, target_model)
            self._last_tool_backend = data.get("smrika_backend")
            yield from completion_to_sse_chunks(data)
            return
        resp, label = self._open_upstream(backend, payload, target_model, stream=True)
        with resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" not in ctype:
                data = json.loads(resp.read().decode("utf-8"))
                if not isinstance(data, dict) or not data.get("choices"):
                    raise UpstreamError(f"{label} returned no choices")
                data["smrika_backend"] = label
                self._last_tool_backend = label
                yield from completion_to_sse_chunks(data)
                return
            events = iter_sse_events(resp)
            first = next(events, None)
            if first is None:
                raise UpstreamError(f"{label} returned an empty stream")
            self._last_tool_backend = label
            saw_done = False
            for event in [first, *events]:
                data_str = sse_event_data(event)
                if data_str is not None and data_str.strip() == "[DONE]":
                    saw_done = True
                    break
                yield event
            yield b"data: [DONE]\n\n"
            del saw_done

    def _stream_tool_backend(
        self, payload: dict[str, Any], *, force: str | None = None
    ) -> Iterator[bytes]:
        errors: list[str] = []
        for backend in self.tool_backend_chain(force):
            try:
                gen = self._stream_backend(backend, payload)
                first = next(gen)
            except StopIteration:
                errors.append(f"{backend}: empty stream")
                continue
            except Exception as exc:
                errors.append(
                    str(exc) if isinstance(exc, UpstreamError)
                    else f"{backend}: {type(exc).__name__}: {exc}"
                )
                continue

            def _chain(first: bytes = first, gen: Iterator[bytes] = gen) -> Iterator[bytes]:
                yield first
                yield from gen

            if errors:
                sys.stderr.write(
                    f"[smrika-brain] tool backend fallback -> {backend}: " + "; ".join(errors) + "\n"
                )
                sys.stderr.flush()
            return _chain()
        raise UpstreamError("; ".join(errors) or "no tool backend available")

    def stream(self, payload: dict[str, Any]) -> Iterator[bytes]:
        """Return an iterator of SSE byte blocks.

        Upstream connections are opened eagerly so a failing backend can fall back to the
        next one before any bytes are sent to the client.
        """
        requested_model = str(payload.get("model") or "smrika-hybrid").strip()
        route = self.route_for(payload)

        if route == "ollama-direct":
            target = (
                requested_model.split(":", 1)[1]
                if requested_model.startswith("ollama:")
                else self.config.ollama_model
            )
            return self._stream_backend("ollama", payload, target)

        if route in ("groq", "nvidia"):
            return self._stream_tool_backend(payload, force=route)

        if route == "tools":
            try:
                return self._stream_tool_backend(payload)
            except Exception:
                completion = self._smrika_or_fallback(
                    payload, requested_model, allow_fallback=False
                )
                return iter(completion_to_sse_chunks(completion))

        completion = self._smrika_or_fallback(payload, requested_model)
        backend = str(completion.get("smrika_backend", ""))
        if backend and not backend.startswith(("smrika_lm", "smrika_fallback")):
            # SmrikaLM declined and a tool backend answered; re-stream from that backend
            # so tool call deltas arrive natively.
            try:
                return self._stream_tool_backend(payload)
            except Exception:
                pass
        return iter(completion_to_sse_chunks(completion))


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

        def _write_chunk(self, data: bytes) -> None:
            if not data:
                return
            self.wfile.write(f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n")
            self.wfile.flush()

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

            if payload.get("stream"):
                try:
                    events = bridge.stream(payload)
                except Exception as exc:
                    self._send_json(502, {"error": {"message": f"Smrika brain upstream error: {exc}"}}) 
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    for event in events:
                        self._write_chunk(event)
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as exc:
                    err = {"error": {"message": f"Smrika brain stream error: {type(exc).__name__}"}}
                    try:
                        self._write_chunk(f"data: {json.dumps(err)}\n\n".encode("utf-8"))
                        self._write_chunk(b"data: [DONE]\n\n")
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except Exception:
                        pass
                return

            try:
                completion = bridge.complete(payload)
            except urllib.error.URLError as exc:
                self._send_json(502, {"error": {"message": f"Upstream error: {exc}"}}) 
                return
            except Exception as exc:
                self._send_json(
                    502 if isinstance(exc, UpstreamError) else 500,
                    {"error": {"message": f"Smrika brain error: {exc}"}},
                )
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
        f"(smrika_home={cfg.smrika_home}, ollama={cfg.ollama_model}, num_ctx={cfg.ollama_num_ctx}, "
        f"tool_backend={bridge.active_tool_backend()})",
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
