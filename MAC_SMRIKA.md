# Hermes Agent — Apple Silicon Mac (8 GB) + Smrika Brain

This fork of [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent) adds:

1. **First-class `smrika` model-provider plugin** (`plugins/model-providers/smrika/`)
2. **Local OpenAI-compatible Smrika Brain bridge** (`smrika_brain/server.py` + `scripts/smrika-brain`)
3. **8 GB M2 MacBook Air optimization preset & installer** (`configs/mac-m2-8gb-smrika.yaml` + `scripts/setup-mac-smrika.sh`)

## How Smrika Connects as Hermes's Brain

The local bridge (`http://127.0.0.1:8788/v1`) exposes three models to Hermes Agent:

| Model ID | How it works |
|---|---|
| `smrika-hybrid` *(default)* | Uses **SmrikaLM** (`~/BABY/baby/smrika_lm_chat.py` + `smrika_lm/best.pt` on Apple MPS) for conversational turns. Hermes attaches its tool schemas to every request, so the bridge looks at the latest user message instead: short casual chat (`hi`, `em chesthunnav?`) still goes to SmrikaLM in well under a second. Action requests (paths, URLs, commands, code, verbs like run/list/read/search) and mid tool-loop turns (`role: tool` / assistant `tool_calls` after the latest user message) go to the tool backend. |
| `smrika-groq` | Sends every turn to Groq (falls back to NVIDIA, then Ollama). |
| `smrika-nvidia` | Sends every turn to NVIDIA NIM (falls back to Groq, then Ollama). |
| `smrika-lm` | Uses **SmrikaLM** directly (falling back to Ollama only if SmrikaLM is unavailable or declines). |
| `smrika-ollama` | Routes directly to local Ollama with Smrika's persona, `num_ctx=4096`, and `keep_alive=2m`. You can also pass `ollama:<tag>` (e.g. `ollama:gemma3:4b`). |

## Apple Silicon (8 GB Unified Memory) Optimizations

- **Python 3.14 via `uv`**: Hermes requires Python `>=3.11,<3.15`; `setup-mac-smrika.sh` automatically creates a Python 3.14 venv via `uv` so Homebrew Python 3.15+ never breaks installation.
- **Automatic MPS + Ollama memory unloading**:
  - `SmrikaLM` loads lazily on first request and unloads + calls `torch.mps.empty_cache()` after 10 minutes of idle time (`SMRIKA_IDLE_UNLOAD_SEC=600`).
  - Ollama requests enforce `num_ctx=4096` and `keep_alive="2m"` so `qwen3.5:2b` / `gemma3:4b` never stays pinned in 8 GB unified memory.
- **Lean Hermes config (`configs/mac-m2-8gb-smrika.yaml`)**:
  - `max_concurrent_sessions: 2`, `browser.inactivity_timeout: 60`, `stt.enabled: false`
  - Earlier context compression (`threshold: 0.45`, `protect_last_n: 10`, `idle_compact_after_seconds: 300`)
  - Smaller SQLite WAL footprint (`wal_autocheckpoint: 500`, `journal_size_limit: 33554432`)
- **Low-priority macOS LaunchAgent** (`--install-launchd`): Runs `smrika-brain` with `Nice=5` and `LowPriorityIO=true`.

## Quick Start on Your Mac

```bash
git clone https://github.com/Shibukedang27/hermes-agent.git
cd hermes-agent

# Install venv (Python 3.14 via uv), Mac 8 GB config, and optional background LaunchAgent
./scripts/setup-mac-smrika.sh --install-launchd

# Verify the Smrika Brain bridge is up
curl -s http://127.0.0.1:8788/health | python3 -m json.tool

# Run Hermes Agent with Smrika as its brain
source .venv/bin/activate
hermes
```

To use `gemma3:4b` instead of `qwen3.5:2b` for tool-calling turns, pass `--gemma` to `setup-mac-smrika.sh` or set `SMRIKA_OLLAMA_MODEL=gemma3:4b` in `~/.hermes/.env`.

## Fast tool-calling with Groq / NVIDIA NIM

Tool-capable turns use this order:

1. **Groq** if `GROQ_API_KEY` is set (`GROQ_BASE_URL` default `https://api.groq.com/openai/v1`, `GROQ_MODEL` default `llama-3.3-70b-versatile`)
2. **NVIDIA NIM** if `NVIDIA_API_KEY` is set (`NVIDIA_BASE_URL` default `https://integrate.api.nvidia.com/v1`, `NVIDIA_MODEL` default `meta/llama-3.3-70b-instruct`)
3. **Local Ollama** (`qwen3.5:2b` / `gemma3:4b`) when offline or no cloud keys are set. Thinking is disabled (`think: false`) so `qwen3.5:2b` skips hidden reasoning tokens. Set `SMRIKA_OLLAMA_THINK=true` to re-enable it.

If a cloud backend errors (offline, rate limited, bad key), the bridge falls through to the next one. `SMRIKA_TOOL_BACKEND=auto|groq|nvidia|ollama` changes the preference (`nvidia` tries NVIDIA first; `ollama` forces local).

These settings are read from the process environment and from `~/.hermes/.env`, and the file is re-read when it changes. To store your keys locally without echoing them:

```bash
cd ~/hermes-agent && ./scripts/set-smrika-keys.sh
```

The script prompts with hidden input, writes the keys to `~/.hermes/.env` with `chmod 600`, and restarts the `com.shibukedang27.smrika-brain` LaunchAgent. `GET /health` reports `tool_backend`, `groq_configured`, and `nvidia_configured`, and never returns key values.

Streaming (`stream: true`) is proxied as SSE for SmrikaLM replies and for Groq / NVIDIA / Ollama, including tool-call deltas.
