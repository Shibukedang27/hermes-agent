# Hermes Agent — Apple Silicon Mac (8 GB) + Smrika Brain

This fork of [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent) adds:

1. **First-class `smrika` model-provider plugin** (`plugins/model-providers/smrika/`)
2. **Local OpenAI-compatible Smrika Brain bridge** (`smrika_brain/server.py` + `scripts/smrika-brain`)
3. **8 GB M2 MacBook Air optimization preset & installer** (`configs/mac-m2-8gb-smrika.yaml` + `scripts/setup-mac-smrika.sh`)

## How Smrika Connects as Hermes's Brain

The local bridge (`http://127.0.0.1:8788/v1`) exposes three models to Hermes Agent:

| Model ID | How it works |
|---|---|
| `smrika-hybrid` *(default)* | Uses **SmrikaLM** (`~/BABY/baby/smrika_lm_chat.py` + `smrika_lm/best.pt` on Apple MPS) for conversational turns, and automatically routes tool-calling / tool-result turns to local Ollama (`qwen3.5:2b` or `gemma3:4b`) with Smrika's persona and 8 GB RAM guardrails. |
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
