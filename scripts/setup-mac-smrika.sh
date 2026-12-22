#!/usr/bin/env bash
# Apple Silicon Mac (8 GB RAM) + Smrika Brain setup script for Hermes Agent
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
SMRIKA_HOME="${SMRIKA_HOME:-$HOME/BABY/baby}"
OLLAMA_MODEL="${SMRIKA_OLLAMA_MODEL:-qwen3.5:2b}"
PLIST_PATH="$HOME/Library/LaunchAgents/com.shibukedang27.smrika-brain.plist"
INSTALL_LAUNCHD=0
UNINSTALL_LAUNCHD=0

for arg in "$@"; do
  case "$arg" in
    --install-launchd) INSTALL_LAUNCHD=1 ;;
    --uninstall-launchd) UNINSTALL_LAUNCHD=1 ;;
    --gemma) OLLAMA_MODEL="gemma3:4b" ;;
    --qwen) OLLAMA_MODEL="qwen3.5:2b" ;;
    -h|--help)
      echo "Usage: $0 [--install-launchd | --uninstall-launchd] [--qwen | --gemma]"
      exit 0
      ;;
  esac
done

if [ "$UNINSTALL_LAUNCHD" -eq 1 ]; then
  if [ -f "$PLIST_PATH" ]; then
    launchctl bootout "gui/$(id -u)" "$PLIST_PATH" 2>/dev/null || true
    rm -f "$PLIST_PATH"
    echo "[ok] Removed Smrika Brain LaunchAgent: $PLIST_PATH"
  else
    echo "[info] LaunchAgent not installed."
  fi
  exit 0
fi

echo "==> Hermes Agent Mac + Smrika Brain Setup"
echo "    Repo:        $ROOT_DIR"
echo "    HERMES_HOME: $HERMES_HOME"
echo "    SMRIKA_HOME: $SMRIKA_HOME"
echo "    Tool model:  $OLLAMA_MODEL (Ollama)"

if [ "$(uname -s)" = "Darwin" ]; then
  ARCH="$(uname -m)"
  RAM_GB="$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))"
  echo "    Hardware:    macOS (${ARCH}, ${RAM_GB} GB unified memory)"
fi

# Hermes requires Python >=3.11,<3.15 (Homebrew may ship Python 3.15+, so prefer uv + Python 3.14)
if command -v uv >/dev/null 2>&1; then
  echo "==> Preparing Python 3.14 venv via uv..."
  uv venv --python 3.14 "$ROOT_DIR/.venv"
  uv pip install --python "$ROOT_DIR/.venv/bin/python" -e "$ROOT_DIR"
else
  echo "[warn] 'uv' not found on PATH. Install with 'brew install uv' if your system python3 is 3.15+."
  python3 -m venv "$ROOT_DIR/.venv"
  "$ROOT_DIR/.venv/bin/pip" install -e "$ROOT_DIR"
fi

mkdir -p "$HERMES_HOME"
if [ -f "$HERMES_HOME/config.yaml" ]; then
  BACKUP="$HERMES_HOME/config.yaml.bak.$(date +%Y%m%d-%H%M%S)"
  cp "$HERMES_HOME/config.yaml" "$BACKUP"
  echo "==> Backed up existing config to $BACKUP"
fi
cp "$ROOT_DIR/configs/mac-m2-8gb-smrika.yaml" "$HERMES_HOME/config.yaml"
echo "==> Installed Mac M2 8 GB + Smrika config to $HERMES_HOME/config.yaml"

ENV_FILE="$HERMES_HOME/.env"
touch "$ENV_FILE"
upsert_env() {
  local key="$1" val="$2"
  if grep -qE "^${key}=" "$ENV_FILE"; then
    python3 - "$ENV_FILE" "$key" "$val" <<'PY'
import sys
path, key, val = sys.argv[1], sys.argv[2], sys.argv[3]
lines = open(path, encoding="utf-8").read().splitlines()
out = [f"{key}={val}" if line.startswith(f"{key}=") else line for line in lines]
open(path, "w", encoding="utf-8").write("\n".join(out) + "\n")
PY
  else
    printf "%s=%s\n" "$key" "$val" >> "$ENV_FILE"
  fi
}

upsert_env "SMRIKA_API_KEY" "smrika-local"
upsert_env "SMRIKA_BASE_URL" "http://127.0.0.1:8788/v1"
upsert_env "SMRIKA_HOME" "$SMRIKA_HOME"
upsert_env "SMRIKA_OLLAMA_MODEL" "$OLLAMA_MODEL"
upsert_env "SMRIKA_OLLAMA_NUM_CTX" "4096"
upsert_env "SMRIKA_OLLAMA_KEEP_ALIVE" "2m"
echo "==> Updated $ENV_FILE with Smrika Brain defaults"

if [ "$INSTALL_LAUNCHD" -eq 1 ] && [ "$(uname -s)" = "Darwin" ]; then
  mkdir -p "$HOME/Library/LaunchAgents" "$HERMES_HOME/logs"
  cat > "$PLIST_PATH" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.shibukedang27.smrika-brain</string>
  <key>ProgramArguments</key>
  <array>
    <string>$ROOT_DIR/.venv/bin/python</string>
    <string>-m</string>
    <string>smrika_brain.server</string>
  </array>
  <key>WorkingDirectory</key>
  <string>$ROOT_DIR</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>SMRIKA_HOME</key>
    <string>$SMRIKA_HOME</string>
    <key>SMRIKA_OLLAMA_MODEL</key>
    <string>$OLLAMA_MODEL</string>
    <key>SMRIKA_OLLAMA_NUM_CTX</key>
    <string>4096</string>
    <key>SMRIKA_OLLAMA_KEEP_ALIVE</key>
    <string>2m</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>Nice</key>
  <integer>5</integer>
  <key>LowPriorityIO</key>
  <true/>
  <key>StandardOutPath</key>
  <string>$HERMES_HOME/logs/smrika-brain.out.log</string>
  <key>StandardErrorPath</key>
  <string>$HERMES_HOME/logs/smrika-brain.err.log</string>
</dict>
</plist>
PLIST
  launchctl bootout "gui/$(id -u)" "$PLIST_PATH" 2>/dev/null || true
  launchctl bootstrap "gui/$(id -u)" "$PLIST_PATH"
  echo "==> Installed and started Smrika Brain LaunchAgent ($PLIST_PATH)"
fi

echo ""
echo "Done! Next steps:"
echo "  1. Start Smrika Brain bridge (if not using --install-launchd):"
echo "       $ROOT_DIR/scripts/smrika-brain"
echo "  2. Launch Hermes Agent:"
echo "       source $ROOT_DIR/.venv/bin/activate && hermes"
