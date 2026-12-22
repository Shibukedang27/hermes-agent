#!/usr/bin/env bash
# Store Groq / NVIDIA API keys for the Smrika Brain bridge in ~/.hermes/.env (chmod 600)
# and restart the bridge LaunchAgent so it picks them up.
#
# Keys are read with hidden input (read -s) and are never printed or logged.
# Leave a prompt blank to keep the currently stored value.
set -euo pipefail

HERMES_HOME_DIR="${HERMES_HOME:-$HOME/.hermes}"
ENV_FILE="$HERMES_HOME_DIR/.env"
LABEL="com.shibukedang27.smrika-brain"

if [ ! -t 0 ]; then
  echo "Run this script interactively in Terminal: ./scripts/set-smrika-keys.sh" >&2
  exit 1
fi

mkdir -p "$HERMES_HOME_DIR"
umask 077
touch "$ENV_FILE"
chmod 600 "$ENV_FILE"

GROQ_INPUT=""
NVIDIA_INPUT=""
printf 'Groq API key (hidden; Enter to keep existing): '
IFS= read -r -s GROQ_INPUT || true
printf '\n'
printf 'NVIDIA API key (hidden; Enter to keep existing): '
IFS= read -r -s NVIDIA_INPUT || true
printf '\n'

# Update the file via Python, passing keys through the environment of the child only.
GROQ_API_KEY_INPUT="$GROQ_INPUT" NVIDIA_API_KEY_INPUT="$NVIDIA_INPUT" ENV_FILE="$ENV_FILE" python3 - <<'PY'
import os
from pathlib import Path

path = Path(os.environ["ENV_FILE"])
updates = {}
for name in ("GROQ_API_KEY", "NVIDIA_API_KEY"):
    val = os.environ.get(f"{name}_INPUT", "").strip()
    if val:
        updates[name] = val

lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
seen = set()
out = []
for line in lines:
    stripped = line.strip()
    body = stripped[len("export "):] if stripped.startswith("export ") else stripped
    key = body.split("=", 1)[0].strip() if "=" in body else ""
    if key in updates:
        if key in seen:
            continue
        seen.add(key)
        out.append(f"{key}={updates[key]}")
    else:
        out.append(line)
for key, val in updates.items():
    if key not in seen:
        out.append(f"{key}={val}")

fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + ("\n" if out else ""))
os.chmod(path, 0o600)

print("Updated: " + (", ".join(updates) if updates else "nothing (kept existing values)"))
PY
unset GROQ_INPUT NVIDIA_INPUT
chmod 600 "$ENV_FILE"
echo "Saved to $ENV_FILE (permissions: $(stat -f '%Lp' "$ENV_FILE" 2>/dev/null || stat -c '%a' "$ENV_FILE"))"

if launchctl print "gui/$(id -u)/$LABEL" >/dev/null 2>&1; then
  launchctl kickstart -k "gui/$(id -u)/$LABEL"
  echo "Restarted $LABEL."
else
  echo "LaunchAgent $LABEL is not loaded; start the bridge with scripts/smrika-brain."
fi

sleep 2
if curl -fsS --max-time 5 http://127.0.0.1:8788/health 2>/dev/null | python3 -c '
import json, sys
h = json.load(sys.stdin)
print("tool_backend:", h.get("tool_backend"),
      "| groq_configured:", h.get("groq_configured"),
      "| nvidia_configured:", h.get("nvidia_configured"))
'; then
  :
else
  echo "Bridge health check not reachable yet; try: curl -s http://127.0.0.1:8788/health"
fi
