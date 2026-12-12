#!/bin/bash
# Double-click on macOS, or run with an SSH alias as the first argument.
set -euo pipefail
cd "$(dirname "$0")/.."
server=${1:-${RILL_SERVER:-}}
alias_key=""
if [[ -z "$server" && -r rill/work/viewer.conf ]]; then
    read -r server alias_key < rill/work/viewer.conf
fi
if [[ -z "$server" ]]; then
    read -r -p "Render server SSH host or alias: " server
fi
python=python3
if [[ -x .venv/bin/python ]]; then python=.venv/bin/python; fi
exec "$python" -m rill.playback --ssh "$server" --host-key-alias "$alias_key"
