#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ -x .venv/bin/python ]] || { echo 'Run ./install.sh mic_b5760_sensevoice_rknn first.' >&2; exit 1; }
if [[ ${1:-} == --gui ]]; then
    shift
    exec .venv/bin/python stt_window.py "$@"
fi
exec .venv/bin/python stt_demo.py "$@"
