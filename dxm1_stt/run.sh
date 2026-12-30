#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python=/usr/bin/python3
if [[ -d .runtime/sherpa_onnx ]]; then
    export PYTHONPATH="$PWD/.runtime${PYTHONPATH:+:$PYTHONPATH}"
    export LD_LIBRARY_PATH="$PWD/.runtime/sherpa_onnx/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
elif [[ -x .venv/bin/python ]]; then
    python="$PWD/.venv/bin/python"
fi
exec "$python" stt.py "$@"
