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
export ELEVATOR_STT_BACKEND=${ELEVATOR_STT_BACKEND:-cpu}
export ELEVATOR_LLM_HOST=${ELEVATOR_LLM_HOST:-127.0.0.1}
export ELEVATOR_DX_SUITE=${ELEVATOR_DX_SUITE:-${MIC_ASSETS_DIR:-$HOME/nfs}/dx-all-suite}
exec "$python" -u elevator_monitor.py "$@"
