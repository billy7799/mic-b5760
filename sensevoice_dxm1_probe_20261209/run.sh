#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python=${DX_PYTHON:-${MIC_ASSETS_DIR:-$HOME/nfs}/dx-all-suite/dx-runtime/venv-dx-runtime/bin/python}
[[ -x "$python" ]] || { echo "Missing DEEPX Python: $python" >&2; exit 1; }
export PYTHONPATH="$PWD/ort_deps${PYTHONPATH:+:$PYTHONPATH}"
if [[ ${1:-} == --server ]]; then
    shift
    exec "$python" -u ../mic_b5760_sensevoice_rknn/serve_hybrid.py "$PWD" "$@"
fi
exec "$python" sensevoice_hybrid.py "$@"
