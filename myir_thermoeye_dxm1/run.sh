#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python=${THERMAL_PYTHON:-$PWD/.venv/bin/python}
[[ -x "$python" ]] || { echo 'Run install.sh for this project first.' >&2; exit 1; }
exec "$python" -u launch.py "$@"
