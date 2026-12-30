#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
sensor=${MIC_SENSOR_DIR:-../mic_b5760_four_sensor}
password=${MIC_SENSOR_PASSWORD_FILE:-${XDG_STATE_HOME:-$HOME/.local/state}/mic-b5760/sensor-web.password}
exec /usr/bin/python3 -u sensor_web.py --sensor-dir "$sensor" --password-file "$password" "$@"
