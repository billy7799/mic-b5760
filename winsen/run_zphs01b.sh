#!/usr/bin/env bash
# Place this script beside zphs01b_reader(1).py or zphs01b_reader.py.
# Usage: bash run_zphs01b.sh [Python program options]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd -- "$SCRIPT_DIR"

if [[ -f "$SCRIPT_DIR/zphs01b_reader(1).py" ]]; then
    APP="$SCRIPT_DIR/zphs01b_reader(1).py"
elif [[ -f "$SCRIPT_DIR/zphs01b_reader.py" ]]; then
    APP="$SCRIPT_DIR/zphs01b_reader.py"
else
    printf '오류: Python 파일을 찾을 수 없습니다.\n폴더: %s\n' "$SCRIPT_DIR" >&2
    printf 'zphs01b_reader(1).py와 이 스크립트를 같은 폴더에 넣으세요.\n' >&2
    exit 1
fi

# Use Ubuntu's Python by default, including when a virtualenv is active.
PYTHON_BIN="${ZPHS01B_PYTHON:-/usr/bin/python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    printf '오류: Python 실행 파일을 찾을 수 없습니다: %s\n' "$PYTHON_BIN" >&2
    exit 1
fi
if ! "$PYTHON_BIN" -c 'import serial' >/dev/null 2>&1; then
    printf 'pyserial 패키지가 필요합니다. Ubuntu 기본 Python 설치 명령:\n' >&2
    printf '  sudo apt install python3-serial python3-tk\n' >&2
    exit 1
fi

CONSOLE=0
HELP=0
for arg in "$@"; do
    case "$arg" in
        --console) CONSOLE=1 ;;
        -h|--help) HELP=1 ;;
    esac
done
if (( CONSOLE == 0 && HELP == 0 )); then
    if ! "$PYTHON_BIN" -c 'import tkinter' >/dev/null 2>&1; then
        printf 'GUI 패키지가 필요합니다: sudo apt install python3-tk\n' >&2
        exit 1
    fi
    if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
        printf 'GUI를 표시할 데스크톱 세션이 없습니다.\n' >&2
        printf '콘솔 모드: bash run_zphs01b.sh --console\n' >&2
        exit 1
    fi
fi

printf 'ZPHS01B 실행: %s\n' "$APP"
exec "$PYTHON_BIN" -u "$APP" "$@"
