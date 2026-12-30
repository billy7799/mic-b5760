#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python3 - <<'PY'
import platform
import sys

if platform.machine() != "aarch64" or sys.version_info[:2] != (3, 10):
    sys.exit("Ubuntu 22.04 aarch64 / Python 3.10 환경에서 실행하세요.")
PY

wheel=sherpa_onnx-2.0.3-cp310-cp310-manylinux_2_27_aarch64.whl
wheel_base=https://huggingface.co/csukuangfj2/sherpa-onnx-wheels/resolve/main/rknn/2.0.3
model=sherpa-onnx-rk3576-10-seconds-sense-voice-zh-en-ja-ko-yue-2024-07-17
model_base=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
tmp=$(mktemp -d "$PWD/.setup.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

mkdir -p models
if [[ ! -s "models/$model/model.rknn" || ! -s "models/$model/tokens.txt" ]]; then
    curl -fL --retry 3 --connect-timeout 15 --max-time 600 "$model_base/$model.tar.bz2" -o "$tmp/model.tar.bz2"
    tar -xjf "$tmp/model.tar.bz2" -C "$tmp"
    test -s "$tmp/$model/model.rknn"
    test -s "$tmp/$model/tokens.txt"
    mkdir -p "models/$model"
    cp -a "$tmp/$model/." "models/$model/"
fi

python3 -m venv --system-site-packages .venv
if ! .venv/bin/python -c 'import numpy'; then
    .venv/bin/python -m pip install 'numpy<2'
fi
# Install the RKNN-specific wheel directly to avoid selecting the CPU-only wheel.
if ! .venv/bin/python -c 'import sherpa_onnx' 2>/dev/null ||
   ! ldd .venv/bin/sherpa-onnx 2>/dev/null | grep -E 'librknnrt\.so => /'; then
    curl -fL --retry 3 --connect-timeout 15 --max-time 300 "$wheel_base/$wheel" -o "$tmp/$wheel"
    .venv/bin/python -m pip install --force-reinstall --no-deps "$tmp/$wheel"
fi
ldd .venv/bin/sherpa-onnx | grep -E 'librknnrt\.so => /'
.venv/bin/python -c 'import numpy, sherpa_onnx; print("RKNN용 Python 런타임 준비 완료")'
