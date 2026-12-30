#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root=$PWD
assets=${MIC_ASSETS_DIR:-$HOME/nfs}
project=${1:-}
usage() {
    cat <<'EOF'
Usage: ./install.sh PROJECT
Projects:
  dxm1_stt                       elevator_demo
  llm                            mic_b5760_llm
  mic_b5760_four_sensor           mic_b5760_sensor_web
  mic_b5760_sensevoice_rknn       sensevoice_dxm1_probe_20261209
  myir_thermoeye_dxm1             winsen
  sensor_update/mic_b5760_four_sensor
  thermoeye_update/myir_thermoeye_dxm1
EOF
}
case "$project" in
    -h|--help|'') usage; exit 0 ;;
    dxm1_stt|elevator_demo|llm|mic_b5760_llm|mic_b5760_four_sensor|mic_b5760_sensor_web|mic_b5760_sensevoice_rknn|sensevoice_dxm1_probe_20261209|myir_thermoeye_dxm1|winsen|sensor_update/mic_b5760_four_sensor|thermoeye_update/myir_thermoeye_dxm1) ;;
    *) usage >&2; exit 2 ;;
esac
[[ $(uname -m) == aarch64 && $EUID != 0 ]] || {
    echo 'Run as a regular user on MIC-B5760 Ubuntu ARM64.' >&2
    exit 1
}

apt_deps() {
    [[ ${MIC_SKIP_APT:-0} == 1 ]] && return 0
    sudo apt-get update
    sudo apt-get install -y "$@"
}

seed_config() {
    if [[ ! -e "$1/config.json" ]]; then
        cp --no-clobber -- "$1/config.example.json" "$1/config.json"
    fi
}

download() {
    local url=$1 destination=$2 pending
    [[ -s "$destination" ]] && return 0
    mkdir -p -- "$(dirname -- "$destination")"
    pending=$(mktemp "$destination.XXXXXXXX")
    if curl -fL --retry 3 --connect-timeout 15 "$url" -o "$pending" && [[ -s "$pending" ]]; then
        mv -f -- "$pending" "$destination"
    else
        rm -f -- "$pending"
        return 1
    fi
}

link_asset() {
    local source=$1 destination=$2
    [[ -s "$destination" || -d "$destination" ]] && return 0
    if [[ -e "$source" && ! -e "$destination" && ! -L "$destination" ]]; then
        mkdir -p -- "$(dirname -- "$destination")"
        ln -s -- "$(realpath -- "$source")" "$destination"
    fi
}

cpu_stt() {
    local app="$1" name
    if [[ -d "$assets/dxm1_stt/.runtime/sherpa_onnx" ]]; then
        link_asset "$assets/dxm1_stt/.runtime" "$app/.runtime"
    fi
    if [[ ! -d "$app/.runtime/sherpa_onnx" ]]; then
        /usr/bin/python3 -m venv --system-site-packages "$app/.venv"
        "$app/.venv/bin/python" -m pip install 'sherpa-onnx==1.12.40'
    fi
    for name in model.int8.onnx tokens.txt; do
        link_asset "$assets/dxm1_stt/models/sensevoice-small/$name" "$app/models/sensevoice-small/$name"
        download "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/$name" "$app/models/sensevoice-small/$name"
    done
}

llama_runtime() {
    local existing="$assets/mic_b5760_llm/source/build/bin" source="$root/mic_b5760_llm/source"
    local revision=74d4f5b041ad837153b0e90fc864b8290e01d8d5
    if [[ -x ${LLAMA_BIN_DIR:-$existing}/llama-server && -x ${LLAMA_BIN_DIR:-$existing}/llama-cli ]]; then
        return
    fi
    apt_deps git cmake build-essential
    if [[ ! -d "$source/.git" ]]; then
        git init "$source"
        git -C "$source" remote add origin https://github.com/ggml-org/llama.cpp.git
    fi
    if ! git -C "$source" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$source" fetch --depth 1 origin "$revision"
    fi
    git -C "$source" checkout --detach "$revision"
    cmake -S "$source" -B "$source/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
    cmake --build "$source/build" --target llama-cli llama-server -j "${MIC_BUILD_JOBS:-2}"
}

app="$root/$project"
case "$project" in
    dxm1_stt|elevator_demo)
        apt_deps python3-venv python3-numpy alsa-utils curl ca-certificates
        cpu_stt "$app"
        if [[ "$project" == elevator_demo ]]; then
            apt_deps python3-tk python3-pil python3-pil.imagetk python3-opencv libportaudio2 \
                gstreamer1.0-tools gstreamer1.0-plugins-good fonts-noto-cjk v4l-utils
            seed_config "$app"
        fi
        ;;
    */mic_b5760_four_sensor|mic_b5760_four_sensor|winsen)
        apt_deps python3 python3-serial python3-tk fonts-noto-cjk
        [[ "$project" == winsen ]] || seed_config "$app"
        ;;
    mic_b5760_sensor_web)
        apt_deps python3
        seed_config "$root/mic_b5760_four_sensor"
        "$app/run.sh" --init-password
        ;;
    mic_b5760_sensevoice_rknn)
        apt_deps python3-venv python3-numpy python3-tk alsa-utils curl ca-certificates bzip2 fonts-noto-cjk
        model=sherpa-onnx-rk3576-10-seconds-sense-voice-zh-en-ja-ko-yue-2024-07-17
        link_asset "$assets/$project/models/$model" "$app/models/$model"
        bash "$app/setup.sh"
        ;;
    sensevoice_dxm1_probe_20261209)
        apt_deps python3-pip
        for name in sensevoice_front.onnx sensevoice_encoder_cpu_int8.onnx wespeaker_coefficients.npz source/vocab.txt ctc_tiles/sensevoice_ko_384_ctc_tiles.dxnn; do
            link_asset "$assets/$project/$name" "$app/$name"
            [[ -s "$app/$name" ]] || { echo "Missing hybrid artifact: $app/$name" >&2; exit 1; }
        done
        link_asset "$assets/$project/ort_deps" "$app/ort_deps"
        export DX_PYTHON=${DX_PYTHON:-$assets/dx-all-suite/dx-runtime/venv-dx-runtime/bin/python}
        [[ -x "$DX_PYTHON" ]] || { echo "Missing DEEPX runtime Python: $DX_PYTHON" >&2; exit 1; }
        if [[ ! -d "$app/ort_deps/onnxruntime" ]]; then
            "$DX_PYTHON" -m pip install --target "$app/ort_deps" 'onnxruntime==1.20.1' 'numpy<2'
        fi
        PYTHONPATH="$app/ort_deps" "$DX_PYTHON" -c 'import dx_engine, onnxruntime'
        ;;
    */myir_thermoeye_dxm1|myir_thermoeye_dxm1)
        apt_deps python3-venv python3-numpy python3-pil python3-serial python3-pyqt5 \
            python3-pyqt5.qtopengl python3-pyqt5.qtmultimedia libgl1 libegl1 \
            libxcb-xinerama0 libusb-1.0-0 libudev1 libv4l-0 fonts-noto-cjk usbutils v4l-utils
        /usr/bin/python3 -m venv --system-site-packages "$app/.venv"
        seed_config "$app"
        ;;
    llm|mic_b5760_llm)
        apt_deps python3 curl ca-certificates
        llama_runtime
        if [[ "$project" == llm ]]; then
            size=0.5
            link_asset "$assets/llm/models/qwen2.5-0.5b-instruct-q4_0.gguf" "$app/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
        else
            size=1.5
            link_asset "$assets/$project/models/qwen2.5-1.5b-instruct-q4_k_m.gguf" "$app/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
        fi
        if [[ -n ${LLAMA_MODEL:-} ]]; then
            test -s "$LLAMA_MODEL"
        else
            name="qwen2.5-${size}b-instruct-q4_k_m.gguf"
            download "https://huggingface.co/Qwen/Qwen2.5-${size}B-Instruct-GGUF/resolve/main/$name" "$app/models/$name"
        fi
        ;;
esac
printf '준비 완료: %s\n' "$project"
