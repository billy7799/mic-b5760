#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
runtime=${LLAMA_BIN_DIR:-${MIC_ASSETS_DIR:-$HOME/nfs}/mic_b5760_llm/source/build/bin}
if [[ ! -x "$runtime/llama-server" && -z ${LLAMA_BIN_DIR:-} ]]; then
    runtime="$PWD/../mic_b5760_llm/source/build/bin"
fi
export LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

mode=${1:-web}
case "$mode" in
    web|chat|backend) if (( $# )); then shift; fi ;;
    *) echo 'Usage: ./run.sh [web|chat|backend]' >&2; exit 2 ;;
esac
model=${LLAMA_MODEL:-$PWD/models/qwen2.5-0.5b-instruct-q4_k_m.gguf}
backend=( "$runtime/llama-server" -m "$model" --alias qwen2.5-0.5b-instruct-q4_0.gguf
    --host 127.0.0.1 --port 18080 --threads 4 --ctx-size 2048 --batch-size 128
    --n-gpu-layers 0 --parallel 1 --no-warmup )
healthy() { curl -fsS --max-time 1 http://127.0.0.1:18080/health >/dev/null 2>&1; }
if [[ "$mode" == backend ]] || ! healthy; then
    [[ -x "$runtime/llama-server" && -s "$model" ]] || {
        echo 'Run ./install.sh llm or set LLAMA_BIN_DIR and LLAMA_MODEL.' >&2; exit 1;
    }
    if [[ "$mode" == backend ]]; then
        exec "${backend[@]}" "$@"
    fi
    "${backend[@]}" &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    for (( attempt=0; attempt<60; attempt++ )); do
        healthy && break
        kill -0 "$pid" 2>/dev/null || { echo 'llama-server exited.' >&2; exit 1; }
        sleep 1
    done
    healthy || { echo 'llama-server did not become ready.' >&2; exit 1; }
fi
export LLM_HOST=${LLM_HOST:-127.0.0.1}
if [[ "$mode" == chat ]]; then
    /usr/bin/python3 chat.py "$@"
else
    /usr/bin/python3 web.py "$@"
fi
