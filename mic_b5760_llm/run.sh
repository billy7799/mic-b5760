#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
runtime=${LLAMA_BIN_DIR:-${MIC_ASSETS_DIR:-$HOME/nfs}/mic_b5760_llm/source/build/bin}
if [[ ! -x "$runtime/llama-server" && -z ${LLAMA_BIN_DIR:-} ]]; then
    runtime="$PWD/../mic_b5760_llm/source/build/bin"
fi
export LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

model=${LLAMA_MODEL:-$PWD/models/qwen2.5-1.5b-instruct-q4_k_m.gguf}
[[ -s "$model" && -x "$runtime/llama-cli" && -x "$runtime/llama-server" ]] || {
    echo 'Run ./install.sh mic_b5760_llm or set LLAMA_BIN_DIR and LLAMA_MODEL.' >&2
    exit 1
}
common=(-m "$model" -t 4 -c 1024 -b 128 -ngl 0)
if [[ ${1:-} == --server ]]; then
    shift
    exec "$runtime/llama-server" "${common[@]}" --host "${LLM_HOST:-127.0.0.1}" --port "${LLM_PORT:-8081}" -np 1 "$@"
fi
exec "$runtime/llama-cli" "${common[@]}" -cnv "$@"
