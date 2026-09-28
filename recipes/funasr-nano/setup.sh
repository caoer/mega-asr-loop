#!/usr/bin/env bash
# Install the training and export toolchain under $MEGA_ASR_TRAIN
# (default $XDG_DATA_HOME/mega-asr-loop/train), all versions pinned:
#   venv/                         Python 3.11 + requirements.txt (CUDA wheels when
#                                 nvidia-smi works, else CPU; override TORCH_INDEX)
#   Fun-ASR-Nano-2512/            the base checkpoint megavoice's GGUFs were made from
#   llama.cpp/                    convert_hf_to_gguf.py, gguf-py, build/bin/llama-quantize
#   funasr-v1.3.30/export_encoder_gguf.py   the encoder exporter of megavoice's runtime
# Needs uv, git, curl, a C++ compiler and cmake (or nix, which supplies cmake).
set -euo pipefail
T=${MEGA_ASR_TRAIN:-${XDG_DATA_HOME:-$HOME/.local/share}/mega-asr-loop/train}
HERE=$(cd "$(dirname "$0")" && pwd)
NANO_REV=272c57b82523ada6fd87095e955f8e29100979ab    # FunAudioLLM/Fun-ASR-Nano-2512
LLAMA_REV=8086439a4cea94c71a5dfb8fe4ad1546aebd640f   # the llama.cpp megavoice's runtime pins
RUNTIME_TAG=v1.3.30                                  # FunASR release megavoice's runtime is built from

if [ -z "${TORCH_INDEX:-}" ]; then
  if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    TORCH_INDEX=https://download.pytorch.org/whl/cu128
  else
    TORCH_INDEX=https://download.pytorch.org/whl/cpu
  fi
fi
CMAKE=(cmake)
command -v cmake >/dev/null || CMAKE=(nix shell nixpkgs#cmake -c cmake)

mkdir -p "$T"
cd "$T"
[ -x venv/bin/python ] || uv venv -p 3.11 venv
uv pip install --python venv/bin/python --index-strategy unsafe-best-match \
  --extra-index-url "$TORCH_INDEX" -r "$HERE/requirements.txt"

[ -d llama.cpp/.git ] || git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git llama.cpp
git -C llama.cpp checkout -q "$LLAMA_REV"
uv pip install --python venv/bin/python -e llama.cpp/gguf-py
if [ ! -x llama.cpp/build/bin/llama-quantize ]; then
  "${CMAKE[@]}" -S llama.cpp -B llama.cpp/build -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
  "${CMAKE[@]}" --build llama.cpp/build -j 8 --target llama-quantize
fi

mkdir -p funasr-v1.3.30
curl -fsSL "https://raw.githubusercontent.com/modelscope/FunASR/$RUNTIME_TAG/runtime/llama.cpp/fun-asr-nano/export_encoder_gguf.py" \
  -o funasr-v1.3.30/export_encoder_gguf.py

venv/bin/hf download FunAudioLLM/Fun-ASR-Nano-2512 --revision "$NANO_REV" --local-dir Fun-ASR-Nano-2512 >/dev/null
venv/bin/python -c 'import torch, funasr; print("torch", torch.__version__, "funasr", funasr.__version__, "cuda", torch.cuda.is_available())'
echo "setup: toolchain ready in $T"
