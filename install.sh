#!/usr/bin/env bash
# Keep export dependencies separate from AMD's VitisAI environment.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
venv="$root/.venv"
model_dir="${NPU_EMBEDDING_DIR:-$root/bge-m3}"
python_version=3.12
get_fp32=0
get_npu=0

usage() {
  cat <<'HELP'
Usage: ./install.sh [--download-fp32 | --download-npu | --download-all]
                    [--venv /path/to/isolated/venv]
                    [--model-dir /path/to/bge-m3] [--python 3.12]

Install the BGE-M3 export tools with uv. The Ryzen AI SDK remains separate.

  --download-fp32  Source ONNX for Hub on XDNA2, XRT and CUDA (~2.3 GB)
  --download-npu   AMD static ONNX for standalone run-npu-server (~2.3 GB)
  --download-all   Both ONNX graphs and the tokenizer (~4.6 GB)

NPU Hub setup: docs/install.md
XRT AIE2P for Strix Point: docs/xdna-resident.md
uv installation: https://docs.astral.sh/uv/getting-started/installation/
HELP
}
while (($#)); do
  case "$1" in
    --venv) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; venv="$2"; shift 2 ;;
    --model-dir) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; model_dir="$2"; shift 2 ;;
    --python) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; python_version="$2"; shift 2 ;;
    --download-fp32|--download-cpu) get_fp32=1; shift ;;
    --download-npu) get_npu=1; shift ;;
    --download-all) get_fp32=1; get_npu=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if ! command -v uv >/dev/null 2>&1; then
  cat >&2 <<'ERR'
[install] ERROR: uv not found.
Install uv using the official installer, then rerun this script:
  curl -LsSf https://astral.sh/uv/install.sh | sh
Or install it with your package manager.
ERR
  exit 1
fi
# Refuse to change AMD's SDK venv or any unknown pre-existing environment.
venv="$(realpath -m -- "$venv")"
sdk_venv="$(realpath -m -- "${RYZEN_AI_INSTALLATION_PATH:-$HOME/opt/ryzenai-venv}")"
if [[ "$venv" == "$sdk_venv" || "$venv" == "$(realpath -m -- "$HOME/opt/ryzenai-venv")" ]]; then
  echo '[install] ERROR: --venv points to AMD Ryzen AI SDK! Refusing to modify it.' >&2
  exit 1
fi
if [[ -e "$venv" && ! -f "$venv/.ragctl-bge-m3-uv" ]]; then
  cat >&2 <<ERR
[install] ERROR: existing environment at $venv is not managed by this installer.
To avoid replacing dependencies, choose --venv /path/to/new/venv or move the old directory.
ERR
  exit 1
fi
if [[ ! -x "$venv/bin/python" ]]; then
  mkdir -p "$(dirname -- "$venv")"
  echo "[install] Creating isolated uv environment: $venv (Python $python_version)"
  uv venv --python "$python_version" "$venv"
  touch "$venv/.ragctl-bge-m3-uv"
fi
python="$venv/bin/python"
echo "[install] Installing dependencies with uv into $venv"
# Use an independent, internally consistent CPU ORT environment. Never use pip
# against RYZEN_AI_INSTALLATION_PATH or install PyPI ORT in the AMD SDK venv.
# Retain optional tools in a previously managed environment.
UV_PROJECT_ENVIRONMENT="$venv" uv sync --project "$root" --locked --inexact --group cpu --python "$python"
uv pip check --python "$python"

if ((get_fp32 || get_npu)); then
  graph=fp32
  if ((get_fp32 && get_npu)); then
    graph=all
  elif ((get_npu)); then
    graph=npu
  fi
  "$python" "$root/scripts/download_bge.py" "$graph" --model-dir "$model_dir"
fi

"$python" -c 'import huggingface_hub, onnx, onnxruntime'
echo '[install] Export environment ready.'
if ((get_fp32)); then
  echo '[install] XDNA2 Hub with VitisAI (requires Ryzen AI SDK):'
  printf '  cd %q\n' "$root"
  printf '  %q -m scripts.prepare_long_profiles --model-dir %q --length 512 --length 1024\n' "$python" "$model_dir"
  printf '  NPU_EMBEDDING_DIR=%q %q --config %q\n' "$model_dir" "$root/run-model-hub" "$root/config/local-npu.json"
  echo '[install] For XRT AIE2P on Strix Point see docs/xdna-resident.md.'
fi
if ((get_npu)); then
  echo '[install] Standalone AMD NPU embeddings (requires Ryzen AI SDK):'
  printf '  NPU_EMBEDDING_DIR=%q NPU_SERVICE=embeddings %q\n' "$model_dir" "$root/run-npu-server"
fi
