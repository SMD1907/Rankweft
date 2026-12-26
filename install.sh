#!/usr/bin/env bash
# Install ONLY the BGE-M3 HTTP embedding server dependencies with uv.
# The AMD Ryzen AI SDK/reranker environment is intentionally never modified.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
venv="$root/.venv"
model_dir="${NPU_EMBEDDING_DIR:-$root/bge-m3}"
python_version=3.12
get_cpu=0
get_npu=0

usage() {
  cat <<'HELP'
Usage: ./install.sh [--download-cpu | --download-npu | --download-all]
                    [--venv /path/to/new/isolated/venv]
                    [--model-dir /path/to/bge-m3] [--python 3.12]

uv creates/updates an isolated Python environment for BGE-M3 CPU ONNX only.
Use a separate environment for the AMD Ryzen AI SDK and reranker.

  --download-cpu  Download dynamic-batch BGE-M3 ONNX weights (~2.3 GB)
  --download-npu  Download AMD static-batch NPU ONNX weights (~2.3 GB)
  --download-all  Download both graphs and tokenizer (~4.6 GB)

The NPU backend must use your separately installed Ryzen AI SDK runtime:
  NPU_SERVICE=embeddings EMBEDDING_RUNTIME=sdk EMBEDDING_BACKEND=npu \
    NPU_PORT=8766 ./run-npu-server

For CPU embeddings, the default isolated uv environment is used:
  NPU_SERVICE=embeddings EMBEDDING_BACKEND=cpu ./run-npu-server

uv installation: https://docs.astral.sh/uv/getting-started/installation/
HELP
}
while (($#)); do
  case "$1" in
    --venv) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; venv="$2"; shift 2 ;;
    --model-dir) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; model_dir="$2"; shift 2 ;;
    --python) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; python_version="$2"; shift 2 ;;
    --download-cpu) get_cpu=1; shift ;;
    --download-npu) get_npu=1; shift ;;
    --download-all) get_cpu=1; get_npu=1; shift ;;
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

if ((get_cpu || get_npu)); then
  graph=cpu
  if ((get_cpu && get_npu)); then
    graph=all
  elif ((get_npu)); then
    graph=npu
  fi
  "$python" "$root/scripts/download_bge.py" "$graph" --model-dir "$model_dir"
fi

EMBEDDING_VENV="$venv" NPU_SERVICE=embeddings EMBEDDING_BACKEND=cpu EMBEDDING_RUNTIME=isolated \
  "$root/run-npu-server" --check
cat <<'DONE'

[install] CPU environment ready.

Run embeddings in a separate terminal (default port 8766):
  NPU_SERVICE=embeddings EMBEDDING_BACKEND=cpu ./run-npu-server

Check and benchmark it:
  curl -f http://127.0.0.1:8766/v1/embeddings/health
  .venv/bin/python -m benchmarks.bench_embeddings --url http://127.0.0.1:8766/v1/embeddings --total 1024 --batch 32 --concurrency 4

NPU embeddings (requires working external Ryzen AI SDK, no uv SDK modifications):
  NPU_SERVICE=embeddings EMBEDDING_RUNTIME=sdk EMBEDDING_BACKEND=npu ./run-npu-server
DONE
