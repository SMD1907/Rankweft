#!/usr/bin/env bash
# Explicit optional offline export environment. No SDK modifications.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
command -v uv >/dev/null || { echo 'uv is required' >&2; exit 1; }
venv="$root/.venv-profile-export"
sdk="$(realpath -m -- "${RYZEN_AI_INSTALLATION_PATH:-$HOME/opt/ryzenai-venv}")"
[[ "$(realpath -m -- "$venv")" != "$sdk" ]] || { echo 'Refusing to modify Ryzen SDK' >&2; exit 1; }
if [[ ! -d "$venv" ]]; then
  uv venv --python 3.12 "$venv"
  touch "$venv/.hub-export-owned"
fi
[[ -f "$venv/.hub-export-owned" ]] || { echo 'This venv was not created by the hub export installer. Refusing.' >&2; exit 1; }
uv pip install --python "$venv/bin/python" \
  'torch>=2.4,<3' 'transformers>=4.49,<5' 'onnx>=1.16,<2' \
  'numpy>=2,<3' 'safetensors>=0.4' 'huggingface-hub>=0.34,<1'
uv pip check --python "$venv/bin/python"
printf 'From the project root, run: %s -m scripts.export_hub_profiles --checkpoint /path/to/hf-checkpoint\n' "$venv/bin/python"
