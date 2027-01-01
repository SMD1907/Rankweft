#!/usr/bin/env bash
# Explicit optional offline export environment. No SDK modifications.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
command -v uv >/dev/null || { echo 'uv is required' >&2; exit 1; }
venv="$root/.venv-profile-export"
sdk="$(realpath -m -- "${RYZEN_AI_INSTALLATION_PATH:-$HOME/opt/ryzenai-venv}")"
[[ "$venv/" != "$sdk/"* && "$sdk/" != "$venv/"* ]] || { echo 'Refusing to modify Ryzen SDK' >&2; exit 1; }
if [[ -L "$venv" || -L "$venv/bin" ]]; then echo "Refusing a linked environment" >&2; exit 1; fi
if [[ ! -e "$venv" ]]; then
  uv venv --project "$root" "$venv"
  touch "$venv/.hub-export-owned"
fi
[[ -f "$venv/.hub-export-owned" && ! -L "$venv/.hub-export-owned" && -f "$venv/pyvenv.cfg" ]] || { echo 'This venv was not created by the hub export installer. Refusing.' >&2; exit 1; }
# Keep the tokenizer and model loader in sync with Rankweft without installing the HTTP server.
uv export --project "$root" --locked --no-emit-project --no-default-groups --prune flask --prune waitress |
  uv pip install --python "$venv/bin/python" -r - 'torch>=2.6,<3' 'onnx>=1.17,<2' 'safetensors>=0.4'
uv pip check --python "$venv/bin/python"
printf 'From the project root, run: "%s" -m scripts.export_hub_profiles --help\n' "$venv/bin/python"
