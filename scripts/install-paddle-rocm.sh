#!/usr/bin/env bash
# Keep the GPU packages and their Python interpreter separate from Hub and the AMD SDK.
set -euo pipefail

fail() {
  printf '%s\n' "$1" >&2
  exit 1
}

usage="Usage: $0 REQUIREMENTS [PYTHON]  (see docs/pdf-formulas.md)"
if [[ ${1:-} == --help ]]; then
  echo "$usage"
  exit 0
fi
[[ $# -ge 1 && $# -le 2 ]] || fail "$usage"
[[ -f "$1" && -r "$1" && -s "$1" ]] || fail "Expected a readable, nonempty requirements file: $1"
command -v uv >/dev/null || fail "Install uv before running this script."

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
venv="$root/.venv-paddle-rocm"
marker="$venv/.rankweft-paddle"
python="$venv/bin/python"
[[ ! -L "$venv" ]] || fail "Refusing a linked environment: $venv"
for path in "${RYZEN_AI_INSTALLATION_PATH:-}" "$HOME/opt/ryzenai-venv"; do
  [[ -n "$path" ]] || continue
  sdk="$(realpath -m -- "$path")"
  if [[ "$venv/" == "${sdk%/}/"* || "$sdk/" == "$venv/"* ]]; then
    fail "Paddle environment overlaps the AMD SDK: $sdk"
  fi
done

if [[ ! -e "$venv" ]]; then
  uv venv --no-project --python "${2:-python3}" "$venv"
  touch "$marker"
elif [[ ! -f "$marker" || -L "$marker" || ! -f "$venv/pyvenv.cfg" || -L "$venv/bin" || ! -x "$python" ]]; then
  fail "Refusing to modify an unmanaged or incomplete environment: $venv"
fi

uv pip install --python "$python" -r "$1"
uv pip check --python "$python"
"$python" "$root/hub_runtime/paddle_worker.py" --check
