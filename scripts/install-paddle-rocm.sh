#!/usr/bin/env bash
# Install AMD's ROCm 10.2 wheels for gfx1150 into a separate Python environment.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
venv="$root/.venv-paddle-rocm"
amd_index='https://stable.repo.amd.com/rocm/whl-next/'
vllm_index='https://rocm.frameworks.amd.com/whl-multi-arch/vllm/'
vllm_wheel="${vllm_index}vllm/vllm-0.32.1.dev0%2Bg5df63a720.d20261119.rocm102-cp314-cp314-linux_x86_64.whl"

if ! command -v uv >/dev/null; then
  echo 'Install uv before running this script.' >&2
  exit 1
fi
if [[ ! -x "$venv/bin/python" ]]; then
  uv venv --seed --python 3.14 "$venv"
fi
python="$venv/bin/python"
"$python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 14) else "Paddle ROCm requires Python 3.14")'

if ! "$python" - <<'PY_CHECK'
from importlib.metadata import PackageNotFoundError, version
import sys

pins = {
    'torch': '2.14.0+rocm10.2.0',
    'torchvision': '0.29.0+rocm10.2.0',
    'torchaudio': '2.11.0.3+rocm10.2.0',
    'amd-torch-device-gfx1150': '2.14.0+rocm10.2.0',
    'amd-torchvision-device-gfx1150': '0.29.0+rocm10.2.0',
    'amd-aiter': '0.1.24.post1',
    'triton': '3.8.0+git669b31ac',
}
try:
    ready = all(version(name) == pin for name, pin in pins.items())
    ready = ready and version('flash-attn').split('+', 1)[0] == '2.8.3'
except PackageNotFoundError:
    ready = False
sys.exit(not ready)
PY_CHECK
then
  "$python" -m pip install --index-url "$amd_index" \
    'torch[device-gfx1150]==2.14.0+rocm10.2.0' \
    'torchvision[device-gfx1150]==0.29.0+rocm10.2.0' \
    'torchaudio==2.11.0.3+rocm10.2.0'
  "$python" -m pip install --extra-index-url "$vllm_index" 'flash-attn==2.8.3' 'amd-aiter==0.1.24.post1'
  "$python" -m pip install --extra-index-url "$vllm_index" 'triton==3.8.0+git669b31ac'
else
  echo 'ROCm dependencies already installed. Continuing with vLLM.'
fi

overrides="$(mktemp)"
trap 'rm -f -- "$overrides"' EXIT
printf '%s\n' 'triton==3.8.0+git669b31ac' 'torch==2.14.0+rocm10.2.0' \
  'torchvision==0.29.0+rocm10.2.0' 'torchaudio==2.11.0.3+rocm10.2.0' \
  'amd-torch-device-gfx1150==2.14.0+rocm10.2.0' \
  'amd-torchvision-device-gfx1150==0.29.0+rocm10.2.0' \
  'flash-attn==2.8.3' 'amd-aiter==0.1.24.post1' >"$overrides"

# The ROCm wheels are already installed. Use the direct AMD wheel for vLLM
# and PyPI for its remaining dependencies. AMD's package indexes can hide
# compatible PyPI versions of dependencies such as NumPy under first-index.
env -u UV_INDEX -u UV_EXTRA_INDEX_URL -u UV_INDEX_URL -u UV_DEFAULT_INDEX \
  uv --no-config pip install --python "$python" --default-index https://pypi.org/simple \
  --override "$overrides" "$vllm_wheel"

"$python" "$root/hub_runtime/paddle_worker.py" --check
