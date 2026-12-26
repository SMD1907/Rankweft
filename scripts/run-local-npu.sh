#!/usr/bin/env bash
# Use the profile prepared by the local NPU guide in both Bash and systemd.
set -euo pipefail
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# A login session may carry XDNA paths from a different installation.
unset RANKWEFT_XDNA_PROFILE RANKWEFT_XDNA_RESIDENT
if [[ -d build/next/resident ]]; then
  export RANKWEFT_XDNA_PROFILE="$PWD/build/next"
  export RANKWEFT_XDNA_RESIDENT="$RANKWEFT_XDNA_PROFILE/resident"
fi
exec ./run-model-hub --config config/local-npu.json "$@"
