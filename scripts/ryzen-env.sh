# Sourced by both Linux launchers with the chosen SDK interpreter.
rankweft_ryzen_environment() {
  local venv="$1" python="$1/bin/python" xrt compat site pylib paths
  xrt="${XILINX_XRT:-/opt/xilinx/xrt}"
  compat="${RYZENAI_COMPAT_DIR:-$HOME/opt/ryzenai-compat/lib}"
  if [[ -r "$xrt/setup.sh" ]]; then
    set +u
    source "$xrt/setup.sh" >/dev/null
    set -u
  fi
  export XILINX_XRT="$xrt" RYZEN_AI_INSTALLATION_PATH="$venv"
  export PATH="$xrt/bin:$PATH"
  site="$("$python" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"
  pylib="$("$python" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR") or "")')"
  paths="$xrt/lib:$xrt/lib64:$site/voe/lib:$site/onnxruntime/capi"
  paths="$paths:$venv/deployment/lib:$venv/onnxruntime/lib:$compat"
  [[ -z "$pylib" ]] || paths="$paths:$pylib"
  export LD_LIBRARY_PATH="$paths${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}
