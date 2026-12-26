# Rankweft

Поиск по тексту на NPU. BGE-M3 находит похожие фрагменты, ранкер сортирует их по релевантности запросу.

Нужны AMD Ryzen AI с NPU XDNA2, интернет, `sudo` и около 50 ГБ свободного места. Включите NPU в BIOS, откройте терминал и введите `bash`.

## 1. Установите драйвер и программы

Выполните команды **только для своей системы**. С шага 2 они общие. При ошибке остановитесь и повторите неудачную команду после исправления.

### CachyOS и Arch Linux

```bash
sudo pacman -S --needed base-devel git git-lfs curl ca-certificates python uv rust \
  cmake ninja pkgconf boost openssl protobuf rapidjson json-c ncurses libdrm \
  elfutils opencl-headers ocl-icd pybind11 pciutils binutils patchelf zip unzip \
  linux-api-headers linux-firmware-amd
uv python install 3.12
```

Соберите XRT 2.27 и плагин. Если `xrt-smi examine` уже показывает XRT 2.27.0 и `NPU Strix`, переходите к шагу 2.

```bash
(
  set -e
  mkdir -p "$HOME/opt"
  cd "$HOME/opt"
  git clone https://github.com/amd/xdna-driver.git
  cd xdna-driver
  git checkout 8a5d53da974897260839f1592b1c8d436b361313
  git lfs install --local
  git submodule update --init --recursive
  cd xrt/build
  ./build.sh -npu -opt
  cd arch
  sed -i 's/^pkgver=.*/pkgver=202710.2.27.0/' PKGBUILD-xrt-base PKGBUILD-xrt-npu
  makepkg -Csi -p PKGBUILD-xrt-base
  makepkg -Csi -p PKGBUILD-xrt-npu

  cd "$HOME/opt/xdna-driver/build"
  ./build.sh -release -nokmod
  cd arch
  curl -fLo PKGBUILD-xrt-plugin https://raw.githubusercontent.com/craigchandler/ryzen-ai-arch/5eb7e6cf20aefedd8b2cd59030d45e0b39aea6d2/pkgbuild/PKGBUILD-xrt-plugin-amdxdna-intree
  sed -i 's/^pkgver=.*/pkgver=2.27.0/' PKGBUILD-xrt-plugin
  echo '937646e3e17a82f8e1d628bb5450b56c5a1dc6e87d79eddec673fe325bd02d89  PKGBUILD-xrt-plugin' \
    | sha256sum --check
  makepkg -Csi -p PKGBUILD-xrt-plugin
)
```

### Ubuntu 24.04

Проверьте версию ядра командой `uname -r`. Если она ниже 6.10, выполните `sudo apt update && sudo apt install linux-generic-hwe-24.04` и перезагрузитесь.

```bash
sudo apt update
sudo apt install -y git curl ca-certificates unzip zip patch python3.12 python3.12-venv \
  dkms "linux-headers-$(uname -r)" linux-firmware linux-libc-dev \
  libboost-filesystem1.74.0 libgomp1 libstdc++6
curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh
mkdir -p "$HOME/amd/drivers"
cd "$HOME/amd/drivers"
curl -fLO https://download.amd.com/opendownload/RyzenAI/1.9.0/RAI_1.9_Linux_NPU_XRT.zip
unzip -o RAI_1.9_Linux_NPU_XRT.zip
sudo apt install ./xrt_*-base.deb ./xrt_*-base-dev.deb ./xrt_*-npu.deb ./xrt_plugin.*-amdxdna.deb
```

## 2. Проверьте NPU

Перезагрузите компьютер. Откройте терминал и снова введите `bash`.

```bash
source /opt/xilinx/xrt/setup.sh
xrt-smi examine
ls -l /dev/accel/accel0
test -r /dev/accel/accel0 && test -w /dev/accel/accel0 && echo 'NPU OK'
```

Продолжайте после `NPU OK`. Если `accel0` нет, проверьте NPU в BIOS и драйвер. Если файл принадлежит группе `render`, а доступа нет, выполните `sudo usermod -aG render "$USER"`, выйдите из системы и войдите снова.

## 3. Установите Ryzen AI SDK

Архив занимает около 13 ГБ. Флаг `-a yes` принимает лицензию AMD. Запускайте установщик, если согласны с условиями.

```bash
export PATH="$HOME/.local/bin:$PATH"
export PATH="$(dirname "$(realpath "$(uv python find 3.12)")"):$PATH"
mkdir -p "$HOME/amd/sdk" "$HOME/opt"
cd "$HOME/amd/sdk"
curl -fL --retry 3 -C - -O https://download.amd.com/opendownload/RyzenAI/1.9.0/ryzen_ai-1.9.0.tgz
tar -xzf ryzen_ai-1.9.0.tgz
bash ./install_ryzen_ai.sh -a yes -p "$HOME/opt/ryzenai-venv"
uv pip install --python "$HOME/opt/ryzenai-venv/bin/python" 'flask>=3,<4' 'waitress>=3,<4'
```

## 4. Скачайте Rankweft и обе модели

```bash
git clone https://github.com/SMD1907/Rankweft.git "$HOME/opt/rankweft"
cd "$HOME/opt/rankweft"
if [[ -f /etc/arch-release && ! -e /usr/lib/libncurses.so.6 && -e /usr/lib/libncursesw.so.6 ]]; then
  mkdir -p "$HOME/opt/ryzenai-compat/lib"
  ln -s /usr/lib/libncursesw.so.6 "$HOME/opt/ryzenai-compat/lib/libncurses.so.6"
fi
./run-model-hub --check
```

Когда увидите `VitisAIExecutionProvider`, скачайте BGE-M3 и ранкер (около 4,6 ГБ).

```bash
./install.sh --download-fp32
.venv/bin/python -m scripts.prepare_reranker --download
```

## 5. Подготовьте модель для NPU

Выполните блок один раз. Он автоматически выберет XRT AIE2P для совместимого Strix Point на CachyOS и Arch. В остальных случаях он подготовит VitisAI.

```bash
(
  set -e
  cd "$HOME/opt/rankweft"
  npu=/sys/class/accel/accel0/device
  if [[ -f /etc/arch-release && $(cat "$npu/vbnv") == "NPU Strix" &&
        $(cat "$npu/device") == 0x17f0 && $(cat "$npu/fw_version") == 1.1.2.64 ]]; then
    export MLIR_AIE_VENV="$PWD/build/venv-aie"
    uv venv --python 3.12 "$MLIR_AIE_VENV"
    uv pip install --python "$MLIR_AIE_VENV/bin/python" aiofiles rich \
      'https://github.com/Xilinx/mlir-aie/releases/download/v1.4.5/mlir_aie-1.4.5-cp312-cp312-manylinux_2_35_x86_64.whl#sha256=db95882eac71a3990d51bae15fa11e07eb8bf8548ed3438ec30975f4c1a2392b'
    ./native/aie/build build/kernel
    ./scripts/build-xdna --short-plans --resident-program build/kernel --output build/next
    test -e bge-m3/bulk-defaults.json || echo '{"model":"bge-m3:cls1024"}' > bge-m3/bulk-defaults.json
    echo "XRT AIE2P OK"
  else
    .venv/bin/python -m scripts.prepare_long_profiles --length 512 --length 1024
    echo "VitisAI OK"
  fi
)
```

Дождитесь `XRT AIE2P OK` или `VitisAI OK`. После сборки оставьте проект в `~/opt/rankweft`.

## 6. Запустите сервер

**После перезагрузки нужен только этот шаг.** Выполняйте в Bash.

```bash
cd "$HOME/opt/rankweft"
if [[ -d build/next/resident ]]; then
  export RANKWEFT_XDNA_PROFILE="$PWD/build/next"
  export RANKWEFT_XDNA_RESIDENT="$RANKWEFT_XDNA_PROFILE/resident"
fi
./run-model-hub --config config/local-npu.json
```

Оставьте окно открытым. Должна появиться строка `API listening on http://127.0.0.1:8877`.

## 7. Проверьте поиск

Откройте **второй терминал**. Первый поиск может занять несколько минут.

```bash
cd "$HOME/opt/rankweft"
.venv/bin/python -m examples.search --url http://127.0.0.1:8877 --rerank
curl -fsS http://127.0.0.1:8877/v1/embeddings/health | python3 -c '
import json, sys
h = json.load(sys.stdin)
print("NPU OK" if h["location"] == "local" and h["npu_assignment"]["npu"] > 0 else "Проверьте NPU")
'
```

**Готово**, если видите результаты с `relevance_score` и строку `NPU OK`. Для остановки нажмите `Ctrl+C` в первом окне.

В тесте на Ryzen AI 9 365 с XRT AIE2P сервер обработал до **18 410 входных токенов/с** на текстах по 1024 токена.

---

[API](docs/api.md) · [Модели](docs/models.md) · [Замеры](docs/xdna-profiling.md) · [Архитектура](docs/architecture.md) · [Разработка](.github/CONTRIBUTING.md) · [Apache-2.0](LICENSE) · [Сторонние компоненты](docs/third-party.md) · [Безопасность](.github/SECURITY.md)
