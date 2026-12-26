# CachyOS и Arch Linux. Быстрый запуск на NPU

Для AMD Ryzen AI Strix Point. Оставьте около 50 ГБ свободного места и включите NPU в BIOS. Откройте терминал, введите `bash` и выполняйте блоки по порядку. При ошибке исправьте причину и повторите только неудачную команду.

## 1. Проверьте NPU

```bash
cat /sys/class/accel/accel0/device/{vbnv,device,fw_version}
test -r /dev/accel/accel0 && test -w /dev/accel/accel0 && echo 'NPU OK'
```

Для режима XRT AIE2P нужны четыре строки.

```text
NPU Strix
0x17f0
1.1.2.64
NPU OK
```

Для другой прошивки после шага 5 перейдите к [Dynamic Dispatch](xdna.md#запуск-на-своём-компьютере). Если нет `NPU OK`, [проверьте доступ](troubleshooting.md#доступ-к-npu).

## 2. Установите программы

Проверьте, каких пакетов не хватает.

```bash
mapfile -t missing < <(pacman -T base-devel git git-lfs curl ca-certificates python uv rust \
  cmake ninja pkgconf boost openssl protobuf rapidjson json-c ncurses libdrm elfutils \
  opencl-headers ocl-icd pybind11 pciutils binutils patchelf zip unzip linux-api-headers linux-firmware-amd)
echo "Не хватает пакетов — ${#missing[@]}  ${missing[*]}"
```

Установите только недостающее.

```bash
if (( ${#missing[@]} )); then sudo pacman -S --needed "${missing[@]}"; fi
uv python find 3.12 --no-python-downloads || uv python install 3.12
```

## 3. Установите XRT 2.27

```bash
if [[ -f /opt/xilinx/xrt/setup.sh ]]; then source /opt/xilinx/xrt/setup.sh >/dev/null; fi
if command -v xrt-smi >/dev/null; then xrt-smi examine; else echo 'XRT не найден'; fi
```

Если `xrt-smi examine` уже показывает XRT 2.27.0 и `NPU Strix`, переходите к шагу 4. Для чистой системы соберите [драйвер AMD](https://github.com/amd/xdna-driver) и XRT.

```bash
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
```

Проверьте [рецепт сборки плагина](https://github.com/craigchandler/ryzen-ai-arch/blob/5eb7e6cf20aefedd8b2cd59030d45e0b39aea6d2/pkgbuild/PKGBUILD-xrt-plugin-amdxdna-intree).

```bash
cd "$HOME/opt/xdna-driver/build"
./build.sh -release -nokmod
cd arch
curl -fLo PKGBUILD-xrt-plugin https://raw.githubusercontent.com/craigchandler/ryzen-ai-arch/5eb7e6cf20aefedd8b2cd59030d45e0b39aea6d2/pkgbuild/PKGBUILD-xrt-plugin-amdxdna-intree
sed -i 's/^pkgver=.*/pkgver=2.27.0/' PKGBUILD-xrt-plugin
echo '937646e3e17a82f8e1d628bb5450b56c5a1dc6e87d79eddec673fe325bd02d89  PKGBUILD-xrt-plugin' | sha256sum --check &&
  makepkg -Csi -p PKGBUILD-xrt-plugin
source /opt/xilinx/xrt/setup.sh
xrt-smi examine
```

В списке устройств должна появиться строка `NPU Strix`.

## 4. Установите Python 3.12 и Ryzen AI SDK

```bash
export PATH="$HOME/.local/bin:$PATH"
sdk="$HOME/opt/ryzenai-venv"
if [[ -x "$sdk/bin/python" ]]; then
  uv pip list --python "$sdk/bin/python" | grep -Ei '^(onnxruntime-providers-ryzenai|flask|waitress) '
else
  echo 'SDK не найден'
fi
```

Если в списке есть `onnxruntime-providers-ryzenai 1.9.0`, **пропустите скачивание SDK**. Если версия другая или проверка завершилась ошибкой, не устанавливайте SDK поверх существующего окружения.

```bash
export PATH="$(dirname "$(realpath "$(uv python find 3.12)")"):$PATH"
python3.12 --version
```

Команды скачают [Ryzen AI Software 1.9](https://ryzenai.docs.amd.com/en/latest/linux.html) (около 13 ГБ). Флаг `-a yes` принимает лицензию AMD. Продолжайте, если согласны с ней.

```bash
mkdir -p "$HOME/amd/sdk" "$HOME/opt"
cd "$HOME/amd/sdk"
curl -fL --retry 3 -C - -O https://download.amd.com/opendownload/RyzenAI/1.9.0/ryzen_ai-1.9.0.tgz
tar -xzf ryzen_ai-1.9.0.tgz
bash ./install_ryzen_ai.sh -a yes -p "$HOME/opt/ryzenai-venv"
```

Если в списке уже есть `flask 3.x` и `waitress 3.x`, переходите к шагу 5. Иначе установите их.

```bash
uv pip install --python "$HOME/opt/ryzenai-venv/bin/python" 'flask>=3,<4' 'waitress>=3,<4'
```

## 5. Скачайте Rankweft и проверьте SDK

```bash
git clone https://github.com/SMD1907/Rankweft.git "$HOME/opt/rankweft"
cd "$HOME/opt/rankweft"
./run-model-hub --check
```

В списке должен быть `VitisAIExecutionProvider`. Если возникает ошибка `libncurses.so.6`, [исправьте пути библиотек](troubleshooting.md#библиотеки-на-cachyos) и повторите `./run-model-hub --check`.

## 6. Скачайте модели и соберите профиль NPU

```bash
./install.sh --download-fp32
.venv/bin/python -m scripts.prepare_reranker --download
```

Соберите быстрый профиль для текстов до 1024 токенов.

```bash
export MLIR_AIE_VENV="$PWD/build/venv-aie"
uv venv --python 3.12 "$MLIR_AIE_VENV"
uv pip install --python "$MLIR_AIE_VENV/bin/python" aiofiles rich \
  'https://github.com/Xilinx/mlir-aie/releases/download/v1.4.5/mlir_aie-1.4.5-cp312-cp312-manylinux_2_35_x86_64.whl#sha256=db95882eac71a3990d51bae15fa11e07eb8bf8548ed3438ec30975f4c1a2392b'
./native/aie/build build/kernel
./scripts/build-xdna --short-plans --resident-program build/kernel --output build/next
test -e bge-m3/bulk-defaults.json || echo '{"model":"bge-m3:cls1024"}' > bge-m3/bulk-defaults.json
```

Должна появиться папка `build/next/resident`. После сборки не перемещайте проект.

## 7. Запустите сервер

```bash
"$HOME/opt/rankweft/scripts/run-local-npu.sh"
```

Дождитесь `API listening on http://127.0.0.1:8877`. Оставьте это окно открытым.

## 8. Проверьте поиск

Выполните во втором терминале.

```bash
cd "$HOME/opt/rankweft"
.venv/bin/python -m examples.search --url http://127.0.0.1:8877 --rerank
```

Первый запрос может занять несколько минут. В ответе появятся найденные фрагменты с полем `relevance_score`. Для остановки нажмите `Ctrl+C` в первом окне.

Для автозапуска после остановки сервера выполните `systemctl --user enable --now "$HOME/opt/rankweft/config/systemd/rankweft-npu.service"`. [Проверка и управление службой](../README.md#8-запустите-сервер-в-фоне-через-systemd).

[Проверить длинный запрос](xdna-resident.md#проверка-и-откат) · [Измерить скорость](xdna-profiling.md) · [Решение проблем](troubleshooting.md)
