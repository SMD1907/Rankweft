# XRT 2.27 на Arch Linux и CachyOS

Для [ускоренного BGE-M3](xdna.md) на Strix Point нужны совместимые XRT, плагин XDNA и Ryzen AI SDK. Ниже описана сборка для ядра со встроенным драйвером `amdxdna`. Для Ubuntu есть [установка AMD](install.md#amd-xdna2-на-ubuntu-2404).

Сначала выполните [подготовку Linux](install.md#linux). Убедитесь, что `/dev/accel/accel0` существует и доступен. Для проверки используйте `ls -l /dev/accel/accel0` и `journalctl -k -b | grep -i amdxdna`. Если `xrt-smi examine` уже показывает нужную версию XRT и NPU, переходите к SDK.

## XRT и плагин

Выполняйте сборку от обычного пользователя на обновлённой системе. Источники — [драйвер AMD](https://github.com/amd/xdna-driver) с подмодулем XRT и [рецепт плагина для штатного драйвера](https://github.com/craigchandler/ryzen-ai-arch/blob/main/pkgbuild/PKGBUILD-xrt-plugin-amdxdna-intree). Перед запуском `makepkg` проверьте рецепты. Сборка рассчитана на чистую систему без других пакетов XRT.

```bash
sudo pacman -S --needed base-devel git-lfs cmake ninja pkgconf boost openssl \
  protobuf rapidjson json-c ncurses libdrm elfutils opencl-headers ocl-icd \
  python-pybind11 pciutils binutils patchelf zip linux-api-headers
mkdir -p "$HOME/opt"
cd "$HOME/opt"
git clone https://github.com/amd/xdna-driver.git
cd xdna-driver
git checkout 8a5d53da974897260839f1592b1c8d436b361313
git lfs install --local
git submodule update --init --recursive
git -C xrt rev-parse HEAD
cd xrt/build
./build.sh -npu -opt
ls Release/xrt_*tar.gz
```

Для XRT `4f7d26105937680818e7cdc519205dcefbc3078a` нужны архивы `xrt_202710.2.27.0_--base.tar.gz` и `xrt_202710.2.27.0_--npu.tar.gz`. Команды задают эту версию в локальных рецептах сборки. При других именах сверьте ревизию и содержимое `Release`.

```bash
cd "$HOME/opt/xdna-driver/xrt/build/arch"
sed -i 's/^pkgver=.*/pkgver=202710.2.27.0/' PKGBUILD-xrt-base PKGBUILD-xrt-npu
makepkg -C -p PKGBUILD-xrt-base
sudo pacman -U ./xrt-base-202710.2.27.0-1-x86_64.pkg.tar.zst
makepkg -C -p PKGBUILD-xrt-npu
sudo pacman -U ./xrt-npu-202710.2.27.0-1-x86_64.pkg.tar.zst
cd "$HOME/opt/xdna-driver/build"
./build.sh -release -nokmod
ls Release/xrt_plugin.*amdxdna.tar.gz
git clone https://github.com/craigchandler/ryzen-ai-arch.git "$HOME/opt/ryzen-ai-arch"
cd arch
cp "$HOME/opt/ryzen-ai-arch/pkgbuild/PKGBUILD-xrt-plugin-amdxdna-intree" .
sed -i 's/^pkgver=.*/pkgver=2.27.0/' PKGBUILD-xrt-plugin-amdxdna-intree
cat PKGBUILD-xrt-plugin-amdxdna-intree
```

Флаг `-nokmod` собирает пользовательскую часть. Проверьте, что рецепт использует `xrt_plugin.2.27.0_-x86_64-amdxdna.tar.gz` из `build/Release`.

```bash
makepkg -C -p PKGBUILD-xrt-plugin-amdxdna-intree
sudo pacman -U ./xrt-plugin-amdxdna-intree-2.27.0-1-x86_64.pkg.tar.zst
source /opt/xilinx/xrt/setup.sh
xrt-smi examine
```

Если `xrt-smi` сообщает об отсутствии `libboost_filesystem.so` требуемой версии, проверьте `ldd /opt/xilinx/xrt/bin/unwrapped/xrt-smi`. После обновления Boost пересоберите XRT и плагин с установленными библиотеками.

## Ryzen AI SDK

Создайте каталог `mkdir -p "$HOME/amd"` и скачайте в него `ryzen_ai-1.9.0.tgz` из [раздела установки AMD](https://ryzenai.docs.amd.com/en/latest/linux.html). В Bash подготовьте Python для установщика.

```bash
uv python install 3.12
export PATH="$(dirname "$(realpath "$(uv python find 3.12)")"):$PATH"
python3.12 --version
```

Продолжите с [распаковки SDK](install.md#установка-sdk) и проверки `./run-model-hub --check`. Если загрузчик сообщает об отсутствии `libncurses.so.6`, проверьте наличие `/usr/lib/libncursesw.so.6`. Для совместимого ABI лаунчер поддерживает локальный каталог библиотек.

```bash
mkdir -p "$HOME/opt/ryzenai-compat/lib"
ln -s /usr/lib/libncursesw.so.6 "$HOME/opt/ryzenai-compat/lib/libncurses.so.6"
```

Для XRT AIE2P или Dynamic Dispatch установите Rust и Cargo командой `sudo pacman -S --needed rust` и перейдите к [сборке на Strix Point](install.md#ускорение-на-strix-point). Для [профилей VitisAI](install.md#профили-и-запуск-hub) достаточно SDK с `VitisAIExecutionProvider`.
