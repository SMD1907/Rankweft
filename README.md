# Rankweft

Rankweft — локальный HTTP-сервер для смыслового поиска на **NPU AMD Ryzen AI (XDNA2)**.

## Возможности

- **BGE-M3** превращает запросы и тексты до 1024 токенов в векторы из 1024 чисел. Ранкер сортирует результаты по релевантности.
- **18 410 входных токенов/с** в тесте на Ryzen AI 9 365. NPU выполнил все 24 блока энкодера через XRT AIE2P. Замер по HTTP после прогрева, без кэша, по 1024 токена на текст.
- **Локальный API** для эмбеддингов (`/v1/embeddings`, `/api/embed`) и ранжирования (`/v1/rerank`). В этой конфигурации тексты остаются на компьютере.
- **Автозапуск через systemd.** Модели загружаются по первому запросу и выгружаются через 5 минут простоя.
- **Генерация текста и OCR.** Для этих функций установите FastFlowLM отдельно.

## Установка на Linux

Для чистой системы нужны интернет, `sudo` и около 50 ГБ свободного места. Включите NPU в BIOS. Откройте терминал, введите `bash` и выполняйте команды в одном окне. При ошибке установки исправьте причину и повторите неудачную команду.

### 1. Проверьте драйвер и программы

Эти команды ничего не устанавливают.

```bash
source /etc/os-release
echo "$PRETTY_NAME, ядро $(uname -r)"
export PATH="$HOME/.local/bin:$PATH"
uv --version 2>/dev/null || echo 'Нет uv'
uv python find 3.12 --no-python-downloads 2>/dev/null || python3.12 --version 2>/dev/null || echo 'Нет Python 3.12'
if [[ -f /opt/xilinx/xrt/setup.sh ]]; then source /opt/xilinx/xrt/setup.sh >/dev/null; fi
if command -v xrt-smi >/dev/null; then xrt-smi examine; else echo 'XRT не найден'; fi
ls -l /dev/accel/accel0 2>/dev/null || echo 'Устройство NPU не найдено'
test -r /dev/accel/accel0 && test -w /dev/accel/accel0 && echo 'Доступ к NPU есть'
```

- Если `Device(s) Present` показывает NPU с архитектурой `aie2p`, драйвер работает. На Arch для быстрого профиля нужна XRT 2.27.0.
- Если `accel0` есть, но нет доступа, сначала исправьте права на шаге 2 и повторите проверку.
- Если `xrt-smi` сообщает `error while loading shared libraries`, проверьте `ldd /opt/xilinx/xrt/bin/unwrapped/xrt-smi | grep 'not found'`. Восстановите недостающие библиотеки и повторите проверку.

Выполните блоки **только для своей системы**. С шага 2 команды общие.

#### CachyOS и Arch Linux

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

**Если XRT 2.27.0 уже видит NPU, переходите к шагу 2.** Иначе соберите XRT и плагин.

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

#### Ubuntu 24.04

Если версия ядра ниже 6.10, выполните `sudo apt update && sudo apt install linux-generic-hwe-24.04`, перезагрузитесь и повторите проверку с начала шага 1.

Проверьте, каких пакетов не хватает.

```bash
missing=()
for pkg in git curl ca-certificates unzip zip patch python3 python3.12 python3.12-venv \
  dkms "linux-headers-$(uname -r)" linux-firmware linux-libc-dev libboost-filesystem1.74.0 libgomp1 libstdc++6
do
  [[ $(dpkg-query -W -f='${db:Status-Status}' "$pkg" 2>/dev/null) == installed ]] || missing+=("$pkg")
done
echo "Не хватает пакетов — ${#missing[@]}  ${missing[*]}"
```

Установите только недостающее.

```bash
if (( ${#missing[@]} )); then sudo apt update && sudo apt install -y "${missing[@]}"; fi
if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh; fi
```

**Если XRT уже видит NPU, переходите к шагу 2.** Иначе установите драйвер AMD.

```bash
mkdir -p "$HOME/amd/drivers"
cd "$HOME/amd/drivers"
curl -fLO https://download.amd.com/opendownload/RyzenAI/1.9.0/RAI_1.9_Linux_NPU_XRT.zip
unzip -o RAI_1.9_Linux_NPU_XRT.zip
sudo apt install ./xrt_*-base.deb ./xrt_*-base-dev.deb ./xrt_*-npu.deb ./xrt_plugin.*-amdxdna.deb
```

### 2. Проверьте доступ к NPU

После установки драйвера перезагрузитесь и снова откройте `bash`. Если драйвер уже работал и вы видели `Доступ к NPU есть`, переходите к шагу 3.

```bash
source /opt/xilinx/xrt/setup.sh >/dev/null
xrt-smi examine
ls -l /dev/accel/accel0
test -r /dev/accel/accel0 && test -w /dev/accel/accel0 && echo 'NPU OK'
```

Продолжайте, когда `xrt-smi` видит NPU и есть строка `NPU OK`. Если `accel0` нет, проверьте NPU в BIOS и драйвер. Если файл принадлежит группе `render`, а доступа нет, выполните `sudo usermod -aG render "$USER"`, выйдите из системы и войдите снова.

### 3. Проверьте Ryzen AI SDK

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

Если SDK отсутствует, скачайте архив (около 13 ГБ). Флаг `-a yes` принимает лицензию AMD. Запускайте установщик, если согласны с условиями.

```bash
export PATH="$(dirname "$(realpath "$(uv python find 3.12)")"):$PATH"
mkdir -p "$HOME/amd/sdk" "$HOME/opt"
cd "$HOME/amd/sdk"
curl -fL --retry 3 -C - -O https://download.amd.com/opendownload/RyzenAI/1.9.0/ryzen_ai-1.9.0.tgz
tar -xzf ryzen_ai-1.9.0.tgz
bash ./install_ryzen_ai.sh -a yes -p "$HOME/opt/ryzenai-venv"
```

Если в списке уже есть `flask 3.x` и `waitress 3.x`, переходите к шагу 4. Иначе установите их.

```bash
uv pip install --python "$HOME/opt/ryzenai-venv/bin/python" 'flask>=3,<4' 'waitress>=3,<4'
```

### 4. Скачайте Rankweft и обе модели

```bash
test -d "$HOME/opt/rankweft" || git clone https://github.com/SMD1907/Rankweft.git "$HOME/opt/rankweft"
cd "$HOME/opt/rankweft"
if [[ -f /etc/arch-release && ! -e /usr/lib/libncurses.so.6 && -e /usr/lib/libncursesw.so.6 ]]; then
  mkdir -p "$HOME/opt/ryzenai-compat/lib"
  compat="$HOME/opt/ryzenai-compat/lib/libncurses.so.6"
  test -e "$compat" || ln -s /usr/lib/libncursesw.so.6 "$compat"
fi
./run-model-hub --check
```

Когда увидите `VitisAIExecutionProvider`, скачайте BGE-M3 и ранкер (около 4,6 ГБ). Если ранкер уже скачан, уберите `--download`.

```bash
./install.sh --download-fp32
.venv/bin/python -m scripts.prepare_reranker --download
```

### 5. Подготовьте модель для NPU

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

### 6. Запустите сервер

```bash
"$HOME/opt/rankweft/scripts/run-local-npu.sh"
```

Дождитесь `API listening on http://127.0.0.1:8877`. Оставьте окно открытым до конца проверки.

### 7. Проверьте поиск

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

**Поиск работает**, если видите результаты с `relevance_score` и строку `NPU OK`.

### 8. Запустите сервер в фоне через systemd

В первом окне нажмите **Ctrl+C**, чтобы освободить порт `8877`. Для автозапуска выполните команды без `sudo`.

```bash
systemctl --user enable --now "$HOME/opt/rankweft/config/systemd/rankweft-npu.service"
systemctl --user is-active rankweft-npu.service
curl -fs --retry 10 --retry-connrefused --retry-delay 1 http://127.0.0.1:8877/api/version || echo 'Проверьте журнал службы'
```

Должны появиться `active` и ответ с `"product":"Rankweft"`. Теперь терминал можно закрыть. Сервер запустится сам при следующем входе. Шаг 6 больше не нужен.

| Действие | Команда |
|---|---|
| Проверить состояние | `systemctl --user status rankweft-npu.service` |
| Посмотреть ошибки | `journalctl --user -u rankweft-npu.service -n 50 --no-pager` |
| Перезапустить после исправления | `systemctl --user restart rankweft-npu.service` |
| Остановить и отключить автозапуск | `systemctl --user disable --now rankweft-npu.service` |

Для работы **до входа в систему и после выхода** выполните `sudo loginctl enable-linger "$USER"`. Это касается всех пользовательских служб. Отмена — `sudo loginctl disable-linger "$USER"`.

---

[API](docs/api.md) · [Модели](docs/models.md) · [Замеры](docs/xdna-profiling.md) · [Архитектура](docs/architecture.md) · [Разработка](.github/CONTRIBUTING.md) · [Apache-2.0](LICENSE) · [Сторонние компоненты](docs/third-party.md) · [Безопасность](.github/SECURITY.md)
