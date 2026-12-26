# Установка на AMD XDNA2 с нуля

Rankweft запускает BGE-M3 на NPU под Linux. Во всех трёх режимах API принимает `bge-m3:cls1024`. [Локальный конфиг](../config/local-npu.json) отключает удалённый сервер и кэш векторов.

| Движок | Когда выбирать | HTTP на 1024 токенах |
|---|---|---:|
| [XRT AIE2P](#ускорение-на-strix-point) | Strix Point, XRT 2.27.0, прошивка `1.1.2.64`. Все 24 блока за один вызов | 15 454–18 410 токенов/с |
| [AMD Dynamic Dispatch](xdna.md) | Strix Point с SDK 1.9, без сборки ядра AIE2P | 10 707 токенов/с |
| [VitisAI](#профили-и-запуск-hub) | Стандартный путь через AMD ONNX Runtime. Поддерживает также `cls512` и ранкер | 2 385 токенов/с |

[Условия замеров](npu-benchmarks.md) — Ryzen AI 9 365, 720 разных текстов, после прогрева. У режимов различаются настройки питания. В комбинированном режиме XRT принимает 577–1024 токена, AMD Dynamic Dispatch обрабатывает более короткие входы на том же NPU.

## Linux

Для первой установки нужны Bash, доступ к GitHub, PyPI, AMD и Hugging Face. Веса BGE-M3 и ранкера занимают около 2,3 ГБ каждые. Кроме них понадобится место для SDK, окружений и кэша компиляции.

На Ubuntu 24.04 установите Git, curl и [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
sudo apt update
sudo apt install -y git curl ca-certificates libgomp1 libstdc++6 python3
curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

На Arch Linux и CachyOS установите `sudo pacman -S --needed git curl ca-certificates libgomp libstdc++ python uv`. Дальше команды общие.

```bash
git clone https://github.com/SMD1907/Rankweft.git "$HOME/opt/rankweft"
cd "$HOME/opt/rankweft"
./install.sh --download-fp32
```

`--download-fp32` скачивает токенизатор и исходные веса для всех трёх движков Hub. Отдельная `.venv` нужна для подготовки графов и проверки точности. Лаунчер запускает Hub из AMD SDK. Флаг `--download-npu` выбирает другой статический граф для [отдельного сервера](standalone.md).

Если загрузка прервалась, проверьте доступ к Hugging Face и повторите ту же команду. При наличии готовых весов `./install.sh` устанавливает только инструменты. Для весов вне проекта укажите `NPU_EMBEDDING_DIR` перед установкой и перед запуском.

**Дальше** — [XRT 2.27 на Arch Linux и CachyOS](xdna-linux.md) или [драйвер AMD на Ubuntu](#amd-xdna2-на-ubuntu-2404). Если драйвер и SDK уже установлены, проверьте `./run-model-hub --check` и выберите [XRT или DD](#ускорение-на-strix-point) либо [VitisAI](#профили-и-запуск-hub).

## AMD XDNA2 на Ubuntu 24.04

### Драйвер и SDK

Для [Ryzen AI Software 1.9](https://ryzenai.docs.amd.com/en/latest/linux.html) нужны поддерживаемый процессор с включённым NPU, Ubuntu 24.04 x86-64, ядро от 6.10 и Python 3.12. AMD рекомендует 64 ГБ ОЗУ. Проверьте ядро командой `uname -r`. Если требуется обновление, установите `linux-generic-hwe-24.04` и перезагрузитесь до установки драйвера.

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv dkms "linux-headers-$(uname -r)" \
  linux-firmware linux-libc-dev libboost-filesystem1.74.0 patch zip unzip
```

Скачайте на [странице AMD](https://ryzenai.docs.amd.com/en/latest/linux.html) **Ryzen AI Linux Drivers** и **Ryzen AI Software Installer** для версии 1.9. Распакуйте четыре пакета драйвера в отдельный каталог `$HOME/amd/drivers`. Поместите `ryzen_ai-1.9.0.tgz` в `$HOME/amd`. Для новой установки выполните команды ниже. При уже работающем XRT начните с проверки устройства.

```bash
cd "$HOME/amd/drivers"
sudo apt install ./xrt_*-base.deb ./xrt_*-base-dev.deb ./xrt_*-npu.deb ./xrt_plugin.*-amdxdna.deb
```

После перезагрузки проверьте доступ под пользователем, который запустит Hub.

```bash
source /opt/xilinx/xrt/setup.sh
xrt-smi examine
ls -l /dev/accel/accel0
test -r /dev/accel/accel0 && test -w /dev/accel/accel0 && echo 'NPU OK'
```

В списке устройств должен появиться NPU. Если у устройства группа `render` и для неё разрешены чтение и запись, а пользователь в неё не входит, выполните `sudo usermod -aG render "$USER"` и войдите в систему заново.

### Установка SDK

Прочитайте условия AMD перед запуском установщика. Флаг `-a yes` принимает их. Установщик создаёт отдельное окружение и предупреждает, если на диске меньше 50 ГБ свободного места. В него добавляются веб-зависимости Hub. Обычный `onnxruntime` из PyPI заменяет файлы провайдера AMD, поэтому держите его в проектной `.venv`.

```bash
mkdir -p "$HOME/amd/sdk" "$HOME/opt"
tar -xzf "$HOME/amd/ryzen_ai-1.9.0.tgz" -C "$HOME/amd/sdk"
cd "$HOME/amd/sdk"
bash ./install_ryzen_ai.sh -a yes -p "$HOME/opt/ryzenai-venv"
cd "$HOME/opt/rankweft"
sdk="$HOME/opt/ryzenai-venv/bin/python"
uv pip install --python "$sdk" 'flask>=3,<4' 'waitress>=3,<4'
"$sdk" -c 'import numpy, transformers, flask, waitress'
./run-model-hub --check
```

В списке нужен `VitisAIExecutionProvider`. При другом пути задайте `RYZEN_AI_INSTALLATION_PATH` равным каталогу окружения SDK. Лаунчер сам настраивает пути библиотек. [Диагностика](troubleshooting.md).

## Ускорение на Strix Point

Для `bge-m3:cls1024` проверены XRT 2.27.0, AMD Dynamic Dispatch 1.9, Rust от 1.88 с Cargo и компилятор C++20. Версия XRT в комплекте драйверов AMD 1.9 для Ubuntu — 2.26. Для Arch Linux и CachyOS доступна [сборка XRT 2.27 и плагина XDNA](xdna-linux.md). На Ubuntu с совместимой версией XRT установите компиляторы и [rustup](https://rustup.rs/).

```bash
sudo apt install -y build-essential binutils cmake
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"
rustc --version
cargo --version
```

В каталоге `$HOME/opt/rankweft` выберите один вариант сборки.

- **XRT AIE2P**. [Соберите ядро и профиль](xdna-resident.md#сборка) с Peano 22, MLIR-AIE 1.4.5 и заголовками SDK. Затем [запустите Hub и проверьте длинный вход](../README.md#запуск-на-npu). Это режим замера 18 410 токенов/с.
- **Dynamic Dispatch**. Выполните `./scripts/build-xdna`, затем [запустите Hub с профилем DD](xdna.md#запуск-на-своём-компьютере). Сборка MLIR-AIE для этого режима не нужна.

Оба варианта используют `config/local-npu.json` и порт 8877. Запрашивайте `bge-m3:cls1024` явно. Для ранжирования можно отдельно подготовить ранкер командой `.venv/bin/python -m scripts.prepare_reranker --download`. Для `cls512` нужен экспорт VitisAI.

### Проверка XRT

В [примере из README](../README.md#запуск-на-npu) строка `" data"` даёт один токен на повтор. Два служебных токена дополняют 1022 повтора до 1024. Это проверка маршрута одного запроса. Для измерения скорости используйте [разные тексты](xdna-profiling.md).

Ожидаются `location=local`, `XRT AIE2P` в `providers`, `npu_assignment.npu=24` и увеличение `model_status.xdna.full` в `/api/status`. Для длины 577–1023 растёт `resident_masked`. Если порт занят, добавьте `--port 8878` к команде запуска и укажите тот же порт в клиенте. Для остановки нажмите Ctrl+C.

## Профили и запуск Hub

Для VitisAI экспортируйте два статических профиля, подготовьте ранкер и запустите Hub на `127.0.0.1:8767`. Выполняйте команды в терминале без переменных `RANKWEFT_XDNA_PROFILE` и `RANKWEFT_XDNA_RESIDENT`.

```bash
cd "$HOME/opt/rankweft"
.venv/bin/python -m scripts.prepare_long_profiles --length 512 --length 1024
.venv/bin/python -m scripts.prepare_reranker --download
cp -n config/model-hub.example.json model-hub.json
chmod 600 model-hub.json
./run-model-hub
```

Без ранжирования пропустите `prepare_reranker` и опцию `--rerank` ниже. Для готовых весов ранкера выполните `prepare_reranker` без `--download`. При незавершённой загрузке укажите новый каталог через `--model-dir` и в `reranker.model_dir`. Если порт занят, запустите `./run-model-hub --port 8877` и укажите новый адрес в `curl` и `examples.search --url`.

В другом терминале проверьте обе модели. Первая компиляция может занять несколько минут.

```bash
cd "$HOME/opt/rankweft"
curl -fsS http://127.0.0.1:8767/api/status
.venv/bin/python -m examples.search --rerank
curl -fsS http://127.0.0.1:8767/v1/embeddings/health
curl -fsS http://127.0.0.1:8767/v1/rerank/health
```

В результатах поиска появится `relevance_score`. У эмбеддера проверьте `location=local` и `npu_assignment.npu > 0`, у ранкера — `npu_assigned=true`. До первого запроса к модели её health может вернуть 503. [Настройки Hub и автозапуск](model-hub.md).

## Генерация и OCR

Для Hub без BGE установите системный Python 3 (`sudo apt install python3` на Ubuntu) и выполните [установку Linux](#linux) с `./install.sh` без скачивания весов. Скопируйте `config/model-hub.example.json` в `model-hub.json` и задайте `server.runtime` значение `uv`. При использовании BGE на NPU оставьте `sdk`.

- **FastFlowLM**. Установите [FLM для Linux](https://github.com/ROCm/FastFlowLM/blob/main/docs/linux-getting-started.md) под свой драйвер. Убедитесь, что `flm` доступен в `PATH`. Скачайте нужную модель командой `flm pull qwen3vl-it:4b` или `flm pull minicpm-ocr:1.0`.
- **PaddleOCR-VL**. Для Radeon 880M с доступом к `/dev/kfd` и `/dev/dri/renderD*` запустите `./scripts/install-paddle-rocm.sh` и включите [секцию Paddle](pdf-formulas.md#paddleocr-в-model-hub-на-radeon-880m).

Запустите `./run-model-hub` и проверьте `curl -fsS http://127.0.0.1:8767/v1/models`. Примеры [генерации](api.md#генерация) и [извлечения формул](pdf-formulas.md) используют разные модели. Для чтения текстового слоя PDF на Ubuntu установите `sudo apt install poppler-utils`.
