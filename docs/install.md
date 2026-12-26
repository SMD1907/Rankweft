# Установка с нуля

| Задача | Платформа | Что запустить |
|---|---|---|
| Векторы BGE-M3, поиск в памяти | [Linux](#linux), [Windows x64](#windows), [macOS на Apple Silicon](#macos) | CPU, `127.0.0.1:8766` |
| Векторы и ранжирование | [Linux с AMD XDNA2](#amd-xdna2-на-ubuntu-2404) | Hub с VitisAI, `127.0.0.1:8767` |
| Ускоренный `cls1024` | [Strix Point](#ускорение-на-strix-point) | Rust с Dynamic Dispatch или XRT |
| Векторы на NVIDIA | [Windows с CUDA](windows-cuda.md) | Hub с CUDA, `127.0.0.1:8767` |
| Генерация и OCR | [Linux с FLM или ROCm](#генерация-и-ocr) | Дополнительные модели Hub |

Для первой установки нужен интернет. [uv](https://docs.astral.sh/uv/getting-started/installation/) загружает Python 3.12. [Загрузчик](../scripts/download_bge.py) получает токенизатор и ONNX из Hugging Face. На каждую модель BGE нужно около 2,3 ГБ плюс место для окружения, профилей и кэша. После загрузки BGE работает локально.

## Linux

В Bash на Ubuntu или Debian установите Git, curl и библиотеки CPU.

```bash
sudo apt update
sudo apt install -y git curl ca-certificates libgomp1 libstdc++6
curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

На Fedora подойдут `sudo dnf install git curl ca-certificates libgomp libstdc++ uv`, на Arch Linux — `sudo pacman -S --needed git curl ca-certificates libgomp libstdc++ uv`. Дальше команды общие.

```bash
git clone https://github.com/SMD1907/Rankweft.git "$HOME/opt/rankweft"
cd "$HOME/opt/rankweft"
./install.sh --download-cpu
```

Для [Hub на NPU](#amd-xdna2-на-ubuntu-2404) переходите к установке AMD. Для CPU запустите сервер.

```bash
NPU_SERVICE=embeddings EMBEDDING_BACKEND=cpu ./run-npu-server
```

Во втором терминале выполните [проверку](#проверка-cpu). Если порт занят, добавьте `NPU_PORT=8876` перед командой запуска и замените порт в проверке. Для повторного запуска достаточно команды сервера из корня проекта. При прерванной загрузке повторите `./install.sh --download-cpu`. С готовыми весами `./install.sh` устанавливает только зависимости. При ошибке `Incomplete … download` проверьте доступ к Hugging Face и повторите загрузку.

## Windows

В PowerShell установите [Git](https://git-scm.com/install/windows), [uv](https://docs.astral.sh/uv/getting-started/installation/) и [библиотеки Visual C++ x64](https://aka.ms/vc14/vc_redist.x64.exe).

```powershell
winget install -e --id Git.Git
winget install -e --id astral-sh.uv
winget install -e --id Microsoft.VCRedist.2015+.x64
```

Откройте новый PowerShell.

```powershell
git clone https://github.com/SMD1907/Rankweft.git "$HOME\Rankweft"
Set-Location "$HOME\Rankweft"
```

Для NVIDIA продолжите с [установки CUDA](windows-cuda.md). Для CPU выполните команды ниже.

```powershell
uv sync --locked --group cpu --python 3.12
.\.venv\Scripts\python.exe -m scripts.download_bge cpu
$env:NPU_SERVICE = "embeddings"
$env:EMBEDDING_BACKEND = "cpu"
$env:NPU_PORT = "8766"
.\.venv\Scripts\python.exe -m hub_runtime.standalone
```

После сообщения `[server] HTTP` проверьте во втором PowerShell.

```powershell
Set-Location "$HOME\Rankweft"
Invoke-RestMethod http://127.0.0.1:8766/v1/embeddings/health
.\.venv\Scripts\python.exe -m examples.search --url http://127.0.0.1:8766
```

## macOS

В [uv.lock](../uv.lock) для ONNX Runtime есть сборка под macOS 14+ на Apple Silicon. Установите Git командой `xcode-select --install` и дождитесь завершения установки инструментов Apple.

```bash
curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/SMD1907/Rankweft.git "$HOME/opt/rankweft"
cd "$HOME/opt/rankweft"
uv sync --locked --group cpu --python 3.12
.venv/bin/python -m scripts.download_bge cpu
NPU_SERVICE=embeddings EMBEDDING_BACKEND=cpu NPU_PORT=8766 .venv/bin/python -m hub_runtime.standalone
```

## Проверка CPU

После сообщения `[server] HTTP` откройте второй терминал на Linux или macOS.

```bash
cd "$HOME/opt/rankweft"
curl -fsS http://127.0.0.1:8766/v1/embeddings/health
.venv/bin/python -m examples.search --url http://127.0.0.1:8766
```

Ожидаются `status=ok`, `backend=cpu` и три фрагмента в порядке убывания `cosine`. Ctrl+C в первом терминале останавливает сервер. При повторном запуске на Windows или macOS достаточно снова задать переменные окружения и запустить `hub_runtime.standalone`. [Порты, ограничения и параметры очереди](standalone.md).

## AMD XDNA2 на Ubuntu 24.04

Начните с [подготовки Linux](#linux), включая `./install.sh --download-cpu`. Этот граф FP32 служит исходником для профилей Hub. Флаг `--download-npu` относится к [отдельному серверу](standalone.md).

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

### Профили и запуск Hub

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

## Ускорение на Strix Point

Для `bge-m3:cls1024` проверены XRT 2.27.0, AMD Dynamic Dispatch 1.9, Rust от 1.88 с Cargo и компилятор C++20. Версия XRT в комплекте драйверов AMD 1.9 для Ubuntu — 2.26. Для Arch Linux и CachyOS доступна [сборка XRT 2.27 и плагина XDNA](xdna-linux.md). На Ubuntu с совместимой версией XRT установите компиляторы и [rustup](https://rustup.rs/).

```bash
sudo apt install -y build-essential binutils cmake
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"
rustc --version
cargo --version
```

- [Dynamic Dispatch](xdna.md) использует `./scripts/build-xdna` и переменную `RANKWEFT_XDNA_PROFILE`.
- [XRT AIE2P](xdna-resident.md) выполняет все 24 блока энкодера за один вызов на входах длиной 577–1024. Нужны прошивка `1.1.2.64`, Peano 22, MLIR-AIE 1.4.5 и заголовки SDK. Инструкция включает сборку программы, экспорт весов и проверку качества.

## Генерация и OCR

Для Hub без BGE установите системный Python 3 (`sudo apt install python3` на Ubuntu) и выполните [установку Linux](#linux) с `./install.sh` без скачивания весов. Скопируйте `config/model-hub.example.json` в `model-hub.json` и задайте `server.runtime` значение `uv`. При использовании BGE на NPU оставьте `sdk`.

- **FastFlowLM**. Установите [FLM для Linux](https://github.com/ROCm/FastFlowLM/blob/main/docs/linux-getting-started.md) под свой драйвер. Убедитесь, что `flm` доступен в `PATH`. Скачайте нужную модель командой `flm pull qwen3vl-it:4b` или `flm pull minicpm-ocr:1.0`.
- **PaddleOCR-VL**. Для Radeon 880M с доступом к `/dev/kfd` и `/dev/dri/renderD*` запустите `./scripts/install-paddle-rocm.sh` и включите [секцию Paddle](pdf-formulas.md#paddleocr-в-model-hub-на-radeon-880m).

Запустите `./run-model-hub` и проверьте `curl -fsS http://127.0.0.1:8767/v1/models`. Примеры [генерации](api.md#генерация) и [извлечения формул](pdf-formulas.md) используют разные модели. Для чтения текстового слоя PDF на Ubuntu установите `sudo apt install poppler-utils`.
