# Ubuntu 24.04. Установка на NPU

Для AMD Ryzen AI с XDNA2. Нужны интернет и около 50 ГБ свободного места под SDK и модели. Для [CachyOS и Arch Linux](xdna-linux.md) команды другие.

## 1. Установите программы

Включите NPU в BIOS. В терминале Bash выполните `uname -r`. Если версия ядра ниже 6.10, установите `sudo apt install linux-generic-hwe-24.04` и перезагрузитесь.

```bash
sudo apt update
sudo apt install -y git curl ca-certificates unzip zip patch python3.12 python3.12-venv \
  dkms "linux-headers-$(uname -r)" linux-firmware linux-libc-dev \
  libboost-filesystem1.74.0 libgomp1 libstdc++6
curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh
```

## 2. Установите драйвер AMD

```bash
mkdir -p "$HOME/amd/drivers"
cd "$HOME/amd/drivers"
curl -fLO https://download.amd.com/opendownload/RyzenAI/1.9.0/RAI_1.9_Linux_NPU_XRT.zip
unzip -o RAI_1.9_Linux_NPU_XRT.zip
sudo apt install ./xrt_*-base.deb ./xrt_*-base-dev.deb ./xrt_*-npu.deb ./xrt_plugin.*-amdxdna.deb
```

**Перезагрузите компьютер.** Снова откройте Bash и проверьте драйвер.

```bash
source /opt/xilinx/xrt/setup.sh
xrt-smi examine
test -r /dev/accel/accel0 && test -w /dev/accel/accel0 && echo 'NPU OK'
```

Должны появиться устройство NPU и строка `NPU OK`. Если нет, [проверьте доступ](troubleshooting.md#доступ-к-npu).

## 3. Установите Ryzen AI SDK

Команды скачают [Ryzen AI Software 1.9](https://ryzenai.docs.amd.com/en/latest/linux.html) (около 13 ГБ). Флаг `-a yes` принимает лицензию AMD. Продолжайте, если согласны с ней.

```bash
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$HOME/amd/sdk" "$HOME/opt"
cd "$HOME/amd/sdk"
curl -fL --retry 3 -C - -O https://download.amd.com/opendownload/RyzenAI/1.9.0/ryzen_ai-1.9.0.tgz
tar -xzf ryzen_ai-1.9.0.tgz
bash ./install_ryzen_ai.sh -a yes -p "$HOME/opt/ryzenai-venv"
uv pip install --python "$HOME/opt/ryzenai-venv/bin/python" 'flask>=3,<4' 'waitress>=3,<4'
```

## 4. Скачайте Rankweft

```bash
git clone https://github.com/SMD1907/Rankweft.git "$HOME/opt/rankweft"
cd "$HOME/opt/rankweft"
./run-model-hub --check
```

В списке должен быть `VitisAIExecutionProvider`. Если его нет, [проверьте окружение SDK](troubleshooting.md).

## 5. Скачайте обе модели

```bash
./install.sh --download-fp32
.venv/bin/python -m scripts.prepare_long_profiles --length 512 --length 1024
.venv/bin/python -m scripts.prepare_reranker --download
```

Эти команды готовят BGE-M3 и ранкер для NPU. Если ранкер уже скачан, уберите `--download` из последней команды.

## 6. Запустите сервер

```bash
cd "$HOME/opt/rankweft"
./run-model-hub --config config/local-npu.json
```

Дождитесь `API listening on http://127.0.0.1:8877`. Оставьте это окно открытым.

## 7. Проверьте поиск

Выполните во втором терминале.

```bash
cd "$HOME/opt/rankweft"
.venv/bin/python -m examples.search --url http://127.0.0.1:8877 --rerank
```

Первый запрос может занять несколько минут. В ответе появятся найденные фрагменты с полем `relevance_score`. Для остановки нажмите `Ctrl+C` в первом окне.

[Проверить работу NPU](models.md#подготовка-и-выполнение-с-vitisai) · [Автозапуск](model-hub.md#автозапуск) · [Решение проблем](troubleshooting.md)

## Генерация и OCR

Для поиска эти компоненты не требуются.

- [FastFlowLM](https://github.com/ROCm/FastFlowLM/blob/main/docs/linux-getting-started.md) — после установки выполните `flm pull qwen3vl-it:4b` или `flm pull minicpm-ocr:1.0`. [Запуск через Hub](model-hub.md#генерация-и-ocr-через-flm).
- [PaddleOCR-VL на Radeon 880M](pdf-formulas.md#paddleocr-в-model-hub-на-radeon-880m) — выполните `./scripts/install-paddle-rocm.sh` и включите Paddle в настройках Hub.
- Для чтения текстового слоя PDF установите `sudo apt install poppler-utils`.
