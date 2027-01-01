# Rankweft

Rankweft — локальный HTTP-сервер для смыслового поиска на **NPU AMD Ryzen AI (XDNA2)**. Он превращает тексты в векторы с помощью BGE-M3 и ранжирует найденные документы по запросу.

**18 410 входных токенов/с** при вычислении векторов на Ryzen AI 9 365 с XRT AIE2P. В [тесте по HTTP](docs/xdna-profiling.md) сервер обработал 720 разных текстов по 1024 токена за 40,05 с после прогрева, без кэша векторов. Для каждого текста NPU выполнил все 24 блока энкодера BGE-M3 за одну команду XRT.

[Как измерить скорость](#как-измерить-скорость) · [Результаты для разной длины текста и нагрузки](docs/xdna-profiling.md#скорость-по-длине-входа) · [Исходные замеры](benchmarks/results/xdna-resident-2026-12-26.json)

## Установка на Linux

Инструкция рассчитана на **XRT AIE2P** под Linux x86-64 с NPU Strix Point. Сначала проверьте совместимость на шаге 1. Если NPU или прошивка отличаются, посмотрите [инструкцию для VitisAI](docs/xdna-linux.md) и [замеры для этого режима](docs/npu-benchmarks.md).

### Что нужно установить

| Компонент | Для чего нужен | Где взять |
|---|---|---|
| **Драйвер `amdxdna`, прошивка, XRT и плагин NPU** | Доступ к устройству. Для сборки нужны заголовки и библиотеки XRT, для `xrt-smi` нужна совместимая сборка Boost | [Пакеты AMD для Linux](https://ryzenai.docs.amd.com/en/latest/linux.html#install-npu-drivers) или [исходники драйвера и XRT](https://github.com/amd/xdna-driver#linux-compilation-and-installation) |
| **Bash, Python с модулем `venv`, uv, GNU Coreutils** | Установка зависимостей, создание окружений и проверка SHA-256 | Пакеты дистрибутива и [инструкция для uv](https://docs.astral.sh/uv/getting-started/installation/) |
| **Ryzen AI SDK** | VitisAI, Dynamic Dispatch, компилятор Peano, заголовки AIE и `xclbinutil` | [Ryzen AI Software для Linux](https://ryzenai.docs.amd.com/en/latest/linux.html#install-ryzen-ai-software) |
| **Rust от 1.88, Cargo, g++ с C++20, `ar`** | Сборка исполняемого файла Rankweft для работы с NPU | [rustup](https://rustup.rs/), компилятор C++ из GCC и пакет binutils |
| **MLIR-AIE, aiofiles, rich** | Сборка программы для ядер NPU | [Релизы MLIR-AIE](https://github.com/Xilinx/mlir-aie/releases). Установите в отдельное окружение на шаге 5 |

`./rankweft install` устанавливает зависимости самого сервера. Драйвер, SDK и инструменты сборки установите отдельно. Git понадобится только для клонирования репозитория.

Для первого запуска нужен интернет. Веса BGE-M3 и ранкера вместе занимают около 4,6 ГБ. Для профиля XRT понадобится ещё около 715 МиБ сверх исходных весов. Во время сборки и теста оставьте не менее 4 ГиБ доступной оперативной памяти.

### 1. Установите драйвер и проверьте NPU

Включите NPU в BIOS. Установите драйвер, прошивку и XRT для своего ядра Linux. В комплекте AMD выберите пакеты `base`, `base-dev`, `npu` и плагин `amdxdna`. Если установщик потребует перезагрузки, выполните её до проверки.

Откройте Bash от имени пользователя, который будет запускать сервер. Укажите полный путь к каталогу XRT с подкаталогами `bin`, `include` и `lib`.

```bash
if [[ -z "${XILINX_XRT:-}" ]]; then read -r -p 'Путь к XRT: ' XILINX_XRT; fi
export XILINX_XRT
export PATH="$XILINX_XRT/bin:$PATH"
(
  if [[ -f "$XILINX_XRT/setup.sh" ]]; then source "$XILINX_XRT/setup.sh" >/dev/null; fi
  xrt-smi examine
)
```

В выводе `xrt-smi` найдите устройство с архитектурой `aie2p`. Если утилита сообщает `error while loading shared libraries`, [проверьте зависимости XRT](docs/troubleshooting.md#зависимости-xrt-smi). Отдельно проверьте доступ к устройству и версию прошивки.

```bash
test -r /dev/accel/accel0 && test -w /dev/accel/accel0 && echo 'NPU OK'
cat /sys/class/accel/accel0/device/{vbnv,device,fw_version}
```

Если нет строки `NPU OK`, [проверьте драйвер и права](docs/troubleshooting.md#доступ-к-npu) и повторите проверку.

На проверенном устройстве последняя команда вывела `NPU Strix`, `0x17f0` и `1.1.2.64`. [Исполнитель XRT](native/src/protocol.rs) сверяет все три значения. При несовпадении он откажется запускать программу. [Версии инструментов, на которых проверена сборка](docs/xdna-resident.md#сборка).

### 2. Подготовьте Python и инструменты сборки

Установите Python, uv, Rust с Cargo, g++ и binutils. Для Rankweft нужен Python от 3.12 из [поддерживаемого диапазона](pyproject.toml). Выберите версию, которую поддерживает ваш SDK. Сборку XRT проверили с Python 3.12. Выполняйте дальнейшие команды в том же окне Bash.

```bash
for tool in python3 uv rustc cargo g++ ar sha256sum; do
  command -v "$tool" || echo "Не найдено: $tool"
done
rustc --version
python3 -m venv --help >/dev/null && echo 'venv OK'
printf '#include <span>\n' | g++ -std=c++20 -x c++ -fsyntax-only - && echo 'C++20 OK'
```

Для каждой программы должен появиться путь. Проверьте версию Rust и строки `venv OK` и `C++20 OK`. Если команды нет, установите соответствующий пакет или добавьте каталог программы в `PATH`.

### 3. Установите Ryzen AI SDK

Скачайте и распакуйте [Ryzen AI Software для Linux](https://ryzenai.docs.amd.com/en/latest/linux.html#install-ryzen-ai-software). Запустите `install_ryzen_ai.sh` по инструкции AMD. В параметре `-p` укажите новый каталог для окружения SDK. Если SDK уже установлен, используйте его окружение.

Укажите полный путь к каталогу, внутри которого находится `bin/python`.

```bash
read -r -p 'Путь к окружению Ryzen AI SDK: ' RYZEN_AI_INSTALLATION_PATH
export RYZEN_AI_INSTALLATION_PATH
sdk_python="$RYZEN_AI_INSTALLATION_PATH/bin/python"
"$sdk_python" --version
test -x "$RYZEN_AI_INSTALLATION_PATH/bin/xclbinutil" && echo 'xclbinutil OK'
```

Должны появиться версия Python и `xclbinutil OK`. Если второй строки нет, проверьте путь и состав SDK. Сохраните окружение AMD отдельно от Rankweft. Установка обычного `onnxruntime` в SDK может удалить провайдер VitisAI.

### 4. Установите Rankweft и скачайте BGE-M3

Распакуйте архив исходников и перейдите в каталог с файлом `rankweft`. Если используете Git, выполните команды ниже.

```bash
git clone https://github.com/SMD1907/Rankweft.git
cd Rankweft
```

Для первой сборки выберите новую копию проекта. Установщик создаст в ней окружение `.venv` с той же версией Python, что и у SDK.

```bash
./rankweft install --python "$sdk_python"
./rankweft --check
```

Проверьте, что установщик вывел `Environment ready`, а `--check` показал путь к Python из SDK и `VitisAIExecutionProvider`. Для экспорта графа проверьте модули Python в самом SDK.

```bash
(
  source scripts/ryzen-env.sh
  rankweft_ryzen_environment "$RYZEN_AI_INSTALLATION_PATH"
  "$sdk_python" -c 'import ml_dtypes, onnx, ryzenai_dynamic_dispatch, transformers; print("SDK OK")'
)
```

Если вместо `SDK OK` появилась ошибка импорта, сверьте [состав SDK](docs/xdna.md#запуск-на-своём-компьютере) и повторите проверку. Затем скачайте модель и токенизатор.

```bash
./rankweft pull bge-m3
```

Дождитесь `Model ready`. Если загрузка оборвалась, проверьте соединение и место на диске, затем повторите команду. [Выбор каталогов окружения и моделей](docs/install.md).

### 5. Установите MLIR-AIE и соберите профиль XRT

Сборку проверили с [MLIR-AIE 1.4.5](https://github.com/Xilinx/mlir-aie/releases/tag/v1.4.5). [Сборщик](native/aie/build) проверяет версию и отклоняет другие выпуски. Скачайте файл `.whl` для вашего Python. Контрольная сумма ниже относится к проверенному файлу для `cp312-cp312-manylinux_2_35_x86_64`. Для другого файла возьмите его SHA-256 у издателя.

```bash
read -r -p 'Путь к файлу MLIR-AIE .whl: ' aie_wheel
digest=db95882eac71a3990d51bae15fa11e07eb8bf8548ed3438ec30975f4c1a2392b
printf '%s  %s\n' "$digest" "$aie_wheel" | sha256sum --check
```

Продолжайте только после `OK`. Для MLIR-AIE создайте отдельное окружение. В примере файл `.whl` соответствует версии Python из SDK.

```bash
export MLIR_AIE_VENV="$PWD/build/venv-aie"
test ! -e "$MLIR_AIE_VENV" &&
uv venv --python "$sdk_python" "$MLIR_AIE_VENV" &&
uv pip install --python "$MLIR_AIE_VENV/bin/python" aiofiles rich "$aie_wheel"
```

Если каталог уже существует, выберите новый путь для `MLIR_AIE_VENV`. После установки соберите программу для NPU и подготовьте веса.

```bash
./native/aie/build build/kernel &&
./scripts/build-xdna --short-plans --resident-program build/kernel --output build/next
```

Сначала появится `Built BGE-M3 kernel`, затем путь к `build/next`. При ошибке экспорта исправьте причину и повторите только вторую команду с готовым `build/kernel`. Для нового экспорта нужен свободный каталог. После сборки оставьте файлы на месте. Профиль хранит абсолютные пути к весам. [Проверка сборки и устранение ошибок](docs/xdna-resident.md#сборка).

## Как измерить скорость

Для исходного теста использовали каталог `Help` из документации CMake и профиль питания `performance`. Подойдёт и другой каталог с файлами `*.rst` или один текстовый файл в UTF-8. Тест сам запускает временный сервер. Перед замером освободите NPU.

```bash
export RANKWEFT_XDNA_PROFILE="$PWD/build/next"
export RANKWEFT_XDNA_RESIDENT="$RANKWEFT_XDNA_PROFILE/resident"
read -r -p 'Путь к текстам для теста: ' corpus
./benchmarks/bench-xdna --corpus "$corpus" --tokens 1024 --count 720 --batch 16 --concurrency 4
```

На прогрев уйдут 16 отдельных текстов. Затем четыре клиента отправят 45 запросов по 16 текстов. В итоговом JSON поле `input_tokens_s` показывает скорость векторизации. Проверьте, что `provider` равен `XRT AIE2P`, `full` равен 720, а `cache_hits` равен нулю.

Если тесту не хватило разных текстов, добавьте файлы или уменьшите `--count`. Тогда `full` должен совпасть с новым числом текстов.

## Запуск сервера

Запустите сервер из корня проекта.

```bash
./rankweft
```

Если есть каталог `build/next/resident`, сервер автоматически подключит XRT для `bge-m3:cls1024`. Дождитесь `API listening on http://127.0.0.1:8877`. Во втором терминале из корня проекта отправьте текст на 1024 токена, включая два служебных.

```bash
.venv/bin/python - <<'PY'
from hub_runtime.http_backend import Endpoint

hub = Endpoint("http://127.0.0.1:8877")
body = {"model": "bge-m3:cls1024", "input": " data" * 1022}
result = hub.json("/v1/embeddings", body, timeout=180)
health = hub.json("/v1/embeddings/health", timeout=10)
print(result["usage"]["prompt_tokens"], len(result["data"][0]["embedding"]))
print(health["providers"], health["npu_assignment"])
PY
```

В первой строке ожидается `1024 1024` (число входных токенов и размер вектора). Во второй найдите `XRT AIE2P` и `'npu': 24`. Если их нет, [проверьте сборку и выбор профиля](docs/xdna-resident.md#проверка-и-откат).

В запросах указывайте `bge-m3:cls1024` явно. На чистой установке без имени модели сервер выберет `cls512`. В профиле `cls1024` тексты длиной 577–1024 токена обрабатывает XRT, [более короткие](docs/xdna-resident.md#выбор-плана) обрабатывает AMD Dynamic Dispatch.

Для поиска с ранжированием запустите пример из корня проекта. При первом обращении сервер скачает ранкер и прогреет его на NPU. В результатах появится поле `relevance_score`.

```bash
.venv/bin/python -m examples.search --url http://127.0.0.1:8877 --rerank
```

Чтобы остановить сервер, нажмите Ctrl+C в первом терминале. Для работы в фоне [настройте автозапуск через systemd](docs/model-hub.md#автозапуск).

[HTTP API](docs/api.md) · [Модели](docs/models.md) · [Диагностика](docs/troubleshooting.md) · [Архитектура](docs/architecture.md) · [Разработка](.github/CONTRIBUTING.md) · [Apache-2.0](LICENSE) · [Сторонние компоненты](docs/third-party.md) · [Безопасность](.github/SECURITY.md)
