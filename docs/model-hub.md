# Настройка Rankweft Model Hub

Основная служба на Linux слушает `127.0.0.1:8767`. Все модели загружаются по требованию. При отсутствии `bge-m3/bulk-defaults.json` локальный профиль по умолчанию — `bge-m3:cls512`. Для `bge-m3:cls1024` указывайте имя явно. Оба возвращают 1024 числа. См. [API](api.md), [механизмы ускорения](models.md) и [доступ к данным](../SECURITY.md).

Для ускорения локального `bge-m3:cls1024` на Strix Point доступен [режим Rust и AMD Dynamic Dispatch](xdna.md). В нём сохраняются имена профилей, API и приоритет настроенного удалённого маршрута. Далее описан штатный путь VitisAI.

## Подготовить Linux

Для XDNA2 нужны драйвер amdxdna, прошивка, XRT, совместимая сборка Ryzen AI Software с VitisAI и доступ пользователя службы к устройству. Сверяйте версии со [справочником AMD](https://ryzenai.docs.amd.com/). В [историческом руководстве](archive/ryzen-ai-installation.md) описан опыт установки SDK 1.9 на Linux. Инструкции для старого сервера в архиве относятся к прежнему дереву.

```bash
test -r /dev/accel/accel0 && test -w /dev/accel/accel0
./run-model-hub --check
```

По умолчанию лаунчер использует `~/opt/ryzenai-venv` и `/opt/xilinx/xrt`. Для другой установки задайте `RYZEN_AI_INSTALLATION_PATH`, `XILINX_XRT` и, при необходимости, `RYZENAI_COMPAT_DIR`. Убедитесь, что в SDK доступны его ONNX Runtime, NumPy, Transformers, Flask и Waitress. Не заменяйте поставляемые AMD пакеты обычными CPU-зависимостями. Если нужен только CPU, используйте [отдельный сервер](standalone.md).

### Подготовить модели из чистого каталога

Для установки и экспорта используется отдельная `.venv`, Python 3.12 и uv. На каждый базовый набор весов требуется около 2,3 ГБ плюс место для кэшей и зависимостей.

```bash
./install.sh --download-cpu
.venv/bin/python -m scripts.prepare_long_profiles --length 512 --length 1024
.venv/bin/python -m scripts.prepare_reranker --download
```

Если файлы уже скачаны, используйте `./install.sh` и экспорт без `--download`. Ранкер можно пропустить. Если загрузка ранкера прервалась, возобновите скачивание в новом каталоге через `--model-dir`, затем задайте `reranker.model_dir`. При подготовке профилей BGE-M3 путь можно указать через `--model-dir` или `NPU_EMBEDDING_DIR`. Прямое имя модели AMD из `--download-npu` применяется в самостоятельном сервере.

| Файл относительно корня | Назначение |
|---|---|
| `bge-m3/tokenizer.json`, `model/tokenizer.json` | Локальные токенизаторы вместе с метаданными соответствующих моделей |
| `bge-m3/onnx/model.onnx`, `model/onnx/model.onnx` | Два разных исходных динамических графа |
| `model.onnx_data` рядом с каждым исходным графом | Внешние тензоры конкретной модели. Не смешивайте файлы между каталогами |
| `bge-m3/onnx/bge-m3-b1-s512.onnx`, `bge-m3/onnx/bge-m3-b1-s1024.onnx` | Статические профили с общими весами. Приоритет имеют одноимённые альтернативные графы из `bge-m3/profiles/` |
| `model/onnx/model_static128.onnx` | Ранкер |
| `bge-m3/cache/`, `model/cache/` | Локальные кэши VitisAI, отчёты и скомпилированные файлы |

## Запуск

```bash
cp -n config/model-hub.example.json model-hub.json
chmod 600 model-hub.json
./run-model-hub
```

В другом терминале выполните `curl -fsS http://127.0.0.1:8767/api/status`. Модели должны быть выгружены. Первый запрос запускает компиляцию и прогрев. Для явной загрузки используйте `POST /api/load`. Старый флаг `--preload` принимается и игнорируется. Профиль Linux и ранкер по умолчанию выгружаются через 300 секунд простоя. Настройки из `--config путь.json` заменяют автоматический выбор файла. Относительные пути внутри JSON разрешаются от каталога файла. После правок перезапустите свой процесс.

### Автозапуск

Шаблон [rankweft.service.example](../systemd/rankweft.service.example)
подходит для установки в `~/opt/rankweft`. При другом расположении
измените `WorkingDirectory` и `ExecStart`.

```bash
mkdir -p ~/.config/systemd/user
cp -n systemd/rankweft.service.example ~/.config/systemd/user/rankweft.service
systemctl --user daemon-reload
systemctl --user enable --now rankweft.service
```

Существующие службы с прежним именем можно сохранить. Не запускайте два Hub на одном порту. При переносе внешнего клиента `ragctl` сначала проверьте новый адрес и свободную память. Следующие команды меняют настройки этого клиента.

```bash
curl -fsS http://127.0.0.1:8767/api/load -H 'Content-Type: application/json' \
  -d '{"model":"BAAI/bge-reranker-v2-m3","wait":true}'
ragctl system config search --npu-url http://127.0.0.1:8767/v1
ragctl system reranker check
```

## Эмбеддинги на ПК с локальным резервом

Сервер Windows поднимается по [инструкции для RTX 3060 Ti](windows-cuda.md).
На ноутбуке отредактируйте раздел `remote_embeddings` в `model-hub.json` и
запустите `./run-model-hub`. Пример раздела:

```json
{
  "remote_embeddings": {
    "url": "http://192.168.1.50:8767",
    "token": "ТОКЕН_С_WINDOWS",
    "wifi_ssid": "Моя домашняя сеть"
  }
}
```

Укажите IP ПК и токен. Адрес задаётся без `/v1`. При `url: null` хаб
пользуется локальной моделью.

Хаб проверяет готовность `bge-m3:cls1024` на ПК в фоне. При указанном SSID
для проверки текущей сети используется `nmcli` из NetworkManager.
Задайте `wifi_ssid: null` для подключения по Ethernet или VPN. Health ПК должен подтвердить модель, профиль, предел токенов и
совместимость CLS-вектора. При первой загрузке один общий фоновый probe может
задержать запрос максимум на бюджет проверки. Последующие запросы используют
результат проверки без отдельного вызова health. Запущенный CUDA-сервер
может подтвердить наличие выгруженного профиля. Его поднимет первый
запрос, для которого таймаут до ответа увеличивается минимум до 60 секунд.

Если ПК недоступен или запрос к нему оборвался, тот же запрос загружает
локальный профиль и выполняется на NPU. Когда локальная модель в памяти,
проверки ПК приостановлены. По умолчанию после 300 секунд без запросов модель выгружается
и фоновые проверки возобновляются. Для немедленного перехода выгрузите её
через `/api/unload` и дождитесь `remote_ready` в `/api/status`.
Остальные профили выполняются локально. `/api/load` явно загружает модель
на этом хабе. Для удалённого маршрута этот вызов перед индексацией не нужен.

| Настройка | Значение по умолчанию |
|---|---|
| `remote_embeddings.profile` | `bge-m3:cls1024` |
| `remote_embeddings.probe_seconds` | 15 секунд между проверками |
| `remote_embeddings.health_timeout` | 1 секунда на HTTP-проверку |
| `remote_embeddings.request_timeout` | 8 секунд на HTTP-операцию эмбеддинга |
| `remote_embeddings.local_idle_seconds` | 300 секунд до выгрузки локального эмбеддера |

`GET /api/status` показывает `embedding_route.state` и последнюю ошибку ПК.
Успешные ответы на эмбеддинги содержат заголовок `X-Embedding-Location:
remote` или `local`. Клиенты продолжают использовать
`http://127.0.0.1:8767/v1` и имя `bge-m3:cls1024`.

## Настройки

В [шаблоне](../config/model-hub.example.json) указаны значения для Linux.
Скопируйте его в корень проекта как `model-hub.json`. Для произвольного
пути используйте `./run-model-hub --config путь.json`.

| Раздел | Параметры |
|---|---|
| `server` | `runtime` выбирает окружение `sdk` или `uv` на Linux. `host`, `port`, `threads` и `max_http_bytes` настраивают HTTP. `admin_token` защищает локальные операции управления. `api_token` используется в режиме CUDA для доступа по сети. |
| `embeddings` | `backend`, `model_dir`, `cache_dir`, `idle_seconds` и параметры очереди `batch_size`, `batch_tokens`, `batch_wait_ms`, `max_pending`, `ram_cache`. Для CUDA доступны `cuda_precision` и `cuda_tf32`. NPU-профили имеют фиксированный физический batch. |
| `remote_embeddings` | Адрес ПК, токен, профиль, SSID, интервалы и таймауты проверки. |
| `reranker` | `model_dir` указывает каталог весов. `url` направляет запросы в самостоятельный ранкер. |
| `flm` | `idle_seconds` задаёт таймер выгрузки FLM. |
| `paddle` | Настройки [нативного PaddleOCR через ROCm](pdf-formulas.md#paddleocr-в-model-hub-на-radeon-880m), включая память, параллелизм и простой. |
| `models` | Индивидуальный таймер выгрузки, время запуска FLM и регистрация дополнительных FLM-моделей. |

### Приоритеты и пределы

Аргументы CLI `--host`, `--port`, `--threads` и `--embedding-backend` имеют приоритет над JSON. Для параметров с поддержкой окружения явное значение в JSON, включая допустимый `null`, перекрывает переменную. Пример — `remote_embeddings.url: null` отключает прежний `MODEL_HUB_REMOTE_EMBED_URL`. Переменная `MODEL_HUB_CONFIG` указывает на старый словарь индивидуальных настроек моделей и используется только при отсутствии секции `models`. Для полного конфига используйте `--config`.

| Ключ | Допустимо | По умолчанию |
|---|---|---|
| `server.port`, `threads`, `max_http_bytes` | 1–65535, 1–64, 1–2147483647 | 8767, 8, 33554432 |
| `embeddings.batch_size`, `batch_tokens`, `batch_wait_ms` | 1–256, 128–131072, 0–100 | 16, 8192, 3. В шаблоне CUDA — 8, 4096, 3 |
| `embeddings.max_pending`, `ram_cache` | 1–65536, 0–65536 | 4096 и 1024. Ноль отключает RAM-кэш |
| `embeddings.cuda_precision`, `cuda_tf32` | `fp32` или `fp16`, 0 или 1 | `fp32` и 1 |
| `idle_seconds` | Больше 0, до 86400 секунд | Зависит от семейства. В `models` индивидуальное значение перекрывает общее, `null` отключает таймер |
| `paddle.max_num_seqs`, `max_model_len`, `gpu_memory_utilization` | 1–32, 2048–131072, больше 0 и до 1 | 8, 8192, 0,65 |

Параметры очереди без явного значения читаются также из `EMBEDDING_BATCH_SIZE`, `EMBEDDING_BATCH_TOKENS`, `EMBEDDING_BATCH_WAIT_MS`, `EMBEDDING_MAX_PENDING`, `EMBEDDING_RAM_CACHE`. Установка `EMBEDDING_MAX_TOKENS` ниже лимита запрошенного профиля остановит загрузку. Для свежего кэша эмбеддера задайте `embeddings.cache_dir`. Все поддержанные поля и проверки перечислены в [валидаторе](../hub_runtime/configuration.py).

## Общий каталог и жизненный цикл

| Тип | Имя модели | Запрос |
|---|---|---|
| Эмбеддинги | `bge-m3:cls512`, `bge-m3:cls1024` | `POST /v1/embeddings` или `/api/embed` |
| Ранкер на NPU | `BAAI/bge-reranker-v2-m3` | `POST /v1/rerank` или `/api/rerank` |
| Ранкер через systemd | `bge-reranker:systemd` | `POST /v1/rerank` с указанием имени |
| FLM | `qwen3vl-it:4b`, `minicpm-ocr:1.0` | `POST /v1/chat/completions`, `/v1/completions`, `/api/chat` или `/api/generate` |

Один и тот же API доступен всем моделям. `/api/tags` и `/v1/models`
показывают каталог, `/api/show?model=ИМЯ` показывает настройки и ошибку модели,
`/api/load` и `/api/unload` принимают `{"model":"ИМЯ"}`. Задание возвращает
ID для опроса `/api/jobs/ID`. Добавьте `"wait":true`, чтобы ждать результат
в этом же вызове. Ручное управление доступно с loopback. При заданном
`server.admin_token` передайте его в заголовке `Authorization: Bearer …`.

По умолчанию запросы ранжирования запускают NPU-ранкер внутри Hub. Для
`ragctl`, который проверяет `/health` перед ранжированием, загрузите ранкер
через `/api/load` с `"wait":true`, если ранкер выгружен. После успешного прогрева `/health`
содержит верхнеуровневые `model` и `npu_assigned`. URL для клиента —
`http://127.0.0.1:8767/v1`.

Если служба `ragctl-npu-reranker.service` уже держит ранкер в памяти, можно
переиспользовать её через
поле `reranker.url` со значением `http://127.0.0.1:8765/v1/rerank`. Тогда Hub направляет
запросы ранжирования в службу по умолчанию, а `/health` проверяет её готовность.
`/api/load` для
`bge-reranker:systemd` проверяет её готовность, а `/api/unload` освобождает
подключение Hub. Процесс на 8765 управляется systemd.

Индивидуальные настройки моделей находятся в разделе `models`. Например:

```json
{
  "models": {
    "bge-m3:cls1024": {"idle_seconds": 300},
    "BAAI/bge-reranker-v2-m3": {"idle_seconds": 600},
    "minicpm-ocr:1.0": {"idle_seconds": 300, "startup_timeout": 120}
  }
}
```

`idle_seconds: null` отключает таймер для модели. `startup_timeout` задаёт
время ожидания готовности FLM после запуска процесса. Таймер простоя
возобновляется после последнего запроса, включая закрытие потокового ответа.
Чтобы добавить установленную FLM-модель, внесите её имя в этот файл со
значением `{"engine":"flm","idle_seconds":300}`. При добавлении другого
типа бэкенда реализуйте каталог `ModelSpec` и фабрику в менеджере
из `hub_runtime/manager.py`, затем зарегистрируйте его в [create_hub](architecture.md).
Управляющие маршруты и задания используют этот общий реестр.

## Формулы и другие запросы к FLM

Model Hub обслуживает `qwen3vl-it:4b` и `minicpm-ocr:1.0` на том же
адресе `http://127.0.0.1:8767/v1`. Один раз скачайте веса через `flm pull <модель>`.
Первый запрос в `/v1/chat/completions`, `/v1/completions`, `/api/chat` или
`/api/generate` запускает дочерний FLM с `--pmode turbo`. Потоковые ответы передаются по мере
поступления. После завершения последнего запроса модель остаётся в памяти
на 5 минут (`flm.idle_seconds: 300`). Переключение между моделями FLM
ждёт завершения активных запросов перед выгрузкой. Вложения для OCR можно
передавать как `image_url` с base64 PNG в `/v1/chat/completions`. См. [извлечение формул из PDF](pdf-formulas.md).

```bash
python3 -m scripts.pdf_formulas extract document.pdf --profile minicpm --pages 3-5 -o formulas.tex
curl -fsS http://127.0.0.1:8767/api/ps
curl -fsS http://127.0.0.1:8767/api/load -H 'Content-Type: application/json' \
  -d '{"model":"minicpm-ocr:1.0","wait":true}'
curl -fsS http://127.0.0.1:8767/api/unload -H 'Content-Type: application/json' \
  -d '{"model":"minicpm-ocr:1.0","wait":true}'
```

`/api/ps` показывает FLM и оставшееся время простоя в поле `flm`. Укажите
имя FLM-модели для ручной выгрузки. Вызов `/api/unload` без имени управляет
BGE-M3. FLM и BGE-M3 используют отдельные процессы и делят физический NPU.
При нехватке аппаратных контекстов FLM возвращает ошибку, а подробности запуска
видны в логах Model Hub. Для запуска Hub как прокси FLM задайте `server.runtime: "uv"`. Лаунчер выберет `.venv`.

## Необязательная интеграция с ragctl

Для `ragctl` укажите в `~/.local/share/ragctl/haiku.rag.yaml`:

```yaml
embeddings:
  batch_size: 16
  model:
    provider: vllm
    name: bge-m3:cls1024
    base_url: http://127.0.0.1:8767/v1
    vector_dim: 1024
    multimodal: false
```

Для нарезки длинных фрагментов установите `processing.chunk_size: 1024`.
Для существующих коллекций `haiku-rag --config ~/.local/share/ragctl/haiku.rag.yaml
--db-name ИМЯ rebuild --rechunk` заново нарежет сохранённые документы Docling
и пересчитает эмбеддинги. `rebuild --embed-only` оставляет прежнюю нарезку.
Перед пересборкой сохраните резервную копию индекса и остановите фоновую запись.

## Короткая проверка и обработка PDF

`./benchmarks/quick-bge-512` использует готовый кэш компиляции и сравнивает окна
нарезки 240 и 512 на 12 страницах. Передайте `--pdf-dir` с [контрольными PDF](models.md). Отчёт сохраняется
в `bge-m3/benchmarks/quick-bge-cls512.json`.

```bash
set -o pipefail
.venv/bin/python -m scripts.bge_pdf_chunks book.pdf --source-map pages.jsonl |
  python3 -m scripts.npu_bulk > vectors.jsonl
```

Клиент по умолчанию отправляет пакеты по 16 фрагментов с параллелизмом 4.
На выходе одна JSON-строка с base64-вектором на фрагмент, в порядке входа.
Карта источников хранит номера страниц и интервалы символов после
нормализации пробелов. Из PDF извлекается текстовый слой с помощью
`pdftotext`; перекрытие соседних фрагментов составляет 24 токена.

## Мониторинг AMD XDNA

На хосте запустите `./scripts/btop-npu` для двух панелей tmux. Верхняя панель
показывает обычный btop, нижняя — активность XDNA. Отдельно нижнюю панель
можно запустить командой `python3 -m scripts.npu_watch`.

Если установленный драйвер отдаёт датчики колонок AIE, панель покажет
их проценты и среднее по доступным колонкам. По отчёту XRT она выводит
скорость завершения команд и число незавершённых команд по контекстам.
Эти команды могут не соответствовать запросам эмбеддингов один к одному.
При недоступном отчёте XRT панель использует время занятости отдельных
DRM-клиентов из `/proc/PID/fdinfo/FD`, если этот счётчик доступен.

Для разовой проверки запустите `python3 -m scripts.npu_watch --once` во время
`./benchmarks/quick-bge-2056 --tokens 1024 --seconds 60` в соседнем терминале.
