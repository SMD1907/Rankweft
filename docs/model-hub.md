# Настройка Hub

В Linux команда `./rankweft` читает [локальные настройки NPU](../config/local-npu.json) и слушает `127.0.0.1:8877`. Дальше используется отдельный файл `model-hub.json` на порту `8767`. Для CPU см. [отдельный сервер](standalone.md), для NVIDIA см. [Windows и CUDA](windows-cuda.md).

## Файлы моделей

[Установите зависимости и подготовьте модели](install.md). В таблице приведены пути для стандартных каталогов. Если вы меняли `model_dir`, ищите файлы внутри выбранного каталога.

| Файл относительно корня | Назначение |
|---|---|
| `bge-m3/tokenizer.json`, `model/tokenizer.json` | Локальные токенизаторы вместе с метаданными соответствующих моделей |
| `bge-m3/onnx/model.onnx`, `model/onnx/model.onnx` | Два разных исходных динамических графа |
| `model.onnx_data` рядом с каждым исходным графом | Внешние тензоры конкретной модели. Не смешивайте файлы между каталогами |
| `bge-m3/onnx/bge-m3-b1-s512.onnx`, `bge-m3/onnx/bge-m3-b1-s1024.onnx` | Статические профили с общими весами. Приоритет имеют одноимённые альтернативные графы из `bge-m3/profiles/` |
| `model/onnx/model_static128.onnx` | Ранкер |
| `bge-m3/cache/`, `model/cache/` | Локальные кэши VitisAI, отчёты и скомпилированные файлы |

## Запуск

Выполните из корня проекта в Bash. Если у вас уже есть файл настроек, сверьте его с [шаблоном](../config/model-hub.example.json).

```bash
test -e model-hub.json || cp config/model-hub.example.json model-hub.json
chmod 600 model-hub.json
./rankweft serve --config model-hub.json
```

Во втором терминале проверьте `curl -fsS http://127.0.0.1:8767/api/status`. При старте список `models` пуст. Первый запрос к BGE скачивает недостающие файлы и запускает прогрев. Для явной загрузки используйте [POST /api/load](api.md#загрузить-дождаться-и-выгрузить). После изменения настроек перезапустите свой процесс.

### Автозапуск

Для пользовательской службы systemd выберите один файл.

| Файл | Как запускает Rankweft |
|---|---|
| [rankweft-npu.service](../config/systemd/rankweft-npu.service) | Локальный Hub с настройками из `config/local-npu.json` |
| [rankweft.service](../config/systemd/rankweft.service) | Hub с вашим `model-hub.json` в корне проекта |
| [rankweft-embeddings.service](../config/systemd/rankweft-embeddings.service) | Отдельный сервер эмбеддингов на NPU |

Сначала проверьте запуск в терминале и остановите этот экземпляр клавишами Ctrl+C. В примере выбрана новая служба. Если она уже подключена, проверьте её через `systemctl --user cat rankweft-npu.service` и пропустите `link`.

```bash
unit=rankweft-npu.service
systemctl --user link "$PWD/config/systemd/$unit"
systemctl --user edit "$unit"
```

Файлы остаются в проекте. По [спецификатору %Y](https://man7.org/linux/man-pages/man5/systemd.unit.5.html) systemd определяет каталог исходного файла службы. В редакторе задайте фактический путь к SDK. Добавьте таким же способом `XILINX_XRT`, `MODEL_HUB_VENV`, `NPU_EMBEDDING_DIR` и `NPU_MODEL_DIR`, если меняли их. Проверьте, что службе доступен `python3`.

```ini
[Service]
Environment="RYZEN_AI_INSTALLATION_PATH=<полный путь к окружению SDK>"
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now "$unit"
systemctl --user is-active "$unit"
curl -fsS --retry 10 --retry-connrefused http://127.0.0.1:8877/api/version
```

Для `rankweft-npu.service` ожидаются `active` и JSON с `"product":"Rankweft"`. Для других служб подставьте их адрес и маршрут проверки. При сбое посмотрите `journalctl --user -u "$unit" -n 50 --no-pager`, исправьте настройки и выполните `systemctl --user restart "$unit"`. Для отключения автозапуска и остановки используйте `systemctl --user disable --now "$unit"`.

## Удалённые эмбеддинги

Настройте [CUDA-сервер](windows-cuda.md#доступ-с-другого-компьютера). В `model-hub.json` на Linux укажите его адрес без `/v1` и тот же токен. Подставьте имя своего узла и токен вместо примера. Текст и токен передаются по HTTP. [Ограничьте доступ](../.github/SECURITY.md).

```json
{
  "remote_embeddings": {
    "url": "http://gpu.example.org:8767",
    "token": "ТОКЕН_СЕРВЕРА",
    "wifi_ssid": null
  }
}
```

При `url: null` Hub обрабатывает запросы локально. Если задан `wifi_ssid`, Hub проверяет имя сети через `nmcli`. Для Ethernet или VPN оставьте `null`.

Hub отправляет текст на удалённый сервер только для профиля `remote_embeddings.profile`. Это относится и к `/api/tokenize`. Остальные профили выполняются локально. В фоне Hub проверяет модель, профиль, длину контекста и формат вектора удалённого сервера. Первый запрос может дождаться ответа на проверку. Следующие используют сохранённый результат. Для доступного, но ещё не загруженного профиля CUDA время ожидания первого ответа увеличивается как минимум до 60 секунд.

При недоступности сервера Hub попробует выполнить тот же запрос локально с тем же профилем. Ошибки входных данных возвращаются клиенту. Пока локальная модель в памяти, проверки приостановлены. Они возобновятся после выгрузки по таймеру или через `/api/unload`. Команда `/api/load` всегда загружает модель локально.

| Настройка | Значение по умолчанию |
|---|---|
| `remote_embeddings.profile` | `bge-m3:cls1024` |
| `remote_embeddings.probe_seconds` | 15 секунд между проверками |
| `remote_embeddings.health_timeout` | 1 секунда на HTTP-проверку |
| `remote_embeddings.request_timeout` | 8 секунд на HTTP-операцию эмбеддинга |
| `remote_embeddings.local_idle_seconds` | 300 секунд до выгрузки локального эмбеддера |

`GET /api/status` показывает `embedding_route.state` и последнюю ошибку маршрута. Заголовок `X-Embedding-Location` ответа на запрос эмбеддингов принимает значение `remote` или `local`. Клиент продолжает обращаться к Linux Hub.

## Настройки

| Раздел | Параметры |
|---|---|
| `server` | `runtime` выбирает окружение `sdk` или `uv` на Linux. `host`, `port`, `threads` и `max_http_bytes` настраивают HTTP. `admin_token` защищает локальные операции управления. `api_token` используется в режиме CUDA для доступа по сети. |
| `embeddings` | `backend`, `model_dir`, `cache_dir`, `idle_seconds` и параметры очереди `batch_size`, `batch_tokens`, `batch_wait_ms`, `max_pending`, `ram_cache`. Для CUDA доступны `cuda_precision` и `cuda_tf32`. NPU-профили имеют фиксированный физический batch. |
| `remote_embeddings` | Адрес сервера, токен, профиль, SSID, интервалы и таймауты проверки. |
| `reranker` | `model_dir` указывает каталог весов. `url` направляет запросы в самостоятельный ранкер. |
| `flm` | `idle_seconds` задаёт таймер выгрузки FLM. |
| `paddle` | Настройки [PaddleOCR через ROCm](pdf-formulas.md#paddleocr-в-hub), включая память, параллелизм и простой. |
| `models` | Индивидуальный таймер выгрузки, время запуска FLM и регистрация дополнительных FLM-моделей. |

### Приоритеты и пределы

Аргументы CLI `--host`, `--port`, `--threads` и `--embedding-backend` имеют приоритет над JSON. Для параметров с поддержкой окружения явное значение в JSON, включая допустимый `null`, перекрывает переменную. Например, `remote_embeddings.url: null` отключает `MODEL_HUB_REMOTE_EMBED_URL`. Переменная `MODEL_HUB_CONFIG` указывает на словарь индивидуальных настроек моделей и используется только при отсутствии секции `models`. Для полного конфига используйте `--config`.

| Ключ | Допустимо | По умолчанию |
|---|---|---|
| `server.port`, `threads`, `max_http_bytes` | 1–65535, 1–64, 1–2147483647 | 8767, 8, 33554432 |
| `embeddings.batch_size`, `batch_tokens`, `batch_wait_ms` | 1–256, 128–131072, 0–100 | 16, 8192, 3. Шаблон CUDA задаёт 8, 4096, 3 |
| `embeddings.max_pending`, `ram_cache` | 1–65536, 0–65536 | 4096 и 1024. Ноль отключает RAM-кэш |
| `embeddings.cuda_precision`, `cuda_tf32` | `fp32` или `fp16`, 0 или 1 | `fp32` и 1 |
| `idle_seconds` | Больше 0, до 86400 секунд | Зависит от семейства. В `models` индивидуальное значение перекрывает общее, `null` отключает таймер |
| `paddle.max_num_seqs`, `max_model_len`, `gpu_memory_utilization` | 1–32, 2048–131072, больше 0 и до 1 | 8, 8192, 0,65 |

Если параметры очереди не заданы, Hub читает их из `EMBEDDING_BATCH_SIZE`, `EMBEDDING_BATCH_TOKENS`, `EMBEDDING_BATCH_WAIT_MS`, `EMBEDDING_MAX_PENDING`, `EMBEDDING_RAM_CACHE`. Установка `EMBEDDING_MAX_TOKENS` ниже лимита запрошенного профиля остановит загрузку. Для свежего кэша эмбеддера задайте `embeddings.cache_dir`. Все поддержанные поля и проверки перечислены в [валидаторе](../hub_runtime/configuration.py).

## Общий каталог и жизненный цикл

| Тип | Имя модели | Запрос |
|---|---|---|
| Эмбеддинги | `bge-m3:cls512`, `bge-m3:cls1024` | `POST /v1/embeddings` или `/api/embed` |
| Ранкер на NPU | `BAAI/bge-reranker-v2-m3` | `POST /v1/rerank` или `/api/rerank` |
| Ранкер через systemd | `bge-reranker:systemd` | `POST /v1/rerank` с указанием имени |
| FLM | `qwen3vl-it:4b`, `minicpm-ocr:1.0` | `POST /v1/chat/completions`, `/v1/completions`, `/api/chat` или `/api/generate` |

Каталог доступен через `/api/tags` и `/v1/models`. Для конкретной модели используйте `/api/show?model=ИМЯ`. [Управление загрузкой](api.md#загрузить-дождаться-и-выгрузить) доступно с локального компьютера. При заданном `server.admin_token` передайте его в заголовке `Authorization: Bearer …`.

По умолчанию Hub запускает ранкер на NPU при первом запросе на ранжирование. Пустой список или `top_n=0` не требуют загрузки модели. Если клиент проверяет `/health` до отправки документов, загрузите ранкер заранее.

```bash
curl -fsS http://127.0.0.1:8767/api/load -H 'Content-Type: application/json' \
  -d '{"model":"BAAI/bge-reranker-v2-m3","wait":true}'
curl -fsS http://127.0.0.1:8767/health
```

После прогрева проверьте поля `model` и `npu_assigned` верхнего уровня.

Для [внешнего ранкера](standalone.md) укажите `reranker.url`, например `http://127.0.0.1:8765/v1/rerank`. Тогда Hub по умолчанию направляет запросы в этот процесс. Вызовы `/health` и `/api/load` для `bge-reranker:systemd` проверяют готовность ранкера. Метод `/api/unload` освобождает подключение Hub. Внешний ранкер продолжает работать.

Таймеры отдельных моделей задаёт раздел `models`.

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
значением `{"engine":"flm","idle_seconds":300}`. [Регистрация нового семейства](architecture.md#как-расширить-систему) описана отдельно.

## Генерация и OCR через FLM

[Установите FLM](install.md#генерация-и-ocr). Если Hub нужен только для генерации, задайте `server.runtime` значение `uv`. Для работы BGE на NPU оставьте `sdk`.

При первом обращении к модели Hub вызывает `flm pull`, если разрешена автозагрузка. Затем запускает `flm serve` с `--pmode turbo`. Для потокового ответа таймер простоя стартует после закрытия потока. По умолчанию FLM остаётся в памяти 300 секунд. Смена модели ждёт завершения активных запросов.

```bash
curl -fsS http://127.0.0.1:8767/api/ps
curl -fsS http://127.0.0.1:8767/api/load -H 'Content-Type: application/json' \
  -d '{"model":"minicpm-ocr:1.0","wait":true}'
curl -fsS http://127.0.0.1:8767/api/unload -H 'Content-Type: application/json' \
  -d '{"model":"minicpm-ocr:1.0","wait":true}'
```

Поле `flm` в `/api/ps` показывает состояние и остаток времени до выгрузки. Укажите имя модели при ручной выгрузке. Без имени Hub выгрузит эмбеддер. FLM и BGE работают в разных процессах на одном NPU. При нехватке аппаратных контекстов проверьте журнал Hub. [Запросы к генератору](api.md#генерация) и [извлечение формул из PDF](pdf-formulas.md).

## Необязательная интеграция с ragctl

В настройках клиента укажите адрес Hub с `/v1` и имя профиля из каталога. Пример для `cls1024` в YAML.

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

Значение `processing.chunk_size` выбирайте с запасом на служебные токены. Проверяйте фактическую длину через `/api/tokenize`. При смене профиля проверьте поиск на отдельной коллекции. В клиенте `rebuild --embed-only` сохраняет прежнюю нарезку, `rebuild --rechunk` создаёт новые фрагменты. Перед пересборкой сохраните копию индекса и остановите фоновую запись.

Для работы с ранкером сначала [загрузите его и проверьте состояние](#общий-каталог-и-жизненный-цикл). Если ваша версия `ragctl` поддерживает эти команды, первая изменит адрес ранкера в настройках клиента, вторая проверит подключение.

```bash
ragctl system config search --npu-url http://127.0.0.1:8767/v1
ragctl system reranker check
```

## Короткая проверка и обработка PDF

`./benchmarks/quick-bge-512` использует готовый кэш компиляции и сравнивает окна
нарезки 240 и 512 на 12 страницах. Передайте `--pdf-dir` с [контрольными PDF](models.md). Отчёт сохраняется
в `bge-m3/benchmarks/quick-bge-cls512.json`.

Для обработки своего PDF с текстовым слоем установите `pdftotext` из Poppler. Подставьте имя файла вместо `book.pdf`. Выберите свободные имена для выходных файлов.

```bash
set -o pipefail
.venv/bin/python -m scripts.bge_pdf_chunks book.pdf --source-map pages.jsonl |
  python3 -m scripts.npu_bulk --url http://127.0.0.1:8767 > vectors.jsonl
```

Клиент по умолчанию отправляет пакеты по 16 фрагментов с параллелизмом 4.
На выходе одна JSON-строка с base64-вектором на фрагмент, в порядке входа.
Карта источников хранит номера страниц и интервалы символов после
нормализации пробелов. Перекрытие соседних фрагментов составляет 24 токена.

## Мониторинг AMD XDNA

На хосте запустите `./scripts/btop-npu` для двух панелей tmux. Верхняя панель
показывает обычный btop, нижняя показывает активность XDNA. Отдельно нижнюю панель
можно запустить командой `python3 -m scripts.npu_watch`.

Если установленный драйвер отдаёт датчики колонок AIE, панель покажет
их проценты и среднее по доступным колонкам. По отчёту XRT она выводит
скорость завершения команд и число незавершённых команд по контекстам.
Эти команды могут не соответствовать запросам эмбеддингов один к одному.
При недоступном отчёте XRT панель использует время занятости отдельных
DRM-клиентов из `/proc/PID/fdinfo/FD`, если этот счётчик доступен.

Для разовой проверки запустите `python3 -m scripts.npu_watch --once` во время
`./benchmarks/quick-bge-2056 --tokens 1024 --seconds 60` в соседнем терминале.
