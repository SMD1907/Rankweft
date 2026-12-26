# Самостоятельные серверы NPU и CPU

Этот режим нужен для раздельного запуска и сравнения бэкендов. Повседневная
конфигурация с одной службой описана в [руководстве Model Hub](model-hub.md).

Для ранкера подготовьте [отдельные веса и профиль 128](model-hub.md). Запуск ранкера — `NPU_SERVICE=rerank ./run-npu-server`.

Самостоятельный режим эмбеддингов на AMD NPU использует дополнительный
экспорт `bge-m3/bge-m3.onnx` с отдельными весами. Для этого режима
скачайте его через `./install.sh --download-npu`. Профили Hub
`bge-m3:cls512` и `bge-m3:cls1024` используют исходные веса из
`bge-m3/onnx/`.

## Безопасная установка через uv (два независимых сервера)

**Внимание:** старый ранкер, который уже запущен в systemd на порту `8765`, не нужно останавливать или заменять. Новые эмбеддинги слушают **порт `8766`**, поэтому оба сервера работают одновременно.

`install.sh` теперь требует [uv](https://docs.astral.sh/uv/getting-started/installation/) и создаёт `./.venv` с независимым Python 3.12. Он **никогда не меняет** `$HOME/opt/ryzenai-venv`, пакеты Ryzen AI SDK, веса/кэш ранкера и systemd-юнит ранкера. Если `uv` ещё не установлен:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Если BGE-M3 уже скачан (например, после старого `--download-all`), **повторная загрузка весов не нужна**:

```bash
cd ~/opt/rankweft
./install.sh  # uv + изолированные зависимости
NPU_SERVICE=embeddings EMBEDDING_BACKEND=cpu ./run-npu-server
```

Если весов ещё нет:

```bash
./install.sh --download-cpu  # ~2.3 ГБ, CPU динамический batch
# Или --download-npu для AMD NPU ONNX, или --download-all для обоих
```

Сервер эмбеддингов запускается на `127.0.0.1:8766`, а оригинальный ранкер по-прежнему на `127.0.0.1:8765`. Проверка и тест:

```bash
curl -f http://127.0.0.1:8766/v1/embeddings/health
python3 -m benchmarks.bench_embeddings --url http://127.0.0.1:8766/v1/embeddings --total 1024 --batch 32 --concurrency 4
python3 -m benchmarks.bench_reranker --url http://127.0.0.1:8765/v1/rerank --total 1024 --batch 16
```

Если BGE-M3 действительно работает через AMD NPU, используйте оригинальный SDK **только для запуска**, без установки туда зависимостей:

```bash
NPU_SERVICE=embeddings EMBEDDING_RUNTIME=sdk EMBEDDING_BACKEND=npu ./run-npu-server
```

NPU-граф требует корректного AMD VitisAI EP и проходящей проверки назначения узлов. `EMBEDDING_RUNTIME=isolated` предназначен для CPU, `EMBEDDING_RUNTIME=sdk` использует существующий AMD SDK. `EMBEDDING_BACKEND=auto` в изолированном runtime выбирает CPU, а в SDK пробует NPU и при неудаче CPU (если CPU-граф есть).

**Обнаруженная проблема старого установщика:** `pip` заменил в Ryzen AI SDK `numpy 2.5.3` на `1.26.4` и `transformers 5.19.0` на `4.57.6`, ломая `flexml`/`voe`. Новый установщик исправляет способ установки, **но не восстанавливает уже изменённый AMD SDK автоматически**. Восстановите его по SDK-инструкции/исходным закреплённым версиям перед следующим перезапуском systemd-ранкера.

При желании отдельный user-service для эмбеддингов можно создать из `systemd/rankweft-embeddings.service.example`; старый systemd-юнит ранкера останется без изменений.

## HTTP API

```bash
curl -s http://127.0.0.1:8766/v1/models
curl -s http://127.0.0.1:8766/v1/embeddings/health
curl -s http://127.0.0.1:8766/health

curl -s http://127.0.0.1:8766/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"BAAI/bge-m3","input":["Первый фрагмент","Второй фрагмент"],"encoding_format":"base64"}'
```

OpenAI-совместимый формат ответа `/v1/embeddings`: `data: [{index, embedding, object}]`, `usage`, `model`. `embedding` — нормализованный вектор из **1024 float32**. Для уменьшения размера ответа при массовой индексации укажите `encoding_format: "base64"` (base64 от little-endian float32), иначе используется JSON-массив `float`. Также работает алиас `/embeddings`.

Старый ранкер: `POST /v1/rerank` с `{"model":"BAAI/bge-reranker-v2-m3","query":"...","documents":["..."],"top_n":5}`. Режимы запуска: `NPU_SERVICE=embeddings|rerank|both` (по умолчанию **rerank** для совместимости).

Управление моделью, только с локальной машины (`127.0.0.1`):

```bash
# Загрузить модель, например после запуска NPU_SERVICE=rerank
curl -X POST http://127.0.0.1:8766/admin/embeddings/load \
     -H 'Content-Type: application/json' -d '{"backend":"auto"}'
# Выгрузить веса embeddings из сервера
curl -X POST http://127.0.0.1:8766/admin/embeddings/unload
# Переключить на CPU (старый обработчик завершает принятые запросы)
curl -X POST http://127.0.0.1:8766/admin/embeddings/load \
     -H 'Content-Type: application/json' -d '{"backend":"cpu"}'
```

Опционально установить `MODEL_ADMIN_TOKEN` — тогда требуется заголовок `Authorization: Bearer <TOKEN>` для admin-эндпоинтов. Адрес сервера намеренно ограничен loopback; для удалённого RAG-контроллера нужен защищённый туннель (SSH или VPN), а не открытие API в интернет.

## Настройка на Ryzen AI 9 365

| Переменная | По умолчанию | Назначение |
|---|---:|---|
| `EMBEDDING_BACKEND` | `auto` | `auto`, `cpu`, `npu` |
| `EMBEDDING_CPU_THREADS` | `min(10, логические CPU / 2)` | Потоки вычислений ORT CPU; сравните 6/8/10 |
| `EMBEDDING_BATCH_SIZE` | `16` | Верхний предел динамического CPU батча; NPU static batch=1 |
| `EMBEDDING_BATCH_TOKENS` | `8192` | Лимит **дополненных до общей длины** токенов в ORT-батче |
| `EMBEDDING_BATCH_WAIT_MS` | `3` | Микробатчинг между HTTP запросами; баланс latency/throughput |
| `EMBEDDING_MAX_TOKENS` | `8192` (до длины графа) | Число токенов на фрагмент, максимум модели 8192 |
| `EMBEDDING_RAM_CACHE` | `1024` | RAM-кэш повторяющихся фрагментов по хешу; не БД |
| `EMBEDDING_MAX_PENDING` | `4096` | Ограничение уникальных ожидающих текстов; HTTP 429 при переполнении |
| `EMBEDDING_MAX_REQUEST_INPUTS` | `1024` | Максимум фрагментов в одном HTTP запросе |
| `NPU_EMBEDDING_DIR` | `./bge-m3` | Токенизатор и ONNX-веса модели |
| `EMBEDDING_NPU_GRAPH` | `./bge-m3/bge-m3.onnx` | Внешний пользовательский NPU-граф |
| `HTTP_THREADS` | `8` | Потоки Waitress, чтобы сервер принимал несколько запросов параллельно |
| `NPU_PORT` | `8766` для embeddings, `8765` для rerank | Локальный порт сервера |

Важное ограничение: при **статическом** batch=1 ONNX сервер не может сделать из него batch=16 одной настройкой. Для скоростной индексации используйте динамический CPU ONNX или отдельно экспортируйте/скомпилируйте модель с поддерживаемыми NPU статическими батчами.

Деление 100+ больших документов на фрагменты по 256–512 токенов выполняется **существующим RAG-контроллером**. Для самостоятельной обработки используйте [поток из pdftotext](model-hub.md#короткая-проверка-и-обработка-pdf). Этот сервер не принимает файлы PDF и не держит весь корпус документов в памяти. Отправляйте фрагменты пачками по 16–64, несколькими параллельными запросами. Динамический CPU-граф принимает до 8192 токенов со спецтокенами. При статическом NPU `(1,512)` превышение 512 токенов недопустимо.

## Сравнение скорости BGE-M3 с Ollama (с прогрессом)

Это отдельный HTTP-бенчмарк **нашего BGE-M3 сервера против Ollama с моделью `bge-m3`**. Ни PyTorch, ни загрузка моделей в скрипт не используются. Существующий systemd-ранкер на `8765` не затрагивается. Зависимости Python не нужны (только стандартная библиотека).

Убедитесь, что BGE-M3 сервер уже запущен на `127.0.0.1:8766`, Ollama — на `127.0.0.1:11434`, а в Ollama уже есть модель `bge-m3` (`ollama list`; если нет — `ollama pull bge-m3`).

```bash
python3 -m benchmarks.bench_embeddings_vs_ollama \
  --server-url http://127.0.0.1:8766/v1/embeddings \
  --ollama-url http://127.0.0.1:11434/api/embed \
  --ollama-model bge-m3 \
  --total 1024 --batch 32 --concurrency 4 \
  --words 180 --progress-interval 1 --cosine
```

Бенчмарк выводит живой прогресс при прогреве и замере обеих моделей (обработано/всего, %, текстов/с, ETA, запросов в работе), затем `p50/p95/p99`, текстов/с и отношение скоростей. В `--cosine` дополнительно проверяется косинусная близость векторов одного и того же текста **вне измеряемого времени** — значения могут отличаться из-за весов/квантования/реализации пуллинга. Оба сервера обрабатывают **одни и те же уникальные тексты**, последовательно и без взаимной конкуренции во время инференса. Новая метка набора на каждом запуске помогает избежать кэш-хитов. Результат отражает полный HTTP-путь, включая сериализацию векторов, а не только вычисления ядра; сравнение чувствительно к нагрузке, кэшам и порядку запуска. При желании поменяйте порядок через `--order ollama-first`.

Если скрипт долго ждёт завершения одного запроса, прогресс всё равно обновляется раз в `--progress-interval` секунд, показывая время работы. Таймаут регулируется `--timeout` (секунды).
В одиночных бенчмарках `bench_embeddings.py` и `bench_reranker.py` также появился живой прогресс во время прогрева и основного замера.

## Бенчмарк именно на вашем устройстве

```bash
python3 -m benchmarks.bench_embeddings --total 512 --batch 16 --concurrency 4 --words 180
# Повторите с --batch 32, --concurrency 2/4/8 и CPU_THREADS=6/8/10.
# Перезапустите сервер с EMBEDDING_BACKEND=npu и повторите тот же тест.
```

Утилита печатает chunks/sec, tokens/sec, p50/p95 latency. Использует уникальные тексты, чтобы RAM-кэш не искажал сравнение. Текущий Linux-контейнер для разработки не имеет вашего NPU и полных весов BGE-M3: **результаты скорости на Ryzen AI 9 365 необходимо измерить у вас**.

Источники графов: [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3), [newtechstudio/bge-m3-onnx](https://huggingface.co/newtechstudio/bge-m3-onnx), [amd/bge-m3-onnx](https://huggingface.co/amd/bge-m3-onnx).
