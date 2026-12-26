# Отдельные серверы BGE на NPU

[Установка](install.md) · [Полный Hub](model-hub.md) · [HTTP API](api.md#самостоятельные-службы)

Лаунчер `./run-npu-server` в Linux загружает модели до открытия порта. Адрес ограничен loopback. Для ускоренного `cls1024` используйте [Hub с XRT](xdna-resident.md). Режим задаёт `NPU_SERVICE`.

| Режим | Порт | Что загружается |
|---|---:|---|
| `embeddings` | 8766 | BGE-M3 |
| `rerank` по умолчанию | 8765 | BGE Reranker на NPU |
| `both` | 8765 | Обе модели в одном процессе SDK |

## Запуск

По умолчанию сервер использует Ryzen AI SDK и требует NPU. Для отдельного эмбеддера скачайте статический граф AMD `bge-m3/bge-m3.onnx` с весами.

```bash
./install.sh --download-npu
NPU_SERVICE=embeddings ./run-npu-server
```

Если уже подготовлен [статический профиль Hub](install.md#5-скачайте-обе-модели), укажите его вместо скачивания второго графа.

```bash
EMBEDDING_NPU_GRAPH="$PWD/bge-m3/onnx/bge-m3-b1-s1024.onnx" NPU_SERVICE=embeddings ./run-npu-server
```

Для ранкера подготовьте [веса и профиль 128](install.md#5-скачайте-обе-модели). Запустите один из вариантов в отдельном терминале.

```bash
NPU_SERVICE=rerank ./run-npu-server
# Обе модели на NPU при наличии статического графа AMD
NPU_SERVICE=both ./run-npu-server
```

В [шаблоне systemd](../config/systemd/rankweft-embeddings.service.example) задано `EMBEDDING_BACKEND=npu`. Если NPU не пройдёт проверку при прогреве, запуск завершится ошибкой. Переход на CPU при ошибке загрузки возможен только при явном выборе `EMBEDDING_BACKEND=auto`. При ошибке инференса готовой сессии запрос не повторяется на другом устройстве.

## Запросы к серверу эмбеддингов

```bash
url=http://127.0.0.1:8766
curl -fsS "$url/v1/embeddings/health"
curl -fsS "$url/v1/embeddings" -H 'Content-Type: application/json' \
  -d '{"model":"BAAI/bge-m3","input":["Первый фрагмент","Второй фрагмент"],"encoding_format":"base64"}'
```

Ответ содержит нормализованный вектор из 1024 float32 на строку. По умолчанию это JSON-массив. Для `base64` декодируйте [4096 байт little-endian](api.md#проверить-длину-и-получить-вектор).

Запрос `load` без поля `backend` сохраняет текущую модель. После выгрузки он использует настройки запуска. При заданном `MODEL_ADMIN_TOKEN` добавьте `Authorization: Bearer …`.

```bash
curl -fsS -X POST "$url/admin/embeddings/unload"
curl -fsS "$url/admin/embeddings/load" -H 'Content-Type: application/json' -d '{"backend":"npu"}'
```

## Параметры

| Переменная | По умолчанию | Назначение |
|---|---:|---|
| `NPU_PORT` | 8765 или 8766 | Порт лаунчера |
| `NPU_EMBEDDING_DIR` | `./bge-m3` | Токенизатор и ONNX |
| `NPU_MODEL_DIR` | `./model` | Ранкер |
| `EMBEDDING_NPU_GRAPH` | `./bge-m3/bge-m3.onnx` | Статический граф NPU |
| `EMBEDDING_BATCH_WAIT_MS` | 3 | Ожидание группы, мс |
| `EMBEDDING_MAX_TOKENS` | длина графа | Лимит одного входа с учётом служебных токенов |
| `EMBEDDING_RAM_CACHE` | 1024 | Число векторов в памяти. Ноль отключает кэш |
| `EMBEDDING_MAX_PENDING` | 4096 | Очередь уникальных строк. При переполнении HTTP 429 |
| `EMBEDDING_MAX_REQUEST_INPUTS` | 1024 | Строк в запросе |
| `HTTP_THREADS` | 8 | Потоки Waitress |

Разделяйте тексты на клиенте до отправки. Для PDF доступен [поток из pdftotext](model-hub.md#короткая-проверка-и-обработка-pdf).

## Измерения

```bash
.venv/bin/python -m benchmarks.bench_embeddings --url http://127.0.0.1:8766/v1/embeddings --total 512 --batch 16 --concurrency 4
.venv/bin/python -m benchmarks.bench_reranker --url http://127.0.0.1:8765/v1/rerank --total 1024 --batch 16
```

Для сравнения с Ollama запустите её на `127.0.0.1:11434` и загрузите `ollama pull bge-m3`.

```bash
.venv/bin/python -m benchmarks.bench_embeddings_vs_ollama \
  --server-url http://127.0.0.1:8766/v1/embeddings \
  --ollama-url http://127.0.0.1:11434/api/embed --ollama-model bge-m3 \
  --total 1024 --batch 32 --concurrency 4 --words 180 --progress-interval 1 --cosine
```

Два сервера последовательно обрабатывают один набор текстов. Время включает HTTP и сериализацию. Опция `--cosine` сравнивает векторы вне замера. Задержки p50, p95 и p99 относятся к целым запросам.
