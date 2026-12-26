# Отдельные серверы BGE

[Установка](install.md) · [Полный Hub](model-hub.md) · [HTTP API](api.md#самостоятельные-службы)

Лаунчер `./run-npu-server` в Linux загружает модели до открытия порта. Адрес ограничен loopback. Для CPU используется `.venv`, для NPU — окружение Ryzen AI SDK. Режим задаёт `NPU_SERVICE`.

| Режим | Порт | Что загружается |
|---|---:|---|
| `embeddings` | 8766 | BGE-M3 |
| `rerank` по умолчанию | 8765 | BGE Reranker на NPU |
| `both` | 8765 | Обе модели в одном процессе SDK |

## Запуск

Для эмбеддингов на CPU скачайте динамический граф. Если веса уже есть в `bge-m3/onnx`, опустите `--download-cpu`.

```bash
./install.sh --download-cpu
NPU_SERVICE=embeddings EMBEDDING_BACKEND=cpu ./run-npu-server
```

Для отдельного NPU-эмбеддера нужен статический граф AMD `bge-m3/bge-m3.onnx` с собственными весами. Для загрузки обоих вариантов сразу есть `--download-all`.

```bash
./install.sh --download-npu
NPU_SERVICE=embeddings EMBEDDING_RUNTIME=sdk EMBEDDING_BACKEND=npu ./run-npu-server
```

Для ранкера подготовьте [веса и профиль 128](install.md#профили-и-запуск-hub). Запустите один из вариантов в отдельном терминале.

```bash
NPU_SERVICE=rerank ./run-npu-server
# Обе модели на NPU при наличии статического графа AMD
NPU_SERVICE=both EMBEDDING_RUNTIME=sdk EMBEDDING_BACKEND=npu ./run-npu-server
```

`EMBEDDING_BACKEND=auto` в изолированной среде выбирает CPU. В SDK при загрузке он пробует доступный NPU-граф и может выбрать CPU при ошибке создания сессии. Для обязательного запуска на NPU задайте `npu`. При ошибке инференса готовой сессии автоматического повтора на другом устройстве нет. [Шаблон systemd для CPU](../config/systemd/rankweft-embeddings.service.example).

## Запросы к серверу эмбеддингов

```bash
url=http://127.0.0.1:8766
curl -fsS "$url/v1/embeddings/health"
curl -fsS "$url/v1/embeddings" -H 'Content-Type: application/json' \
  -d '{"model":"BAAI/bge-m3","input":["Первый фрагмент","Второй фрагмент"],"encoding_format":"base64"}'
```

Ответ содержит нормализованный вектор из 1024 float32 на строку. По умолчанию это JSON-массив. Для `base64` декодируйте [4096 байт little-endian](api.md#проверить-длину-и-получить-вектор).

Административные маршруты позволяют выгрузить эмбеддер и снова загрузить его в том же окружении. При заданном `MODEL_ADMIN_TOKEN` добавьте `Authorization: Bearer …`.

```bash
curl -fsS -X POST "$url/admin/embeddings/unload"
curl -fsS "$url/admin/embeddings/load" -H 'Content-Type: application/json' -d '{"backend":"cpu"}'
```

## Параметры

| Переменная | По умолчанию | Назначение |
|---|---:|---|
| `NPU_PORT` | 8765 или 8766 | Порт лаунчера |
| `NPU_EMBEDDING_DIR` | `./bge-m3` | Токенизатор и ONNX |
| `NPU_MODEL_DIR` | `./model` | Ранкер |
| `EMBEDDING_NPU_GRAPH` | `./bge-m3/bge-m3.onnx` | Статический граф NPU |
| `EMBEDDING_CPU_THREADS` | половина логических CPU, от 1 до 10 | Потоки ONNX Runtime |
| `EMBEDDING_BATCH_SIZE` | 16 | Строк в динамическом пакете CPU. Физический пакет NPU равен 1 |
| `EMBEDDING_BATCH_TOKENS` | 8192 | Бюджет токенов с заполнением |
| `EMBEDDING_BATCH_WAIT_MS` | 3 | Ожидание группы, мс |
| `EMBEDDING_MAX_TOKENS` | до 8192 | Лимит одного входа с учётом длины графа |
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
