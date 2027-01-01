# Отдельный сервер BGE в Linux

[Установка](install.md) · [Полный Hub](model-hub.md) · [HTTP API](api.md#самостоятельные-службы)

Команда `./rankweft standalone` в Linux открывает порт без загруженных моделей. По умолчанию первый запрос скачивает недостающие файлы и запускает нужную модель. Сервер принимает подключения только с локального компьютера. Для ускоренного `cls1024` используйте [Hub с XRT](xdna-resident.md). Режим задаёт `NPU_SERVICE`.

| Режим | Порт | Что загружается |
|---|---:|---|
| `embeddings` | 8766 | BGE-M3 |
| `rerank` по умолчанию | 8765 | BGE Reranker на NPU |
| `both` | 8765 | Обе модели в одном процессе SDK |

## Эмбеддинги на CPU

Установите зависимости через `./rankweft install`. В Bash выполните следующие команды.

```bash
./rankweft pull bge-m3:cpu
NPU_SERVICE=embeddings EMBEDDING_BACKEND=cpu ./rankweft standalone
```

Этот режим использует динамический граф FP32. Максимальная длина входа составляет 8192 токена, включая служебные.

## Запуск на NPU

Для NPU нужен [Ryzen AI SDK](xdna-linux.md). Подготовьте профиль на 1024 токена и запустите сервер.

```bash
./rankweft pull bge-m3:cls1024
NPU_SERVICE=embeddings ./rankweft standalone
```

Для запуска с готовым графом AMD выполните `./rankweft pull bge-m3:standalone`. Сервер сначала ищет `bge-m3.onnx` в каталоге модели. При включённой автозагрузке и отсутствии этого файла он выбирает профиль на 1024 токена. Чтобы явно задать профиль, в том числе при `RANKWEFT_AUTO_PULL=0`, укажите `EMBEDDING_NPU_GRAPH`.

```bash
EMBEDDING_NPU_GRAPH="$PWD/bge-m3/onnx/bge-m3-b1-s1024.onnx" NPU_SERVICE=embeddings ./rankweft standalone
```

Для ранкера можно заранее выполнить `./rankweft pull bge-reranker`. Выберите одну из двух команд для порта 8765.

```bash
NPU_SERVICE=rerank ./rankweft standalone
# Обе модели на NPU
NPU_SERVICE=both ./rankweft standalone
```

В [службе systemd](../config/systemd/rankweft-embeddings.service) задано `EMBEDDING_BACKEND=npu`. Если NPU не пройдёт проверку при прогреве, запрос завершится ошибкой. В окружении SDK с `EMBEDDING_BACKEND=auto` сервер выбирает NPU при наличии указанного графа, иначе CPU. При ошибке загрузки или инференса запрос не повторяется на другом устройстве.

## Запросы к серверу эмбеддингов

```bash
url=http://127.0.0.1:8766
curl -fsS "$url/v1/embeddings" -H 'Content-Type: application/json' \
  -d '{"model":"BAAI/bge-m3","input":["Первый фрагмент","Второй фрагмент"],"encoding_format":"base64"}'
curl -fsS "$url/v1/embeddings/health"
```

Ответ содержит нормализованный вектор из 1024 float32 на строку. Без параметра `encoding_format` сервер возвращает массив чисел. Для `base64` декодируйте [4096 байт little-endian](api.md#проверить-длину-и-получить-вектор).

Запрос `load` без поля `backend` сохраняет текущую модель. После выгрузки следующий запрос снова загрузит её с настройками запуска. При заданном `MODEL_ADMIN_TOKEN` добавьте `Authorization: Bearer …`.

```bash
curl -fsS -X POST "$url/admin/embeddings/unload"
curl -fsS "$url/admin/embeddings/load" -H 'Content-Type: application/json' -d '{}'
```

## Параметры

| Переменная | По умолчанию | Назначение |
|---|---:|---|
| `NPU_PORT` | 8765 или 8766 | Порт сервера |
| `NPU_EMBEDDING_DIR` | `./bge-m3` | Токенизатор и ONNX |
| `NPU_MODEL_DIR` | `./model` | Ранкер |
| `EMBEDDING_NPU_GRAPH` | Автоматический выбор | Путь к статическому графу NPU |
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
