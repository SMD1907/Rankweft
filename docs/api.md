# HTTP API

Базовый адрес Hub — `http://127.0.0.1:8767`. Используйте JSON в UTF-8 и `Content-Type: application/json`. По умолчанию предел тела запроса равен 32 МиБ. API реализует перечисленные маршруты в форматах OpenAI и Ollama. Совместимость с произвольными методами этих платформ не предполагается. [Доступ и защита данных](../.github/SECURITY.md).

## Справочник Hub

| Метод | Путь | Результат |
|---|---|---|
| GET | `/health`, `/healthz` | Живой процесс, состояние эмбеддера и ранкера. Верхние `model`, `providers`, `npu_assigned` относятся к ранкеру |
| GET | `/api/version` | `product=Rankweft` и сохранённый для клиентов `version=ragctl-model-hub/1.0` |
| GET | `/api/tags`, `/v1/models` | Каталог в `models` либо `data`. `available` означает предварительную проверку файлов или исполняемого файла |
| GET | `/api/ps`, `/api/status` | Загруженные модели, задания, последний сбой, счётчик активных запросов, таймеры и маршрут |
| GET, POST | `/api/show` | Параметр `model` или `name` в строке запроса либо JSON. Для загруженной модели есть `runtime` |
| POST | `/api/load`, `/api/unload` | Локальное управление жизненным циклом |
| GET | `/api/jobs/{id}` | Состояние задания, ошибка, время в секундах, активные запросы |
| POST | `/api/tokenize` | Точное число токенов и признак попадания в лимит для каждого текста |
| POST | `/v1/embeddings`, `/api/embed` | Векторы OpenAI или Ollama |
| GET | `/v1/embeddings/health` | Готовность эмбеддера, профиль, бэкенд, контракт и размещение |
| POST | `/v1/rerank`, `/api/rerank` | Ранжирование документов, только loopback |
| GET | `/v1/rerank/health` | Готовность ранкера. До загрузки возвращает 503 |
| POST | `/v1/chat/completions`, `/v1/completions`, `/api/chat`, `/api/generate` | Прокси генерации. Paddle разрешает только первый маршрут |

## Проверить длину и получить вектор

```bash
hub=http://127.0.0.1:8767
curl --fail-with-body "$hub/api/tokenize" -H 'Content-Type: application/json' \
  -d '{"model":"bge-m3:cls1024","input":["Запрос","Первый документ"]}'
curl --fail-with-body -D - "$hub/v1/embeddings" -H 'Content-Type: application/json' \
  -d '{"model":"bge-m3:cls1024","input":"Запрос","encoding_format":"base64"}'
```

`input` — непустая строка либо от 1 до 1024 непустых строк, каждая до 200 000 символов. Для `/api/tokenize` максимум 16 строк. `dimensions` допускает только 1024. `encoding_format` принимает `float` (по умолчанию) и `base64`. Поддержаны `bge-m3:cls512` и `bge-m3:cls1024`. Если указать `BAAI/bge-m3`, `bge-m3` или опустить имя, сработает [выбор профиля](architecture.md). Для постоянного индекса задайте профиль явно.

Токенизация возвращает `token_counts`, `max_tokens`, `fits`, `includes_special_tokens=true` и `truncation=false`. Она не вычисляет векторы текста, но первый запрос может загрузить и прогреть сессию. При превышении контекста запрос эмбеддингов отклоняется целиком.

В `/v1/embeddings` поле `model` содержит `BAAI/bge-m3`, `variant` показывает профиль, `data[i]` содержит `index` с нуля и `embedding`. `usage.prompt_tokens` и `usage.total_tokens` учитывают все входы со специальными токенами. `/api/embed` возвращает `model` с именем профиля, `embeddings`, `prompt_eval_count` и `total_duration` в наносекундах. Заголовок `X-Embedding-Location` показывает `local` или `remote` для конкретного ответа.

Декодирование одной строки Base64 стандартной библиотекой Python:

```python
import base64
import struct


def unpack(row):
    return struct.unpack('<1024f', base64.b64decode(row['embedding'], validate=True))
```

Для загруженной сессии health возвращает `status=ok`, `contract=bge-m3-cls-l2-v1`, `variant`, `dimensions`, `max_tokens`, `backend`, `location`, `providers` и `state`. Если сессии нет, ответ обычно 503. В режиме CUDA проверка `?accept_cold=1&model=bge-m3:cls1024` может вернуть 200 для имеющегося профиля с `state=idle` или `loading` и пустым `providers`. Модель при этом не загружается. Для контроля выполнения запросите health повторно после инференса.

Для [ускоренного локального профиля](xdna.md) `providers` содержит `AMD Dynamic Dispatch`, `precision` равен `BF16/BFP16`. [Длинные входы через XRT](xdna-resident.md) добавляют `XRT AIE2P` в список провайдеров. Поле `npu_assignment.unit` обозначает операции энкодера для DD и блоки энкодера для комбинированного режима. В `GET /api/status` объект `model_status.xdna` показывает число входов по маршрутам `full` и `masked` с начала сессии, дополнительно `mixed` и `plain576` для коротких планов, `resident_masked` для XRT с правой маской, суммарные времена подготовки входов `prepare_ms` и выполнения SDK `dispatch_ms` в миллисекундах. Эти счётчики не включают внутренний прогрев. Время NPU на прогрев каждого маршрута в наносекундах возвращает `model_status.npu_warmup_ns`. `batched_tokens` включает заполнение физических тензоров. Входные токены считайте по `usage.prompt_tokens`.

## Ранжирование

```bash
curl --fail-with-body http://127.0.0.1:8767/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{"query":"Где кэш?","documents":["В памяти",{"text":"На диске"},"В памяти"],"top_n":2}'
```

`query` содержит от 1 до 4096 символов. `documents` — до 256 строк или объектов с полем `text` до 50 000 символов. `top_n` — целое число от нуля, отсутствие поля возвращает весь список. В `results` каждая запись содержит исходный `index`, `relevance_score` и `document.text`. Пустой список или `top_n=0` дают пустой `results`. Учитывайте [лимит на пару](models.md).

По умолчанию запрос обслуживает `BAAI/bge-reranker-v2-m3`. Если настроен `reranker.url`, это имя также направляется на внешний локальный процесс. Явное имя `bge-reranker:systemd` выбирает внешний ранкер. Для полного Hub при заданном `server.admin_token` добавляйте заголовок `Authorization: Bearer …` и к ранжированию, и к операциям управления.

## Загрузить, дождаться и выгрузить

```bash
hub=http://127.0.0.1:8767
curl --fail-with-body "$hub/api/load" -H 'Content-Type: application/json' \
  -d '{"model":"bge-m3:cls1024","wait":true,"timeout":900}'
curl --fail-with-body "$hub/api/show?model=bge-m3:cls1024"
curl --fail-with-body "$hub/api/unload" -H 'Content-Type: application/json' \
  -d '{"model":"bge-m3:cls1024","wait":true}'
```

Без ожидания сервер возвращает 202 с `job_id` и `progress_url`. Запрашивайте этот URL методом GET. Поле `id` в снимке задания совпадает с `job_id`. Уже загруженный профиль даёт 200 и `job_id=null`. При `wait=true` сервер ждёт от 1 до 3600 секунд, по умолчанию 900. После истечения срока возвращается 202, выполнение продолжается. Итоговый снимок содержит `state=ready`, `unloaded` или `failed`. Сбой при ожидании даёт 503. Опрос существующего задания возвращает 200 и при `failed`.

Без имени `/api/unload` выгружает только локальный эмбеддер. Для защиты от ошибочной выгрузки конкретизируйте модель. Невалидный непустой JSON даёт 400. Выгрузка владельца внешнего ранкера не останавливает его службу.

## Генерация

```bash
curl -N --fail-with-body http://127.0.0.1:8767/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3vl-it:4b","messages":[{"role":"user","content":"Что такое CLS?"}],"stream":true}'
```

Требуется установленный FLM с моделью. Поле `model` обязательно. Параметры генерации, формат содержимого и ошибки модели определяет дочерний сервер. Hub передаёт тело ответа и выбранные HTTP-заголовки, в том числе `Content-Type` и `Retry-After`. Для `/api/*` поток включён по умолчанию, для `/v1/*` укажите `stream=true`. Закрывайте соединение при отмене. [Примеры OCR](pdf-formulas.md).

## Ошибки

| HTTP | Что проверить |
|---|---|
| 400 | Типы полей, профиль, размерность, число токенов. Разделить слишком длинный текст |
| 401 / 403 | Токен API, токен администратора и адрес клиента |
| 404 | Имя модели, доступность семейства и ID задания |
| 409 | Уже идёт переключение модели. Дождаться задания |
| 413 | Размер тела HTTP, включая Base64. Уменьшить пакет |
| 429 | Переполнена очередь. Уменьшить параллелизм или размер пакета |
| 503 | Нет готовой модели, не прошёл прогрев, не хватает файлов или недоступен процесс. Проверить `/api/status` и логи |

При ошибках обработчиков обычно есть строка `error`. Ошибки транспортного уровня и ответы прокси могут иметь другой формат. Проверяйте HTTP-статус перед чтением JSON.

## Самостоятельные службы

[Отдельный сервер](standalone.md) открывает `/health` и `/healthz`, `/v1/models` и `/v1/models/{id}`, `/v1/embeddings/health`, `/v1/embeddings` и `/embeddings`, `/v1/rerank` и `/rerank`. Управление эмбеддером вынесено в `POST /admin/embeddings/load` и `POST /admin/embeddings/unload`. Здесь нет очереди HTTP-заданий Hub, поля `variant` или заголовка маршрута. Имя эмбеддера — `BAAI/bge-m3` или `bge-m3`. Health пустого сервера возвращает 503. Ранкер и эмбеддер могут работать вместе на одном порту.
