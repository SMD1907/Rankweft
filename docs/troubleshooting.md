# Диагностика Model Hub

## Работает ли сервер

```bash
./run-model-hub --check
curl -fsS http://127.0.0.1:8767/api/status
journalctl --user -u rankweft.service -n 100 --no-pager
```

Порт по умолчанию — 8767. Hub стартует с выгруженными моделями. Health
конкретной модели становится готовым после первого запроса или ручной
загрузки. Для фоновой загрузки `POST /api/load` возвращает ID задания.
Ошибка видна в `GET /api/jobs/ID`, `/api/show` и журнале службы.

## ПК или NPU ноутбука

Проверьте `X-Embedding-Location` в ответе на конкретный запрос:

```bash
curl -fsS -D - -o /dev/null http://127.0.0.1:8767/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"bge-m3:cls1024","input":"Проверка маршрута"}'
curl -fsS http://127.0.0.1:8767/api/status | jq '.embedding_route'
```

`remote` означает ПК, `local` — локальную сессию. Поле
`embedding_route.last_error` показывает последнюю ошибку удалённого
маршрута. Пока локальная сессия загружена, фоновые проверки ПК
приостановлены. Проверьте SSID, адрес, токен и профиль в
[настройках маршрута](model-hub.md#эмбеддинги-на-пк-с-локальным-резервом).

## AMD NPU и память

| Симптом | Проверка |
|---|---|
| В `--check` отсутствует VitisAI | Проверьте путь к AMD SDK Python. Обычный ONNX Runtime из PyPI должен устанавливаться в отдельную `.venv`. |
| Ошибка доступа к XDNA | Проверьте `/dev/accel/accel0` из того же окружения и от имени пользователя службы. |
| Ошибка во время прогрева | Смотрите `vitisai_ep_report.json` и журнал. Запись провайдера в Python подтверждает его наличие. Проверка выполнения проходит на реальном прогреве. |
| Поиск сообщает, что ранкер не готов | Проверьте порт в `ragctl system config show` и загрузите ранкер по [инструкции Hub](model-hub.md#общий-каталог-и-жизненный-цикл). |
| При удалённых эмбеддингах Hub занимает память | Проверьте `loaded`, `reranker.loaded` и `flm.loaded` в `/api/status`. Ранкер, эмбеддер и FLM имеют отдельные сессии. |

```bash
systemctl --user show rankweft.service -p MainPID -p MemoryCurrent
ps -eo pid,rss,comm --sort=-rss | head -15
```

`MemoryCurrent` показывает память службы в байтах, а `RSS` процесса —
в КиБ. Для сравнения сделайте снимок во время запроса и после выгрузки
модели. Поисковый процесс соседнего `ragctl` имеет собственный таймер
простоя и может оставаться в памяти отдельно от Hub.

## Исторические материалы

- [Установка Ryzen AI 1.9 на Linux](archive/ryzen-ai-installation.md)
- [Первоначальная диагностика запуска NPU](archive/diagnose-npu.md)
- [Разбор ошибки размещения операторов BGE-M3](archive/fix-bge-m3-npu.md)
- [Журнал экспериментов и измерений](npu-benchmarks.md)
