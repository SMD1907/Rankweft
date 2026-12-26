# Rankweft

**Локальный HTTP-сервер для семантического поиска на AMD Ryzen AI.**
Rankweft превращает текст в векторы BGE-M3, ранжирует найденные фрагменты и проверяет, что NPU действительно выполнял вычисления. Поиск можно встроить в собственное приложение без базы данных и внешнего RAG-контроллера.

[Запуск](#запуск-на-linux-с-amd-xdna2) · [Модели и скорость](docs/models.md) · [API](docs/api.md) · [Архитектура](docs/architecture.md) · [Разработка](CONTRIBUTING.md) · [Apache-2.0](LICENSE)

```mermaid
flowchart LR
    Q[Запрос] --> E[BGE-M3]
    D[Фрагменты] --> E
    E --> V[Векторы 1024]
    V --> S[Сравнение в клиенте]
    S --> K[Кандидаты]
    Q --> R[BGE reranker]
    K --> R
    R --> T[Результаты по релевантности]
```

Сервер отвечает за инференс и время жизни моделей. Клиент хранит исходный текст, индекс и ссылки на документы. [Пример поиска](examples/search.py) считает косинус в памяти и показывает, как вернуть исходные номера фрагментов после двух этапов сортировки.

## Что запустить

| Задача | Режим | Подготовка |
|---|---|---|
| Попробовать поиск на Linux без NPU | Отдельный CPU-сервер, `8766` | `uv` и около 2,3 ГБ для весов |
| Эмбеддинги и ранжирование на XDNA2 | Hub, `8767` | AMD SDK, два набора весов и кэш компиляции |
| Ускорить локальный BGE-M3 на Strix Point | [Dynamic Dispatch и Rust](docs/xdna.md), `cls1024` | AMD SDK 1.9, XRT, Rust, g++ и исходные веса FP32 |
| Выполнить 24 слоя за один вызов XRT | [Программа AIE2P и короткие планы](docs/xdna-resident.md) | Проверенный Strix Point с прошивкой 1.1.2.64, MLIR-AIE 1.4.5 и среда DD |
| Только ранжирование | Отдельный NPU-сервер, `8765` | [Самостоятельный запуск](docs/standalone.md) |
| Использовать видеокарту второго ПК | Hub на Windows, CUDA | [Установка и локальный резерв](docs/windows-cuda.md) |
| Генерация или OCR | FastFlowLM либо PaddleOCR-VL через vLLM ROCm | [Настройки Hub](docs/model-hub.md) и [формулы из PDF](docs/pdf-formulas.md) |

## Первый поиск на CPU

Из корня исходников на Linux с Bash и [uv](https://docs.astral.sh/uv/getting-started/installation/) выполните следующие команды. В CI использован uv 0.14.0. Первый запуск требует доступа к PyPI и Hugging Face. Если файлы уже на месте, достаточно `./install.sh`.

```bash
./install.sh --download-cpu
NPU_SERVICE=embeddings EMBEDDING_BACKEND=cpu ./run-npu-server
```

В другом терминале дождитесь успешной проверки и запустите поиск по четырём коротким текстам.

```bash
curl -fsS http://127.0.0.1:8766/v1/embeddings/health
.venv/bin/python -m examples.search --url http://127.0.0.1:8766
```

Результат содержит три фрагмента с исходным `index`, текстом и `cosine`. Для своего запроса передайте строку в кавычках. Команда не сохраняет индекс. Остановить запущенный в терминале сервер можно сочетанием Ctrl+C.

## Запуск на Linux с AMD XDNA2

Проверьте доступ к `/dev/accel/accel0`, XRT и установленный [Ryzen AI SDK](docs/model-hub.md). В SDK нужны его сборка ONNX Runtime с VitisAI, NumPy, Transformers, Flask и Waitress. Для нестандартного пути задайте `RYZEN_AI_INSTALLATION_PATH`. Не устанавливайте в SDK пакет `onnxruntime` из PyPI.

```bash
./run-model-hub --check
./install.sh --download-cpu
.venv/bin/python -m scripts.prepare_long_profiles --length 512 --length 1024
.venv/bin/python -m scripts.prepare_reranker --download
cp -n config/model-hub.example.json model-hub.json
./run-model-hub
```

Флаг `--download-cpu` получает динамический FP32-граф, из которого строятся оба NPU-профиля. Для готового ранкера пропустите загрузку. Для локального динамического графа ранкера выполните `prepare_reranker` без `--download`. Эмбеддинги работают и без ранкера.

Hub начинает с пустыми сессиями. Первый запрос может занять несколько минут из-за компиляции. В другом терминале выполните команды ниже.

```bash
curl -fsS http://127.0.0.1:8767/api/status
curl --fail-with-body http://127.0.0.1:8767/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"bge-m3:cls1024","input":"Поиск по технической документации"}'
curl -fsS http://127.0.0.1:8767/v1/embeddings/health
.venv/bin/python -m examples.search --rerank
curl -fsS http://127.0.0.1:8767/v1/rerank/health
```

Проверьте `variant`, `location`, `providers` и `npu_assignment` у эмбеддера, `npu_assigned` у ранкера. По умолчанию Hub слушает только loopback. Удалённая отправка текстов выключена. Перед настройкой LAN прочитайте [правила доступа](SECURITY.md).

## Измерения

| Опыт | Результат | Что измеряли |
|---|---:|---|
| [HTTP, XRT AIE2P](docs/xdna-profiling.md), CLS1024 | **18 410 токенов/с** | 720 разных входов по 1024 токена за 40,05 с, без кэша. При высокой фоновой нагрузке получено 15 454 токена/с |
| [HTTP, Dynamic Dispatch](docs/xdna.md), CLS1024 | **10 707 токенов/с** | 720 разных текстов по 1024 токена за 68,86 с, пакеты по 16, четыре клиента, кэш векторов отключён |
| HTTP, VitisAI, CLS1024 | 2385 токенов/с | Те же входы и HTTP-параметры, 309,08 с |
| [Повтор 26.12.2026](benchmarks/results/cls1024-2026-12-26.json), XDNA2, CLS1024 | **2 346,6 токена/с** | 138 полных входов за 60,22 с, p50 435,4 мс, p95 447,0 мс, без HTTP и кэша векторов |
| Сравнение с динамическим FP32 на CPU | 0,995548 / 0,997937 | Минимальный косинус на 45 парах для Dynamic Dispatch и VitisAI соответственно |
| Поиск по трём PDF | **12 из 12** | Нужный фрагмент вошёл в топ-3 для CPU → CPU, NPU → NPU и NPU → CPU |
| [Опыт с нарезкой](docs/npu-benchmarks.md), CLS512 | **712,8 → 1 466,1 исходного токена/с** | Одни и те же 12 страниц, 32 → 15 вызовов |

Ускорение DD в 4,49 раза относительно VitisAI измерено на полных входах после прогрева. Результаты XRT получены при сетевом питании в режиме `performance`. Для 512 токенов [короткий план DD](docs/xdna-resident.md) дал 6820 токенов/с против 5077 в обычном режиме DD при одинаковых настройках питания. Последний опыт считает исходный текст без двойного учёта перекрытий. [Разбор](docs/models.md) объясняет, почему эти скорости нельзя напрямую сравнивать и как повторить тесты со своим текстом.

Чтобы найти самые дорогие операции конкретного графа, запустите [профилирование XRT](docs/xdna-profiling.md). Флаг `--profile-ops` добавляет к замеру HTTP отдельную серию с аппаратными таймерами DD. Для неё отключите `RANKWEFT_XDNA_RESIDENT`.

## Руководства

- [Настройка, systemd, удалённый эмбеддер и интеграция с ragctl](docs/model-hub.md)
- [Все маршруты, форматы ответов, лимиты и ошибки](docs/api.md)
- [Воспроизведение замеров, кэши и ограничения](docs/models.md) и [исторический отчёт](docs/npu-benchmarks.md)
- [Диагностика](docs/troubleshooting.md) и [происхождение моделей](THIRD_PARTY.md)
- [Устройство программы и добавление моделей](docs/architecture.md)
- [CI и подготовка исходников для GitHub](CONTRIBUTING.md)

Для проверки без скачивания моделей запустите `./scripts/check`. Лицензия кода — [Apache License 2.0](LICENSE). Веса, токенизаторы, SDK и тестовые PDF распространяются отдельно.
