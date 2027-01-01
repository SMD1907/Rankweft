# Разработка Rankweft

## Проверки

В Linux нужны Git, Bash, tar, Python и [uv](https://docs.astral.sh/uv/getting-started/installation/). Для тестов Rust установите Cargo и Rust 1.88 или новее. Тесты Python открывают временные порты на loopback. Для первого запуска нужен доступ к PyPI. Модели и SDK для CI не требуются.

```bash
./scripts/check
```

В Linux проверено на Python 3.12 и 3.13. Для второго запуска задайте `UV_PYTHON` по [матрице CI](workflows/ci.yml). Сценарий создаёт раздельные окружения `.venv-ci` и `.venv-ci-313`. [Хук pre-commit](../.pre-commit-config.yaml) запускает ту же проверку. Для точечного запуска после установки зависимостей используйте команды ниже.

```bash
.venv-ci/bin/python -m pytest -q tests/test_manager.py tests/test_model_hub_routing.py
.venv-ci/bin/ruff check .
.venv-ci/bin/ruff format --check .
```

[GitHub Actions](workflows/ci.yml) запускает проверки при push, pull request и вручную.

- В Linux проверяются `uv.lock`, зависимости, Ruff, локальные ссылки, заголовки разделов и состав архива. В распакованном архиве выполняются установка без весов, `bash -n`, оба режима `rankweft --check`, тесты Rust и pytest. Порог покрытия `hub_runtime` равен 80%. Локально при отсутствии Cargo тесты Rust пропускаются.
- В Windows проверяются настройки, маршруты, очередь, жизненный цикл и экспорт графов FP32/FP16. Эти тесты выполняются на CPU. [Проверка CUDA](../docs/windows-cuda.md) требует NVIDIA.
- После успеха на обеих платформах CI сохраняет архив исходников и SHA-256 на 14 дней.

## Реальные устройства

[Установите SDK и модели](../docs/install.md), загрузите оба графа на NPU для создания кэшей и освободите устройство.

```bash
./rankweft --check
./rankweft standalone --check
.venv-ci/bin/python -m scripts.check_hardware --profile bge-m3:cls1024
```

Сценарий использует [локальную конфигурацию](../config/local-npu.json) без удалённого маршрута. Он открывает свободные порты, проверяет размерность, норму, провайдеры, размещение, выгрузку и совпадение оценок двух ранкеров. После завершения он закрывает свои процессы. Пути к весам задают `NPU_EMBEDDING_DIR` и `NPU_MODEL_DIR`.

Для новых профилей проверьте [длинные входы и качество](../docs/models.md). Для [Dynamic Dispatch](../docs/xdna.md) и [XRT](../docs/xdna-resident.md) проверьте маршруты на 576, 577, 1023 и 1024 токенах. Компиляция ядра и выполнение на NPU требуют хоста с SDK.

## Изменения и архив

Опишите проблему и затронутые клиенты. Добавьте тест, который воспроизводит ошибку. Для несовместимых изменений опишите переход. Используйте формат [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).

Зависимости меняются в [pyproject.toml](../pyproject.toml) и фиксируются командой `uv lock`. Группа `cpu` содержит обычный ONNX Runtime. Группа `ci` добавляет тестовые инструменты. Для VitisAI, CUDA и ROCm используются отдельные окружения.

Добавьте пути новых файлов в [список релиза](../scripts/release-files.txt). Режим `--tracked` сверяет его с индексом Git. Перед проверкой включите в индекс все добавления, переносы и удаления.

```bash
LC_ALL=C sort -u scripts/release-files.txt -o scripts/release-files.txt
./scripts/check --tracked
(cd dist && sha256sum --check rankweft.tar.gz.sha256)
tar -tzf dist/rankweft.tar.gz
```

Архив содержит только исходники из списка. Проверьте отсутствие приватных данных, локальных конфигураций, токенов, весов и документов. [Лицензия](../LICENSE) · [Сторонние компоненты](../docs/third-party.md) · [Безопасность](SECURITY.md).
