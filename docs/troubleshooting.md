# Диагностика

## Установка

| Сообщение или симптом | Что сделать |
|---|---|
| `uv not found` | Установите [uv](https://docs.astral.sh/uv/getting-started/installation/), проверьте `uv --version` из того же терминала и повторите `./rankweft install` |
| `not managed`, `incomplete or linked`, `linked environment` или `overlaps the AMD SDK` | Укажите новый каталог через `--venv`. Сохраните тот же путь в `MODEL_HUB_VENV` для запуска и `pull` |
| `Python missing` | Сверьте путь из ошибки с выбранным режимом. Для NPU проверьте `RYZEN_AI_INSTALLATION_PATH`, для CPU проверьте `MODEL_HUB_VENV` и `EMBEDDING_VENV` |
| Сбой скачивания | Проверьте доступ к источнику пакетов или [репозиторию модели](third-party.md), права на каталог и свободное место. Повторите `install` или `pull` с прежними параметрами |
| `Existing model file conflicts`, `Different profile already exists` или `Incomplete … download` | Сохраните старые файлы. Подготовьте [модель](install.md#модели) в новом каталоге и укажите его серверу |
| `External data path escapes model directory` | Поместите внешние тензоры рядом с ONNX-графом. Символьная ссылка на веса за пределами каталога может вызвать эту ошибку |

## Работает ли сервер

Проверьте адрес, который сервер напечатал при запуске. Для локального Hub на Linux выполните следующие команды.

```bash
hub=http://127.0.0.1:8877
curl -fsS "$hub/api/version"
curl -fsS "$hub/api/status"
```

С `model-hub.json` из шаблона и в Windows используйте порт `8767`. Для [отдельного сервера](standalone.md) проверяйте `/v1/models` на его порту. Сразу после запуска модели могут быть выгружены. Ответ 503 от `/v1/embeddings/health` до первого запроса в этом случае ожидаем.

Если порт занят, найдите слушающий процесс. В Linux для порта `8877` подойдёт `ss -ltnp 'sport = :8877'`. Для второго экземпляра укажите свободный порт через `./rankweft --port` или `NPU_PORT` в режиме `standalone`. Измените адрес в клиенте.

При ошибке загрузки в Hub смотрите `last_error` в `/api/status`, сведения о модели в `/api/show?model=ИМЯ` и состояние задания в `/api/jobs/ID`. Для [службы systemd](model-hub.md#автозапуск) используйте её имя.

```bash
unit=rankweft-npu.service
systemctl --user status "$unit" --no-pager
journalctl --user -u "$unit" -n 50 --no-pager
```

## Доступ к NPU

Выполните `ls -l /dev/accel/accel0` и `id -nG` от имени пользователя службы.

- Если устройства нет, проверьте настройки BIOS, драйвер `amdxdna` и прошивку. Посмотрите журнал ядра командой `journalctl -k -b | grep -i amdxdna`.
- Если устройству назначена группа с правом чтения и записи, проверьте членство пользователя в этой группе. После изменения групп войдите в систему заново.
- Если `xrt-smi examine` не видит NPU или сообщает `undefined symbol`, сверьте драйвер, XRT и плагин по [инструкции AMD](xdna-linux.md#драйвер-и-xrt).
- Если в `./rankweft --check` нет `VitisAIExecutionProvider`, проверьте Python из вывода команды. Обычная сборка ONNX Runtime для CPU не заменяет сборку из SDK.
- При сбое прогрева сверьте длину графа и профиль, проверьте [отчёт VitisAI](models.md#подготовка-и-выполнение-с-vitisai). После смены SDK для повторной компиляции укажите новый `embeddings.cache_dir`.

### Зависимости xrt-smi

Если при запуске `xrt-smi` появляется `error while loading shared libraries`, проверьте, какие библиотеки нужны установленной утилите. Укажите корневой каталог XRT в `XILINX_XRT`. Если исполняемый файл находится в `bin/unwrapped`, выполните команду ниже.

```bash
ldd "$XILINX_XRT/bin/unwrapped/xrt-smi" | grep 'not found'
```

Например, после обновления Boost утилита может искать прежние версии `libboost_filesystem`, `libboost_program_options` и `libboost_container`. Установите совместимые пакеты XRT и Boost для своего дистрибутива и повторите `xrt-smi examine`. Для дополнительных библиотек лаунчер Rankweft читает `RYZENAI_COMPAT_DIR`. Строка `NPU OK` из инструкции подтверждает только права доступа к устройству.

## На каком сервере выполнен запрос

Для Hub с [удалённым маршрутом](model-hub.md#удалённые-эмбеддинги) проверьте заголовок `X-Embedding-Location`.

```bash
curl -fsS -D - -o /dev/null http://127.0.0.1:8767/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"bge-m3:cls1024","input":"Проверка маршрута"}'
```

Значение `remote` указывает на удалённый сервер, `local` на локальную сессию. При неожиданном переходе на локальную модель проверьте `embedding_route.last_error` в `/api/status`, адрес, токен, профиль и ограничение по SSID. Пока локальная модель в памяти, Hub приостанавливает фоновые проверки.

## Память

Эмбеддер, ранкер и FLM выгружаются независимо. В `/api/status` проверьте `loaded`, `reranker.loaded` и `flm.loaded`. Сравните память службы во время запроса и после выгрузки командой `systemctl --user show "$unit" -p MainPID -p MemoryCurrent`. Значение `MemoryCurrent` указано в байтах.

При коде выхода 137 проверьте `free -h` и журнал ядра на нехватку памяти. Сам по себе код не устанавливает причину остановки. При кодах 139 и 134 сохраните журнал запуска и сведения о библиотеках. Перед отправкой [удалите личные данные](../.github/SECURITY.md).
