# Диагностика Model Hub

## Работает ли сервер

После установки из README проверьте локальный сервер на `8877`.

```bash
curl -fsS http://127.0.0.1:8877/api/version
systemctl --user status rankweft-npu.service --no-pager
journalctl --user -u rankweft-npu.service -n 50 --no-pager
```

При ошибке `Cannot bind 127.0.0.1:8877` проверьте `ss -ltnp 'sport = :8877'`. Если порт занят сервером из шага 6, нажмите `Ctrl+C` в его терминале и выполните `systemctl --user restart rankweft-npu.service`.

Для запуска с `model-hub.json` на стандартном порту `8767` используйте следующие команды.

```bash
./run-model-hub --check
curl -fsS http://127.0.0.1:8767/api/status
journalctl --user -u rankweft.service -n 100 --no-pager
```

Hub стартует с выгруженными моделями. Health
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

## Доступ к NPU

Выполните `ls -l /dev/accel/accel0`.

- Если файла нет, проверьте NPU в BIOS и драйвер `amdxdna`. На CachyOS и Arch Linux установите `sudo pacman -S --needed linux-firmware-amd` и перезагрузитесь.
- Если у файла группа `render` с правами чтения и записи, проверьте `id -nG`. Если в списке нет `render`, выполните `sudo usermod -aG render "$USER"`. Выйдите из системы и войдите снова.

## Библиотеки на CachyOS

При ошибке `libncurses.so.6` и наличии `/usr/lib/libncursesw.so.6` создайте локальную ссылку.

```bash
mkdir -p "$HOME/opt/ryzenai-compat/lib"
ln -s /usr/lib/libncursesw.so.6 "$HOME/opt/ryzenai-compat/lib/libncurses.so.6"
```

Если `xrt-smi` не находит `libboost_filesystem.so`, выполните `ldd /opt/xilinx/xrt/bin/unwrapped/xrt-smi`. После обновления Boost пересоберите [XRT и плагин](xdna-linux.md#3-установите-xrt-227) с новой версией библиотек.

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
модели. Поисковый процесс `ragctl` имеет собственный таймер
простоя и может оставаться в памяти отдельно от Hub.

## Ошибки при запуске

- `Port ... is unavailable`. Проверьте `ss -ltn`. Для отдельного сервера задайте `NPU_PORT=8876`, для Hub — `./run-model-hub --port 8877`. Используйте тот же порт в клиенте.
- `Python missing`. Проверьте `server.runtime` и путь до `bin/python`. Для запуска на NPU нужен [отдельный SDK](install.md#3-установите-ryzen-ai-sdk). Проверьте `RYZEN_AI_INSTALLATION_PATH`.
- `Different profile already exists`. Экспортёр не заменяет отличающийся граф. Подготовьте новый каталог модели с исходным ONNX и его внешними тензорами, повторите экспорт через `--model-dir` и укажите каталог в JSON.
- `xrt-smi examine` не видит устройство. Проверьте `uname -r`, `ls -l /dev/accel/accel0` и `journalctl -k -b | grep -i amdxdna`. При ошибке `undefined symbol` сверьте версии XRT и плагина XDNA.
- Сбой прогрева. Сопоставьте фактическую длину графа и профиль. В каталоге кэша проверьте `vitisai_ep_report.json`. После смены SDK задайте новый `embeddings.cache_dir` и повторите загрузку. [Проверка размещения](models.md#подготовка-и-выполнение-с-vitisai).
- Завершение с кодом 137 означает SIGKILL. Проверьте `free -h` и журнал ядра на ошибки нехватки памяти. Коды 139 и 134 означают SIGSEGV и SIGABRT. Для диагностики нужны также журнал запуска и версии библиотек.
