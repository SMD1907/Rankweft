# BGE на AMD Ryzen AI в Linux

Здесь описан запуск BGE-M3 и ранкера через VitisAI. Для [замера скорости с XRT AIE2P](../README.md#как-измерить-скорость) потребуются тот же драйвер и SDK, а также [профиль для длинных текстов](xdna-resident.md#сборка).

## Драйвер и XRT

Проверьте, что NPU включён в настройках компьютера. Подберите драйвер XDNA, прошивку, XRT и плагин для своего устройства и ядра по [инструкции AMD](https://github.com/amd/xdna-driver#linux-compilation-and-installation). Если XRT установлен отдельно, задайте `XILINX_XRT` равным его корневому каталогу и добавьте `"$XILINX_XRT/bin"` в `PATH`.

Выполните проверку от имени пользователя, который будет запускать Hub.

```bash
xrt-smi examine
ls -l /dev/accel/accel0
test -r /dev/accel/accel0 && test -w /dev/accel/accel0 && echo 'NPU OK'
```

Утилита должна показать NPU, последняя команда должна вывести `NPU OK`. Если устройство недоступно, [проверьте права и драйвер](troubleshooting.md#доступ-к-npu).

## Ryzen AI SDK

Установите [Ryzen AI Software для Linux](https://ryzenai.docs.amd.com/en/latest/linux.html) в отдельное окружение с VitisAI. Если SDK уже установлен, укажите каталог, в котором находится его `bin/python`. В Bash из корня Rankweft выполните команды ниже.

```bash
read -r -p 'Полный путь к окружению SDK: ' RYZEN_AI_INSTALLATION_PATH
export RYZEN_AI_INSTALLATION_PATH
test -x "$RYZEN_AI_INSTALLATION_PATH/bin/python"
./rankweft install
./rankweft --check
```

Проверьте путь к Python и наличие `VitisAIExecutionProvider`. Лаунчер ищет пакеты сначала в SDK, затем в окружении Rankweft. В новом терминале и в службе задайте те же переменные. При ошибках импорта проверьте совместимость Python в обоих окружениях. Для создания нового окружения можно передать `--python` установщику [Rankweft](install.md).

## Запуск и проверка

Первый запрос может занять несколько минут. Для запуска без скачивания весов во время запроса [загрузите модели заранее](install.md#модели).

```bash
./rankweft
```

Дождитесь `API listening on http://127.0.0.1:8877`. В другом терминале из корня проекта выполните поиск и проверьте обе модели.

```bash
hub=http://127.0.0.1:8877
.venv/bin/python -m examples.search --url "$hub" --rerank
curl -fsS "$hub/v1/embeddings/health"
curl -fsS "$hub/v1/rerank/health"
```

Пример возвращает фрагменты с полем `relevance_score`. У эмбеддера проверьте `location=local` и `npu_assignment.npu` больше нуля. У ранкера проверьте `npu_assigned=true`. Для VitisAI нужны ненулевое размещение в отчёте и события выполнения при [прогреве](models.md#подготовка-и-выполнение-с-vitisai). Список провайдеров из `--check` сам по себе этого не показывает.

Если запрос не удался, проверьте `/api/status` и [журнал](troubleshooting.md), исправьте причину и повторите запрос. Для автозапуска см. [systemd](model-hub.md#автозапуск).

## Профиль cls1024

На чистой установке без `bulk-defaults.json` локальный Hub выбирает `bge-m3:cls512`. Для входа до 1024 токенов укажите `bge-m3:cls1024` в запросе.

У `cls1024` есть экспериментальные режимы [Dynamic Dispatch](xdna.md) и [XRT AIE2P](xdna-resident.md). При запуске без `--config` лаунчер включает XRT, если в проекте есть `build/next/resident`. Чтобы использовать VitisAI при наличии этого каталога, сбросьте `RANKWEFT_XDNA_PROFILE` и `RANKWEFT_XDNA_RESIDENT` и выполните `./rankweft serve --config config/local-npu.json`.
