# BGE-M3 на Windows с RTX 3060 Ti

Windows использует тот же Model Hub в режиме эмбеддингов. Для совместимости с
`bge-m3:cls1024` скопируйте с ноутбука **тот же граф, веса и токенизатор**.
Профиль использует до 1024 токенов вместе со спецтокенами, берёт первый
токен (CLS), нормализует вектор и возвращает 1024 числа. Пакеты на GPU имеют
динамические размер и длину. Динамический CLS-граф использует те же FP32-веса
и передаёт на CPU только один вектор на фрагмент.

## Подготовка

1. Установите [драйвер NVIDIA](https://www.nvidia.com/en-us/drivers/),
   [Python 3.12 x64](https://www.python.org/downloads/windows/) и
   [Microsoft Visual C++ Redistributable x64](https://aka.ms/vc14/vc_redist.x64.exe).
   Проверьте драйвер командой `nvidia-smi`.
2. Перенесите этот проект на ПК. В `bge-m3` скопируйте файлы токенизатора и
   конфигурации с ноутбука. В `bge-m3\onnx` положите исходные `model.onnx`
   и `model.onnx_data` из той же установки. Веса занимают около 2,3 ГБ.
3. Откройте PowerShell в корне проекта. Версия ONNX Runtime ниже имеет
   Windows wheel для Python 3.12 и использует CUDA 12.8 и cuDNN 9. Дополнения
   `cuda,cudnn` устанавливают необходимые библиотеки в окружение.
   [Матрица совместимости и загрузка DLL](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

```powershell
py -3.12 -m venv .venv-cuda
$python = ".\.venv-cuda\Scripts\python.exe"
& $python -m pip install "onnxruntime-gpu[cuda,cudnn]==1.26.0" "transformers>=4.49,<5" numpy onnx flask waitress sentencepiece
& $python -m scripts.prepare_long_profiles --dynamic
```

Команда создаёт `bge-m3\onnx\bge-m3-cls-dynamic.onnx` рядом с исходными
файлами. Для диагностики DLL выполните
`& $python -c "import onnxruntime as ort; ort.preload_dlls(); ort.print_debug_info()"`.
Оставьте в этом окружении только одну сборку ONNX Runtime, `onnxruntime-gpu`.

## Запуск

В PowerShell из корня проекта запустите:

```powershell
.\run-model-hub.cmd
```

Первый запуск создаст `model-hub.windows.json` из
[шаблона Windows](../config/model-hub.windows.example.json) и поднимет
HTTP-сервер на `127.0.0.1:8767`. Все настройки сервера и CUDA находятся
в этом JSON. Для доступа с ноутбука задайте `server.host` равным адресу
ПК в домашней сети, например `192.168.1.50`, и заполните
`server.api_token`. Укажите тот же токен на ноутбуке в
`remote_embeddings.token` и перезапустите сервер. IP удобно закрепить
в DHCP роутера.

Если на ПК уже есть настроенный `model-hub.json`, можно запустить его
напрямую:

```powershell
.\run-model-hub.cmd model-hub.json
```

До первого запроса модель выгружена. Проверки health со стороны ноутбука
не загружают её. После последнего завершённого запроса модель остаётся в
памяти **30 минут**, затем сессия освобождается. Это время задаёт
`embeddings.idle_seconds` (1800 секунд). В `/api/status` поля `loaded` и
`idle_seconds_remaining` показывают состояние модели и остаток таймера.

Из PowerShell **с правами администратора** добавьте входящее правило
брандмауэра. Используйте профиль Windows «Частная сеть». При возможности
укажите IP ноутбука вместо `LocalSubnet`.

```powershell
New-NetFirewallRule -DisplayName "Rankweft BGE-M3" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8767 -Profile Private -RemoteAddress LocalSubnet
```

HTTP передаёт токен и текст открытым трафиком. Используйте этот адрес внутри
своей доверенной сети и оставьте порт закрытым на роутере. Через HTTPS можно
подключить обратный прокси, если нужен доступ через другую сеть. Чтобы сервер
был доступен после включения ПК, добавьте `run-model-hub.cmd` в Планировщик заданий Windows с запуском
при входе в систему. Для существующего конфига передайте его имя как аргумент.

## Проверка и настройки RTX 3060 Ti

Откройте второй PowerShell, укажите тот же токен и проверьте ответ. Во время
простоя с выгруженным эмбеддером обычный health возвращает 503. Первый
запрос эмбеддинга загружает модель. После прогрева ожидаются `backend: cuda`,
`CUDAExecutionProvider`, `variant: bge-m3:cls1024` и `max_tokens: 1024`.

```powershell
$headers = @{ Authorization = "Bearer ВАШ_ТОКЕН" }
$hub = "http://192.168.1.50:8767"
$body = '{"model":"bge-m3:cls1024","input":"Проверка CUDA"}'
$null = Invoke-RestMethod "$hub/v1/embeddings" -Method Post -Headers $headers -ContentType "application/json" -Body $body
Invoke-RestMethod "$hub/v1/embeddings/health" -Headers $headers
Invoke-RestMethod "$hub/api/ps" -Headers $headers
```

Движок проверяет события CUDA при запуске. Ошибку загрузки можно увидеть в
`GET /api/ps`. Начните с физического батча до 8 и бюджета 4096 токенов
с учётом паддинга. Это до четырёх фрагментов по 1024 в одном запуске.
Настройки ноутбука остаются HTTP-пакет 16, параллелизм 4. Для замеров
отключите RAM-кэш через `embeddings.ram_cache: 0` и сравните бюджеты 4096 и
8192 на одинаковых фрагментах. Следите за VRAM в `nvidia-smi -l 1`.
Уменьшите бюджет при ошибке выделения памяти.

На ноутбуке настройте [маршрут до ПК](model-hub.md#эмбеддинги-на-пк-с-локальным-резервом)
и запустите замер. Перед сравнением проверьте в health поле `location`.

```bash
python3 -m benchmarks.bench_embeddings --url http://127.0.0.1:8767/v1/embeddings \
  --total 256 --batch 16 --concurrency 4 --require-remote
```

Флаг `--require-remote` останавливает замер при недоступности ПК или
переключении на NPU. Если ПК доступен с выгруженным эмбеддером, первый
запрос прогревает модель вне измеряемого интервала.

### FP16 для ускорения CUDA

Остановите сервер на ПК и выполните из корня проекта в PowerShell:

```powershell
.\.venv-cuda\Scripts\python.exe -m scripts.prepare_cuda_fp16 --config model-hub.windows.json --verify cuda
```

Если используете прежний `model-hub.json`, укажите его в `--config`.
Экспорт создаёт отдельную папку `bge-m3/onnx/cuda-fp16/` с графом и весами.
`--verify cuda` последовательно запускает FP32 и FP16 на GPU и проверяет
косинус шести векторов, включая два входа по 1024 токена. Порог — 0,997.
Исходный CLS-граф и его веса нужны для сравнения и возврата к FP32.

После успешной проверки в разделе `embeddings` задайте
`"cuda_precision": "fp16"` и запустите Hub. Повторите замер на том же
входе и с тем же батчем. Для контрольных прогонов используйте
`"ram_cache": 0`. Health и бенчмарк показывают `precision=fp16`; при
холодном запуске это выбранный режим, а фактическое выполнение CUDA
подтверждается прогревом. Для возврата задайте `"cuda_precision": "fp32"`
и перезапустите сервер. Перед использованием FP16 с рабочей коллекцией
сравните результаты поиска на контрольных запросах.

### Замер непосредственно на ПК

Запустите из корня проекта в PowerShell. Команда берёт адрес и токен из
`model-hub.windows.json`, прогревает модель и измеряет следующие 256 фрагментов.
Сервер считает токены с помощью BGE-M3. Замер включает локальный HTTP,
токенизацию и инференс CUDA. Пакеты отправляются последовательно.

```powershell
$cfg = Get-Content .\model-hub.windows.json -Raw | ConvertFrom-Json
$url = "http://$($cfg.server.host):$($cfg.server.port)/v1/embeddings"
$headers = @{ Authorization = "Bearer $($cfg.server.api_token)" }
$run = [guid]::NewGuid().ToString("N")
$text = "This section describes a feature and its dependencies. " * 70

function Send-Batch($batch) {
    $items = @(0..15 | ForEach-Object { "$run $batch $_ $text" })
    $body = @{ model = "bge-m3:cls1024"; input = $items; encoding_format = "base64" }
    Invoke-RestMethod $url -Method Post -Headers $headers -ContentType "application/json" -Body ($body | ConvertTo-Json -Compress)
}

$null = Send-Batch -1
$timer = [Diagnostics.Stopwatch]::StartNew()
$tokens = 0
foreach ($batch in 0..15) {
    $tokens += (Send-Batch $batch).usage.total_tokens
}
$timer.Stop()
"{0:N0} токенов/с — {1} токенов за {2:N2} с" -f ($tokens / $timer.Elapsed.TotalSeconds), $tokens, $timer.Elapsed.TotalSeconds
```

### Сравнение с NPU

Для проверки совместимости получите векторы на обоих устройствах для
одинаковых фрагментов, включая русский текст и запросы длиной более 512
токенов. Сравните косинус и порядок результатов поиска на контрольных
вопросах из вашей коллекции. Для базового сравнения на ПК задайте
`embeddings.cuda_tf32: 0`, затем включите TF32 и повторите тест. Метрики
пропускной способности и максимальный пакет зависят от длины текста и
свободной VRAM.
