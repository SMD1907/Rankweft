# BGE-M3 на Windows с NVIDIA CUDA

В этом режиме Hub обслуживает эмбеддинги. Профили `cls512` и `cls1024` используют общий граф с динамической длиной и размером пакета. Каждый вектор содержит 1024 числа и имеет единичную L2-норму.

## Установка

Установите Python с командой `py`, [uv](https://docs.astral.sh/uv/getting-started/installation/), [Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) и [драйвер NVIDIA](https://www.nvidia.com/en-us/drivers/). Сверьте совместимость CUDA и cuDNN с [ONNX Runtime GPU](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html). Проверьте, что `nvidia-smi` видит видеокарту.

Распакуйте исходники или клонируйте репозиторий. Откройте PowerShell в каталоге с файлом `rankweft`.

```powershell
py -3 rankweft install
py -3 rankweft --check
```

Установщик создаёт `.venv-cuda` и запрашивает пакет `onnxruntime-gpu` с зависимостями CUDA и cuDNN. Обычную сборку `onnxruntime` в это окружение не устанавливайте. Если используете `--venv`, задайте тот же путь в `$env:MODEL_HUB_VENV` и замените `.venv-cuda` в командах ниже.

При первом запуске `--check` или сервера лаунчер копирует [шаблон](../config/model-hub.windows.example.json) в `model-hub.windows.json`, если файла ещё нет. В выводе проверки найдите `CUDAExecutionProvider`. Если провайдер не появился, проверьте DLL.

```powershell
.\.venv-cuda\Scripts\python.exe -c "import onnxruntime as ort; ort.preload_dlls(); ort.print_debug_info()"
```

## Запуск и проверка

```powershell
py -3 rankweft pull bge-m3
py -3 rankweft
```

Команду `pull` можно пропустить. Тогда сервер подготовит динамический граф `onnx/bge-m3-cls-dynamic.onnx` при первом запросе. Если загрузка прервалась, проверьте доступ к Hugging Face и повторите `pull`. Для другого файла настроек передайте `--config` командам `pull` и `serve`.

Во втором окне PowerShell отправьте запрос.

```powershell
$hub = "http://127.0.0.1:8767"
$body = '{"model":"bge-m3:cls1024","input":"CUDA test"}'
$null = Invoke-RestMethod "$hub/v1/embeddings" -Method Post -ContentType "application/json" -Body $body
Invoke-RestMethod "$hub/v1/embeddings/health"
```

Проверьте `backend=cuda`, `CUDAExecutionProvider` в списке провайдеров, `variant=bge-m3:cls1024` и `max_tokens=1024`. При прогреве Hub проверяет события выполнения на CUDA. До загрузки health может вернуть 503. Ошибки видны в `/api/status`. По шаблону Hub выгружает модель после 1800 секунд простоя.

## Доступ с другого компьютера

Для локального запуска оставьте `127.0.0.1`. Для доверенной сети укажите в `model-hub.windows.json` адрес сетевого интерфейса в `server.host` и длинный случайный токен в `server.api_token`. Перезапустите Hub. Ограничьте входящий порт в брандмауэре адресом клиента. HTTP передаёт текст и токен открыто. [Правила доступа](../.github/SECURITY.md).

На Linux настройте [удалённые эмбеддинги](model-hub.md#удалённые-эмбеддинги). Проверьте `X-Embedding-Location: remote` в ответе на запрос к Linux Hub. Для автозапуска в Планировщике заданий укажите `py.exe`, аргументы `-3 rankweft` и каталог проекта как рабочий.

## FP16

Остановите свой тестовый сервер клавишами Ctrl+C. Сохраните исходные файлы FP32.

```powershell
.\.venv-cuda\Scripts\python.exe -m scripts.prepare_cuda_fp16 --config model-hub.windows.json --verify cuda
```

Экспорт создаёт отдельные файлы в `onnx/cuda-fp16/` внутри каталога модели. Проверка последовательно запускает FP32 и FP16 на GPU и сравнивает шесть векторов, включая два входа по 1024 токена. Минимальный допустимый косинус равен 0,997.

После успешной проверки задайте `"cuda_precision": "fp16"` в `embeddings`, запустите Hub и проверьте `precision` после запроса. Для возврата задайте `"fp32"` и перезапустите сервер.

## Скорость

Шаблон ограничивает пакет восемью строками и 4096 токенами с заполнением. В один запуск помещается до четырёх фрагментов по 1024 токена. При нехватке видеопамяти уменьшите `batch_tokens`. Для сравнения задайте `"ram_cache": 0` и используйте одинаковые тексты. Расход памяти показывает `nvidia-smi -l 1`.

Для прямого замера на локальном адресе без токена выполните в PowerShell следующую команду.

```powershell
.\.venv-cuda\Scripts\python.exe -m benchmarks.bench_embeddings --url http://127.0.0.1:8767/v1/embeddings --total 256 --batch 16 --concurrency 4
```

Для измерения через настроенный Linux Hub выполните в Bash ту же проверку с `--require-remote`. При переходе на локальный NPU замер остановится.

```bash
python3 -m benchmarks.bench_embeddings --url http://127.0.0.1:8767/v1/embeddings \
  --total 256 --batch 16 --concurrency 4 --require-remote
```

Для сравнения качества FP32 с NPU сначала задайте `embeddings.cuda_tf32` значение 0. Повторите с TF32 и проверьте косинус и порядок результатов на одинаковых запросах, включая тексты длиннее 512 токенов.
