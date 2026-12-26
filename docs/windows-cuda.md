# BGE-M3 на Windows с NVIDIA CUDA

Этот режим Hub обслуживает эмбеддинги. Профили `cls512` и `cls1024` используют общий граф с динамической длиной и размером пакета. Результат — нормализованный CLS из 1024 чисел.

## Установка

В PowerShell установите [Git](https://git-scm.com/install/windows), [uv](https://docs.astral.sh/uv/getting-started/installation/) и [библиотеки Visual C++ x64](https://aka.ms/vc14/vc_redist.x64.exe).

```powershell
winget install -e --id Git.Git
winget install -e --id astral-sh.uv
winget install -e --id Microsoft.VCRedist.2015+.x64
```

Откройте новый PowerShell.

```powershell
git clone https://github.com/SMD1907/Rankweft.git "$HOME\Rankweft"
Set-Location "$HOME\Rankweft"
```

Установите [драйвер NVIDIA](https://www.nvidia.com/en-us/drivers/) с поддержкой актуальных библиотек CUDA 12.x и проверьте его командой `nvidia-smi`. Библиотеки CUDA и cuDNN ставятся вместе с [ONNX Runtime GPU](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

```powershell
uv venv --python 3.12 .venv-cuda
$python = ".\.venv-cuda\Scripts\python.exe"
uv pip install --python $python "onnxruntime-gpu[cuda,cudnn]==1.26.0" "transformers>=4.49,<5" "huggingface-hub>=0.34,<1" numpy onnx flask waitress sentencepiece
& $python -m scripts.download_bge fp32
& $python -m scripts.prepare_long_profiles --dynamic
.\run-model-hub.cmd
```

Аргумент `fp32` выбирает исходные веса FP32 для экспорта в CUDA. При наличии токенизатора, `bge-m3\onnx\model.onnx` и `model.onnx_data` пропустите загрузку. Экспорт создаёт `bge-m3\onnx\bge-m3-cls-dynamic.onnx` рядом с весами. В `.venv-cuda` оставляйте только сборку `onnxruntime-gpu`.

Лаунчер копирует [шаблон](../config/model-hub.windows.example.json) в `model-hub.windows.json` при первом запуске. Для другого файла используйте `.\run-model-hub.cmd путь.json`. Сервер слушает `127.0.0.1:8767`. Первый запрос загружает модель. Таймер выгрузки `embeddings.idle_seconds` равен 1800 секундам.

## Проверка

Во втором PowerShell из корня проекта отправьте запрос.

```powershell
$hub = "http://127.0.0.1:8767"
$body = '{"model":"bge-m3:cls1024","input":"CUDA test"}'
$null = Invoke-RestMethod "$hub/v1/embeddings" -Method Post -ContentType "application/json" -Body $body
Invoke-RestMethod "$hub/v1/embeddings/health"
```

Ожидаются `backend=cuda`, `CUDAExecutionProvider`, `variant=bge-m3:cls1024` и `max_tokens=1024`. До загрузки health может вернуть 503. Ошибки видны в `/api/status`. Для диагностики DLL выполните команду ниже.

```powershell
.\.venv-cuda\Scripts\python.exe -c "import onnxruntime as ort; ort.preload_dlls(); ort.print_debug_info()"
```

## Доступ с другого компьютера

Оставьте loopback для локального запуска. Для доверенной сети укажите в `model-hub.windows.json` адрес сетевого интерфейса в `server.host` и длинный случайный токен в `server.api_token`. Перезапустите Hub. Ограничьте входящий TCP-порт 8767 в брандмауэре адресом клиента. HTTP передаёт текст и токен открыто. [Правила доступа](../.github/SECURITY.md).

На Linux настройте [маршрут с локальным резервом](model-hub.md#эмбеддинги-на-пк-с-локальным-резервом). Для `remote_embeddings.url` используйте адрес ПК без `/v1`. Для `remote_embeddings.token` задайте тот же токен. Проверьте `X-Embedding-Location: remote` в ответе на запрос к Linux Hub. Поднять Windows-сервер при входе в систему можно через Планировщик заданий с командой `run-model-hub.cmd`.

## FP16

Остановите запущенный в терминале CUDA-сервер через Ctrl+C. Подготовьте отдельную копию весов.

```powershell
.\.venv-cuda\Scripts\python.exe -m scripts.prepare_cuda_fp16 --config model-hub.windows.json --verify cuda
```

Экспорт пишет в `bge-m3/onnx/cuda-fp16/`. Проверка последовательно запускает FP32 и FP16 на GPU и сравнивает шесть векторов, включая два входа по 1024 токена. Порог косинуса — 0,997.

После успешной проверки задайте `"cuda_precision": "fp16"` в `embeddings`, запустите Hub и проверьте `precision` после инференса. Для возврата задайте `"fp32"` и перезапустите сервер. Сохраните исходные файлы FP32.

## Скорость

Шаблон ограничивает пакет восемью строками и 4096 токенами с учётом заполнения. Это до четырёх фрагментов по 1024 в одном запуске. При нехватке VRAM уменьшите `batch_tokens`. Для сравнения задайте `"ram_cache": 0` и используйте одинаковые тексты. Контроль памяти — `nvidia-smi -l 1`.

Для прямого локального замера при настройках loopback без токена используйте PowerShell.

```powershell
.\.venv-cuda\Scripts\python.exe -m benchmarks.bench_embeddings --url http://127.0.0.1:8767/v1/embeddings --total 256 --batch 16 --concurrency 4
```

Для измерения через Linux Hub с настроенным маршрутом выполните команду на Linux.

```bash
.venv/bin/python -m benchmarks.bench_embeddings --url http://127.0.0.1:8767/v1/embeddings \
  --total 256 --batch 16 --concurrency 4 --require-remote
```

Флаг `--require-remote` останавливает замер при переходе на локальный NPU. Для сравнения качества FP32 с NPU сначала задайте `embeddings.cuda_tf32` значение 0. Повторите с TF32 и проверьте косинус и порядок результатов на одинаковых запросах, включая тексты длиннее 512 токенов.
