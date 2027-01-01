# Формулы из PDF в LaTeX

Для PDF с текстовым слоем сначала попробуйте `pdftotext`. Если нужны формулы в LaTeX, [скрипт экспорта](../scripts/pdf_formulas.py) вызывает `ragctl ingest formulas` и записывает формулы с номерами страниц в UTF-8. Вырезки формул готовит клиент. Для готового изображения достаточно [HTTP-запроса к Hub](api.md#генерация).

Установите [Rankweft](install.md) и отдельно `ragctl` с Docling. Проверьте, что `ragctl ingest formulas --help` показывает параметры `--url`, `--mode` и `--jobs`. Если клиент не входит в `PATH`, укажите путь к нему через `--ragctl`. Выполняйте команды из корня Rankweft в Bash. Вместо `document.pdf` укажите свой файл.

| Профиль | Модель | Как обрабатывает формулы | Одновременных запросов по умолчанию |
|---|---|---|---:|
| `qwen` | `qwen3vl-it:4b` · FLM | Учитывает подсказки из текста PDF | 1 |
| `minicpm` | `minicpm-ocr:1.0` · FLM | Распознаёт вырезки | 1 |
| `paddle` (по умолчанию) | `PaddlePaddle/PaddleOCR-VL-1.6` · vLLM | Распознаёт вырезки на GPU | 8 |

## Экспорт через FLM

Запустите [Hub с FLM](model-hub.md). В примере порт `8877` соответствует запуску через `./rankweft` в Linux.

```bash
python3 -m scripts.pdf_formulas extract document.pdf --port 8877 \
  --profile qwen --pages 3-5 -o formulas.tex
```

Для сканов укажите `--mode image`, для MiniCPM выберите `--profile minicpm`. Без `--port` скрипт ищет `server.port` в файле из `--config` или в `model-hub.json`, затем проверяет `MODEL_HUB_PORT`. Если порт нигде не задан, скрипт обращается к `8767`.

Проверьте в `formulas.tex` номера страниц, индексы и похожие буквы кириллицы и латиницы. Если клиент завершился с ошибкой, скрипт не создаёт выходной файл. Исправьте причину и повторите команду. Для нового прогона выберите другое имя файла, чтобы сохранить предыдущий результат.

## PaddleOCR в Hub

На Linux нужны GPU с поддержкой ROCm и доступ к `/dev/kfd` и `/dev/dri/renderD*` от имени пользователя Hub. Перед запуском проверьте, доверяете ли вы [коду модели](../.github/SECURITY.md). Параметр vLLM `--trust-remote-code` разрешает его выполнение.

В [руководстве AMD](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/vllm.html) выберите свой GPU, ROCm и способ установки `pip`. Сверьте сборку vLLM с [требованиями модели](https://recipes.vllm.ai/PaddlePaddle/PaddleOCR-VL-1.6). Если для этой комбинации есть пакеты, запишите в `rocm-requirements.txt` ссылки на совместимые файлы `.whl` для PyTorch, vLLM и требуемых компонентов ROCm, по одной на строку. Не вставляйте команды оболочки в этот файл.

```bash
./scripts/install-paddle-rocm.sh rocm-requirements.txt
```

Установщик создаёт `.venv-paddle-rocm` через `uv`. Если для выбранных пакетов нужен другой интерпретатор, передайте его вторым аргументом при создании окружения. Скрипт проверяет зависимости, платформу vLLM и вычисление на GPU. При успехе последняя проверка выводит `[paddle] ROCm` и имя устройства. При ошибке загрузки пакетов проверьте ссылки и повторите команду. Скрипт повторно использует только созданное им окружение.

Если у вас уже есть окружение vLLM, в том числе от прежнего установщика, укажите путь к его Python в `paddle.python`. Проверьте его командой `"$PADDLE_PYTHON" hub_runtime/paddle_worker.py --check`, задав `PADDLE_PYTHON` равным тому же пути.

Для запуска без SDK создайте в корне проекта файл `model-hub.json` со следующими настройками. Если Hub уже настроен, добавьте или измените только секцию `paddle`. Относительный путь к Python отсчитывается от каталога файла настроек.

```json
{
  "server": {"runtime": "uv", "port": 8767},
  "paddle": {
    "enabled": true,
    "python": ".venv-paddle-rocm/bin/python",
    "idle_seconds": 300,
    "startup_timeout": 180,
    "max_num_seqs": 8,
    "max_model_len": 8192,
    "gpu_memory_utilization": 0.65
  }
}
```

Запустите `./rankweft serve --config model-hub.json`. Во втором терминале выполните команду экспорта.

```bash
python3 -m scripts.pdf_formulas extract document.pdf --config model-hub.json --jobs 8 -o paddle.tex
```

При первом запросе к `/v1/chat/completions` Hub запускает vLLM на внутреннем порту. После простоя он завершает процесс и его дочерние процессы. Состояние видно в поле `paddle` ответа `/api/status`. Если загрузка весов занимает много времени, [загрузите модель заранее](api.md) под именем `PaddlePaddle/PaddleOCR-VL-1.6`. При ошибке захвата графа попробуйте `"enforce_eager": true` в секции `paddle`.

## Отдельный контейнер PaddleOCR для сравнения

Выберите в [руководстве AMD](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/vllm.html) образ Docker с ROCm и vLLM для вашего GPU. В режиме `--paddle-runtime rocm` укажите полное имя образа с тегом через `--rocm-image`.

```bash
read -r -p 'Образ vLLM для ROCm: ' image
python3 -m scripts.pdf_formulas serve --profile paddle --paddle-runtime rocm --rocm-image "$image"
```

Docker передаёт в контейнер устройства `/dev/kfd` и `/dev/dri`. Перед запуском vLLM код в контейнере проверяет вычисление на GPU через PyTorch. API доступен на локальном адресе, веса сохраняются в томе `ragctl-paddle-hf`.

Во втором терминале дождитесь, пока первая команда вернёт модель, затем запустите экспорт.

```bash
curl -fsS http://127.0.0.1:52629/v1/models
python3 -m scripts.pdf_formulas extract document.pdf --profile paddle \
  --port 52629 --jobs 8 --pages 3-10 -o paddle.tex
```

По умолчанию сервер использует FP16, до 8 последовательностей, контекст 8192 токена и долю памяти GPU 0,65. При нехватке памяти попробуйте `--max-num-seqs 4 --max-model-len 4096` у сервера и `--jobs 4` у клиента. При ошибке захвата графа повторите запуск с `--enforce-eager`.

Сравните `--jobs 1`, `4` и `8` на одном диапазоне страниц. Выделите отдельный `RAGCTL_HOME` на прогон, чтобы не брать результаты из кэша OCR. Если клиент позволяет использовать общий кэш разметки `figure-cache`, сохраните его между прогонами. Считайте успешно распознанные формулы в секунду и проверяйте порядок, индексы и номера.

## Контрольный прогон

Для [контрольной страницы](../tests/fixtures/formulas-smoke.tex) нужны XeLaTeX и шрифт DejaVu Serif. Запустите Hub с MiniCPM и укажите порт своего сервера.

```bash
check_dir=$(mktemp -d)
xelatex -interaction=nonstopmode -halt-on-error -output-directory="$check_dir" \
  tests/fixtures/formulas-smoke.tex
mkdir "$check_dir/state"
RAGCTL_HOME="$check_dir/state" python3 -m scripts.pdf_formulas extract \
  "$check_dir/formulas-smoke.pdf" --pages 1 --profile minicpm --port 8877 \
  -o "$check_dir/recognized.tex"
cat "$check_dir/recognized.tex"
```

Сверьте с исходником три номера, дробь, кириллический индекс `ср`, границы суммы и интеграла, степень и число строк. Проверьте, нет ли повторов. В контрольном прогоне Docling выделил четыре области для трёх формул. Последняя строка многострочного блока попала и в отдельную вырезку, и в общий блок.
