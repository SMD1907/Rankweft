# Формулы из PDF в LaTeX

`scripts/pdf_formulas.py` вызывает команду `ragctl ingest formulas`. Docling находит формулы и вырезает их при 288 DPI. OCR получает отдельные изображения, а экспорт сохраняет исходные номера страниц и формулы в UTF-8. Это необязательная интеграция. Если у вас есть исходники соответствующей версии `ragctl` с поддержкой Docling, пример установки из соседнего каталога выглядит так.

```bash
uv tool install --reinstall --python 3.12 "$PWD/../ragctl[docling]"
```

Если Docling уже установлен в окружении `ragctl`, можно использовать исходники соседнего checkout сразу через `export PYTHONPATH="$PWD/../ragctl/src${PYTHONPATH:+:$PYTHONPATH}"`.

| Профиль | Модель | Где работает | Когда использовать |
|---|---|---|---|
| `qwen` | Qwen3-VL-4B-Instruct | AMD XDNA2 через FLM | Сравнить новую модель на формулах с кириллицей. Использует изображение и символы из текстового слоя PDF. |
| `minicpm` | MiniCPM-OCR 1.0 | AMD XDNA2 через FLM | Специализированная модель для вырезанных формул. Использует штатный запрос `Formula Recognition:`. |
| `paddle` (по умолчанию) | PaddleOCR-VL-1.6 | GPU через vLLM | Формулы и кириллица с пакетной обработкой через vLLM. По умолчанию до 8 запросов в работе. |

У семейства Qwen3-VL русский входит в тест многоязычного OCR. Результат именно 4B Q4 на русских формулах нужно измерять отдельно. У MiniCPM-OCR 1.0 показатель CDM для формул в OmniDocBench v1.6 составляет 98,08, у PaddleOCR-VL-1.6 — 97,53. Это результаты полных конвейеров на тестовых PDF, включая детекцию. Готового бэкенда PaddleOCR-VL для AMD XDNA2 в проверенных источниках нет. [Qwen3-VL](https://arxiv.org/abs/2511.21631) · [Реестр моделей FLM](https://github.com/ROCm/FastFlowLM/blob/main/src/model_list.json) · [OmniDocBench](https://github.com/opendatalab/OmniDocBench#end-to-end-evaluation) · [PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL) · [PaddleOCR-VL-1.6 в vLLM](https://recipes.vllm.ai/PaddlePaddle/PaddleOCR-VL-1.6)

Один раз загрузите веса Qwen и запустите существующий Model Hub, если он ещё не запущен:

```bash
flm pull qwen3vl-it:4b
./run-model-hub
```

Во втором терминале экспортируйте нужные страницы:

```bash
python3 -m scripts.pdf_formulas extract document.pdf --profile qwen --pages 3-5 -o formulas.tex
```

Model Hub запускает FLM при первом запросе и держит модель в памяти 5 минут после окончания последнего запроса. Для сравнения передайте `--profile minicpm` команде `extract`. Если `ragctl` с поддержкой формул доступен в отдельном окружении, укажите `--ragctl /path/to/bin/ragctl`. Количество найденных формул зависит от разметки Docling. На сканах текстовый слой может быть пустым. Параметр `--mode image` запускает Qwen без подсказок из текстового слоя. Для отдельного процесса FLM по-прежнему доступна команда `serve`; укажите его `--port` эксперименту `extract` явно.

Команда `extract` читает порт из `model-hub.json`. Для Hub с другим
файлом настроек передайте `--config путь.json`. Явный `--port` имеет
приоритет и подходит для отдельного процесса FLM.

Для отдельного нативного vLLM используйте `serve --profile paddle` и укажите `--port 52629` при экспорте.
Профили FLM по умолчанию отправляют по одному запросу. `--jobs` меняет
число одновременных HTTP-запросов.
[Очередь FLM](https://github.com/ROCm/FastFlowLM/blob/main/docs/docs/instructions/server/index.md#set-request-queue-in-server-mode)

`.tex` содержит фрагменты формул с комментариями о страницах. Для вставки кириллицы в LaTeX-документ используйте XeLaTeX или LuaLaTeX и шрифт с кириллицей. Проверьте похожие символы (`С`/`C`, `х`/`x`) и уровни индексов по оригиналу. При ошибке распознавания новый файл не публикуется. Повторный запуск сохраняет возможность продолжить очередь `ragctl`.

## PaddleOCR в Model Hub на Radeon 880M

Проверьте [условия запуска стороннего кода](../SECURITY.md) перед включением Paddle.

Один раз установите нативный vLLM для ROCm 10.2 из обычного терминала Linux:

```bash
./scripts/install-paddle-rocm.sh
```

Установщик использует Python 3.14 и набор ROCm wheels AMD для `gfx1150` в
`.venv-paddle-rocm`. Последняя проверка выполняет вычисление на GPU и
проверяет платформу vLLM. Нужен доступ к `/dev/kfd` и `/dev/dri/renderD*`
от имени пользователя Hub.
[Установка vLLM на ROCm от AMD](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/vllm.html#install-vllm-using-pip)

Если установка была прервана, запустите скрипт повторно. Готовые
пакеты ROCm переиспользуются. Установщик берёт wheel vLLM напрямую у AMD,
а обычные зависимости, включая совместимый с Numba NumPy, берёт из PyPI.
Предупреждение PyTorch о Triton 3.8 при первой установке ожидаемо для
сборки AMD vLLM.

Для запуска Paddle добавьте в `model-hub.json` секцию `paddle` или обновите
существующую. Сохраните остальные настройки Hub.

```json
{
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

Остановите ранее запущенный отдельный Paddle перед проверкой памяти.
Перезапустите Hub. Paddle обслуживается на общем порту 8767 через
`/v1/chat/completions`. При первом запросе Hub запускает vLLM на
внутреннем loopback-порту. После простоя Hub останавливает vLLM и
его рабочие процессы. Состояние видно в `/api/status` в поле `paddle`.

```bash
python3 -m scripts.pdf_formulas extract "/путь/к/файлу.pdf" \
  --jobs 8 -o paddle.tex
```

Если при первом обращении скачивание весов длится долго, запустите
загрузку через `POST /api/load` с моделью
`PaddlePaddle/PaddleOCR-VL-1.6` и проверьте `/api/status` перед экспортом.
При большом числе формул подберите `--jobs` под `paddle.max_num_seqs`.
Для диагностики захвата графа доступно `paddle.enforce_eager: true`.

## Отдельный контейнер PaddleOCR для сравнения

Запускайте из корня проекта в обычном терминале Linux. Нужны устройства
`/dev/kfd`, `/dev/dri/renderD*` и рабочий доступ к Docker. Лаунчер
использует образ AMD с ROCm 7.2.1 и vLLM 0.16 для `gfx1150`.
Начальная проверка выполняет короткое вычисление через PyTorch ROCm.
API публикуется на loopback, а скачанные веса сохраняются в Docker-томе
`ragctl-paddle-hf`.
[Образ ROCm для Ryzen AI](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/advanced/advancedryz/linux/llm/build-docker-image.html) · [Рецепт PaddleOCR‑VL](https://recipes.vllm.ai/PaddlePaddle/PaddleOCR-VL-1.6)

```bash
python3 -m scripts.pdf_formulas serve --profile paddle --paddle-runtime rocm
```

Дождитесь, пока `curl -fsS http://127.0.0.1:52629/v1/models` вернёт модель.
Во втором терминале замените `document.pdf` на путь к вашему PDF.

```bash
python3 -m scripts.pdf_formulas extract document.pdf   --profile paddle --port 52629 --jobs 8 --pages 3-10 -o paddle.tex
```

Клиент отправляет до восьми вырезок одновременно. vLLM собирает их
в динамические батчи. Начальные параметры для встроенной графики —
FP16, до 8 последовательностей, контекст 8192 и доля памяти GPU 0,65.
Если запуск упирается в память, сначала попробуйте
`--max-num-seqs 4 --max-model-len 4096` у сервера и `--jobs 4` у клиента.
Если ошибка связана с захватом графа, повторите запуск с `--enforce-eager`.

Для замера сравните `--jobs 1`, `4` и `8` на одном диапазоне страниц с
достаточным числом формул. Используйте отдельный `RAGCTL_HOME` на прогон,
чтобы результаты не вернулись из кэша OCR. Общий кэш разметки
`figure-cache` можно переиспользовать, чтобы время Docling не искажало
сравнение. Считайте успешно распознанные формулы в секунду и проверяйте
порядок, индексы и номера. Скорость на Radeon 880M нужно измерить на хосте.

## Контрольный прогон

Контрольная страница [formulas-smoke.tex](../tests/fixtures/formulas-smoke.tex)
содержит три нумерованные формулы. В них есть дробь, кириллический индекс,
степень, интеграл и многострочный блок. С работающим Hub на AMD-хосте
запустите MiniCPM на этой странице:

```bash
check_dir=$(mktemp -d)
xelatex -interaction=nonstopmode -halt-on-error -output-directory="$check_dir" \
  tests/fixtures/formulas-smoke.tex
mkdir "$check_dir/state"
RAGCTL_HOME="$check_dir/state" python3 -m scripts.pdf_formulas extract \
  "$check_dir/formulas-smoke.pdf" --pages 1 --profile minicpm \
  -o "$check_dir/recognized.tex"
cat "$check_dir/recognized.tex"
```

Отдельный каталог состояния исключает результаты прошлых OCR-прогонов.
Сравните с контрольным исходником три номера, кириллический индекс
`ср`, границы суммы и интеграла, степень и число строк. Отдельно
проверяйте повторные фрагменты. В проверенном прогоне Docling выделил
четыре области, потому что последняя строка многострочного блока попала
в отдельную вырезку и в общий блок.
