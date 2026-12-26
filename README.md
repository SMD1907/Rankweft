# Rankweft

Локальный HTTP-сервер для семантического поиска. BGE-M3 превращает текст в вектор из 1024 чисел. BGE Reranker сортирует найденные фрагменты по релевантности запросу. Документы и индекс хранит клиент.

На Ryzen AI 9 365 с [XRT AIE2P](docs/xdna-resident.md) сервер обработал **18 410 токенов/с** через HTTP. [Замер](docs/xdna-profiling.md) включает 720 разных текстов по 1024 токена после прогрева, без кэша векторов.

## Быстрый старт с нуля

Ubuntu 24.04, CPU. Нужен доступ к GitHub, PyPI и Hugging Face. [uv](https://docs.astral.sh/uv/getting-started/installation/) установит Python 3.12 и зависимости. Веса занимают около 2,3 ГБ.

```bash
sudo apt update
sudo apt install -y git curl ca-certificates libgomp1 libstdc++6
curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/SMD1907/Rankweft.git "$HOME/opt/rankweft"
cd "$HOME/opt/rankweft"
./install.sh --download-cpu
NPU_SERVICE=embeddings EMBEDDING_BACKEND=cpu ./run-npu-server
```

После сообщения `[server] HTTP` запустите поиск во втором терминале.

```bash
cd "$HOME/opt/rankweft"
.venv/bin/python -m examples.search --url http://127.0.0.1:8766
```

В ответе три фрагмента с оценкой `cosine`. Для остановки нажмите Ctrl+C в первом терминале.

- [Установка на Linux, Windows и macOS](docs/install.md) · [AMD NPU и ранкер](docs/install.md#amd-xdna2-на-ubuntu-2404) · [Windows и CUDA](docs/windows-cuda.md)
- [Настройка Hub](docs/model-hub.md) · [HTTP API](docs/api.md) · [Генерация и OCR](docs/pdf-formulas.md) · [Диагностика](docs/troubleshooting.md)
- [Модели и скорость](docs/models.md) · [Архитектура](docs/architecture.md) · [Разработка](.github/CONTRIBUTING.md) · [Безопасность](.github/SECURITY.md)

Код — [Apache-2.0](LICENSE). [Модели и сторонние компоненты](docs/third-party.md) имеют свои лицензии.
