# Rankweft

Локальный HTTP-сервер для семантического поиска на **AMD Ryzen AI XDNA2**. BGE-M3 кодирует текст в вектор из 1024 чисел. BGE Reranker сортирует найденные фрагменты по релевантности запросу.

**15 454–18 410 входных токенов/с на NPU Ryzen AI 9 365** через HTTP. В [трёх замерах XRT AIE2P](docs/xdna-profiling.md) все 24 блока BGE-M3 выполнялись на NPU. В каждой серии после прогрева сервер обработал 720 разных текстов по 1024 токена без кэша векторов.

## Запуск на NPU

Для чистой системы начните с [установки драйвера, SDK и весов](docs/install.md). Быстрый режим на Strix Point требует [сборки XRT AIE2P](docs/xdna-resident.md#сборка). Для стандартного SDK доступен [запуск через VitisAI](docs/install.md#профили-и-запуск-hub) с другой скоростью.

После сборки XRT запустите Hub из корня проекта.

```bash
export RANKWEFT_XDNA_PROFILE="$PWD/build/next"
export RANKWEFT_XDNA_RESIDENT="$RANKWEFT_XDNA_PROFILE/resident"
./run-model-hub --config config/local-npu.json
```

Во втором терминале отправьте ровно 1024 токена, включая два служебных.

```bash
cd "$HOME/opt/rankweft"
.venv/bin/python - <<'PY'
from hub_runtime.http_backend import Endpoint

hub = Endpoint("http://127.0.0.1:8877")
body = {"model": "bge-m3:cls1024", "input": " data" * 1022}
result = hub.json("/v1/embeddings", body, timeout=180)
health = hub.json("/v1/embeddings/health", timeout=10)
print(result["usage"]["prompt_tokens"], health["location"], health["providers"])
print(health["npu_assignment"], hub.json("/api/status", timeout=10)["model_status"]["xdna"])
PY
```

Ожидаются `1024`, `local`, `XRT AIE2P`, 24 блока на NPU и рост счётчика `full`. Для текстов до 576 токенов включается AMD Dynamic Dispatch на том же NPU.

[HTTP API](docs/api.md) · [Настройка Hub](docs/model-hub.md) · [Модели и скорость](docs/models.md) · [Архитектура](docs/architecture.md) · [Диагностика](docs/troubleshooting.md) · [Разработка](.github/CONTRIBUTING.md)

[Apache-2.0](LICENSE) · [Сторонние компоненты](docs/third-party.md) · [Безопасность](.github/SECURITY.md)
