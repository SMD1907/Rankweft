# BGE-M3 NPU startup diagnostics

> Исторический материал. Текущий запуск и диагностика описаны в [Model Hub](../model-hub.md) и [диагностике](../troubleshooting.md).

The existing systemd reranker remains on port 8765. Embeddings must use 8766.

```bash
NPU_SERVICE=embeddings NPU_PORT=8766 EMBEDDING_RUNTIME=sdk EMBEDDING_BACKEND=npu \
  ./run-npu-server
```

The launcher prints startup stages and exit codes. Python faulthandler is enabled. On failure:

```bash
uv pip check --python "$HOME/opt/ryzenai-venv/bin/python"
free -h
journalctl -k -b --since '15 minutes ago' | grep -Ei 'oom|out of memory|killed process|segfault' | tail -40
```

`137`: SIGKILL, often OOM/cgroup memory limit; `139`: SIGSEGV; `134`: SIGABRT; `1`: usually a Python/ORT error (read traceback). Exit codes alone do not definitively establish root cause. If no errors, inspect startup stage just before termination. Do not delete or replace the old reranker's model, cache, venv or systemd unit.

AMD Ryzen AI Linux documentation recommends 64 GB RAM for its software workload. A 2.3 GB ONNX graph may use substantially more RAM while compiling on NPU.

CPU embeddings can be run independently from the uv-managed `.venv`:

```bash
NPU_SERVICE=embeddings NPU_PORT=8766 EMBEDDING_BACKEND=cpu ./run-npu-server
```
