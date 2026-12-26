# Fix for BGE-M3: ONNX CPU EP fallback was disabled

> Исторический материал. Текущий запуск и диагностика описаны в [Model Hub](../model-hub.md) и [диагностике](../troubleshooting.md).

## Symptom

```
[ONNXRuntimeError] This session contains graph nodes that are assigned to the
  default CPU EP, but fallback to CPU EP has been explicitly disabled by the user.
```

## Change

- The reranker permits CPU graph partitions and verifies VitisAI execution during warmup.
- **BGE-M3 uses mixed graph placement** (`VitisAIExecutionProvider` plus
  `CPUExecutionProvider` for unsupported operators). This is AMD's supported
  VitisAI execution model, not a switch to a standalone CPU embedding server.
- NPU operation placement is checked against VitisAI's
  `vitisai_ep_report.json` and a warmup ONNX Runtime profile. The server
  **refuses to start as NPU** if the model has zero NPU-assigned nodes, or if
  warmup does not show actual VitisAI execution.
- HTTP `/v1/embeddings/health` now exposes `npu_assignment` (total/NPU/CPU).
- During the potentially long ONNX compilation, the launcher logs elapsed time
  every 15 seconds. Set `EMBEDDING_NPU_PROGRESS_SEC=30` or `0` to adjust/disable.

## Install patch

The ZIP has a `ragctl-npu/` top-level directory. Extract to the parent of the
existing repository (do not extract under `~/opt/ragctl-npu` and create a nested
folder):

```
unzip -o ragctl-npu-bge-m3-mixed-npu-patch.zip -d ~/opt
cd ~/opt/ragctl-npu
```

Do **not** rerun `install.sh` or download the model again. Existing reranker
systemd service on port 8765 remains untouched. The patch contains source and
tests, not weights or compiled model caches.

## Run

```
NPU_SERVICE=embeddings NPU_PORT=8766 \
EMBEDDING_RUNTIME=sdk EMBEDDING_BACKEND=npu ./run-npu-server
```

Once the server reports that HTTP has started, in another terminal:

```
curl -sS http://127.0.0.1:8766/v1/embeddings/health | python3 -m json.tool
python3 -m benchmarks.bench_embeddings_vs_ollama --total 1024 --batch 32 --concurrency 4 \
    --words 180 --progress-interval 1 --cosine
```

**Interpretation**: A successful `npu_assignment` with `npu>0` means some
operators were assigned to NPU; it does not prove that most inference time is
accelerated. Real performance requires the benchmark with Ollama.

If compilation still fails or shows `0` NPU-assigned nodes, the graph is not
compatible with your current SDK as an accelerated BGE-M3 model. CPU fallback
must not be mistaken for NPU acceleration. You can benchmark the CPU dynamic
model using the separate uv-managed `.venv`:

```
NPU_SERVICE=embeddings NPU_PORT=8766 EMBEDDING_BACKEND=cpu ./run-npu-server
```

Your SDK's `numpy`/`transformers` versions were changed by the old installer;
this patch deliberately leaves every package unchanged. Run:

```
uv pip check --python ~/opt/ryzenai-venv/bin/python
```

If it reports dependency conflicts, they must be repaired separately.

## Tests

```
python3 -m pytest tests/test_npu_partition.py tests/test_embeddings.py -q
```

The tests use a simulated ORT session. Actual NPU execution cannot be tested
without the user's hardware.
