# Происхождение кода и моделей

Rankweft вырос из локального сервера `ragctl-npu`. Проект содержит собственные HTTP-адаптеры, планирование инференса, управление процессами, экспорт профилей, проверки и бенчмарки. Код распространяется по [Apache-2.0](LICENSE). Обучение базовых моделей и разработка драйверов выполнены сторонними командами.

## Воспроизводимая установка BGE

| Что загружается | Репозиторий и ревизия | Где используется |
|---|---|---|
| Токенизатор и конфигурация | [BAAI/bge-m3, 5617a9f](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181) | Все пути BGE-M3 |
| Динамический ONNX FP32 с внешними весами | [newtechstudio/bge-m3-onnx, 27060a1](https://huggingface.co/newtechstudio/bge-m3-onnx/tree/27060a1b6b4a98504d7e19da17a3fc2e37526540) | CPU, профили Hub и производные графы CUDA |
| Готовый статический граф AMD | [amd/bge-m3-onnx, e634286](https://huggingface.co/amd/bge-m3-onnx/tree/e634286285c64d430ab61b455e13a3721a16b699) | Только отдельный NPU-эмбеддер при `--download-npu` |
| Ранкер, токенизатор и ONNX FP32 | [onnx-community/bge-reranker-v2-m3-ONNX, 6f5ff65](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX/tree/6f5ff65298512715a1e669753bc754d2bc8f367b) | [Модель BAAI](https://huggingface.co/BAAI/bge-reranker-v2-m3), статический профиль 128 |

Ревизии заданы в [установщике](install.sh) и [экспорте ранкера](scripts/prepare_reranker.py). Используйте карточки исходных моделей и конкретных экспортов для проверки условий использования и распространения. В архиве исходников нет файлов моделей и производных графов.

## Дополнительные среды

- [ONNX Runtime](https://onnxruntime.ai/), [Transformers](https://github.com/huggingface/transformers), NumPy, Flask и Waitress устанавливаются отдельно. Версии для CPU и CI фиксирует [uv.lock](uv.lock).
- [Ryzen AI Software](https://ryzenai.docs.amd.com/), XRT и AMD VitisAI нужны на хосте NPU. CUDA и cuDNN нужны на хосте NVIDIA.
- Экспериментальный [режим XDNA2](docs/xdna.md) использует установленные у оператора Ryzen AI Dynamic Dispatch, OpsFusion, готовые ядра AMD и образ STX. Веса BGE-M3 преобразуются локально. Поставка Rankweft включает код Rust, адаптер к C++ API и экспортёр. Библиотеки SDK, образ NPU, упакованные константы и токенизатор в архив не входят.
- [FastFlowLM](https://github.com/ROCm/FastFlowLM) управляет собственным каталогом моделей. Для Qwen3-VL и MiniCPM-OCR сверяйте выбранное издание и квантизацию в установленной версии FLM.
- [PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) запускается через [vLLM](https://github.com/vllm-project/vllm) и ROCm.
- Текстовые PDF обрабатывает `pdftotext` из Poppler. Для дополнительного сценария извлечения формул требуется установленный отдельно `ragctl` с Docling. Вопросы в бенчмарках относятся к конкретным редакциям документов. Сами PDF и пользовательские данные в поставку не входят.

## Исходники AIE2P

Каталог [native/aie](native/aie/NOTICE) содержит адаптацию [Gufo qwen3aud](https://github.com/gufo-org/gufo/tree/b7a46dac66da3961f97bcf7b5c6a956dec7fff84/src/models/qwen3_asr/npu/kernels/qwen3aud) по [лицензии MIT](native/aie/LICENSE.gufo). Включённый там код AMD для матричного умножения сохраняет [Apache-2.0 с исключением LLVM](native/aie/LICENSE.llvm). Уведомления и описание изменений находятся в [NOTICE](native/aie/NOTICE). Для генерации программы нужны [MLIR-AIE](https://github.com/Xilinx/mlir-aie) и инструменты установленного AMD SDK. В поставку входят исходники. Образ устройства, транзакции и файлы весов создаются локально.
