# LlamaFactory Codebase Guide

This folder is a code-oriented map of the repository. It is separate from the existing Sphinx docs under `docs/` and is meant to help contributors quickly answer:

- Where does a command enter the system?
- Which package owns a feature?
- How do training, inference, data, and UI flows connect?
- What still lives in the `v1` runtime?

## Feature Map

- `entrypoints-and-control-flow/`: CLI routing, process launch, and the `USE_V1` split.
- `training-workflows/`: training orchestration plus stage-specific flows such as SFT, DPO, PPO, RM, KTO, and PT.
- `data-pipeline/`: dataset loading, normalization, tokenization, caching, and collators.
- `prompting-and-multimodal/`: chat template registry, function-calling formatting, and multimodal plugins.
- `model-loading-and-adaptation/`: tokenizer/config/model loading, patching, adapters, quantization, and export.
- `inference-and-serving/`: chat engines, OpenAI-style API, CLI chat, and offline evaluation.
- `llamaboard-webui/`: Gradio-based Web UI and its subprocess runner.
- `legacy-v1-runtime/`: the older but still supported runtime with its own config, core engines, and plugins.

## High-Level Shape

```mermaid
flowchart TD
    CLI["llamafactory.cli:main"] --> Switch{"USE_V1?"}
    Switch -- no --> V0["llamafactory.launcher"]
    Switch -- yes --> V1["llamafactory.v1.launcher"]

    V0 --> Train["train/tuner.py"]
    V0 --> Chat["chat/chat_model.py"]
    V0 --> API["api/app.py"]
    V0 --> WebUI["webui/interface.py"]
    V0 --> Export["train/tuner.py::export_model"]

    Train --> HParams["hparams/*"]
    Train --> Data["data/*"]
    Train --> Model["model/*"]
    Train --> Stages["train/sft dpo ppo rm kto pt"]

    Chat --> Engines["hf_engine / vllm_engine / sglang_engine"]
    API --> Chat
    WebUI --> Runner["webui/runner.py"]
    Runner --> Train
```

## Anchor Files

- New runtime entrypoint: `src/llamafactory/cli.py`
- New runtime launcher: `src/llamafactory/launcher.py`
- New training orchestrator: `src/llamafactory/train/tuner.py`
- Data core: `src/llamafactory/data/loader.py`
- Model core: `src/llamafactory/model/loader.py`
- Inference wrapper: `src/llamafactory/chat/chat_model.py`
- API server: `src/llamafactory/api/app.py`
- Web UI root: `src/llamafactory/webui/interface.py`
- Legacy runtime launcher: `src/llamafactory/v1/launcher.py`

## Suggested Reading Order

1. Start with `entrypoints-and-control-flow/README.md`.
2. Read `training-workflows/README.md` if your work touches training or export.
3. Read `data-pipeline/README.md` and `prompting-and-multimodal/README.md` for dataset or template changes.
4. Read `model-loading-and-adaptation/README.md` for model, adapter, kernel, or quantization changes.
5. Use `legacy-v1-runtime/README.md` whenever `USE_V1` is involved.
