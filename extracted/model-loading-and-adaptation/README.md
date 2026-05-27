# Model Loading And Adaptation

The modern model stack lives under `src/llamafactory/model/`.

Its job is larger than just `from_pretrained()`. It owns the transition from generic Hugging Face artifacts to the exact trainable or inferable object LlamaFactory needs.

## Core Files

- `loader.py`: tokenizer, processor, config, and model loading
- `patcher.py`: patches to config, tokenizer, processor, and model objects
- `adapter.py`: fine-tuning adaptation setup
- `model_utils/`: specialized performance and architecture helpers

## Loading Sequence

The main loading path is:

1. Build init kwargs and optionally redirect model download.
2. Load tokenizer, then optionally processor.
3. Load config and patch config state.
4. Enable optional kernels such as Liger.
5. Select the proper `AutoModel*` class based on the config type.
6. Load pretrained weights or initialize from config.
7. Patch the model object.
8. Apply adapter logic.
9. Optionally wrap with a value head.

## Adaptation Modes

The codebase supports several adaptation strategies through `FinetuningArguments`:

- full tuning
- freeze tuning
- LoRA
- OFT

LoRA-specific variants and extras include:

- rsLoRA
- DoRA
- PiSSA init and conversion
- LoRA+ learning-rate handling

## Quantization And Performance Features

Model loading is also where many runtime capabilities are enabled:

- bitsandbytes-style quantization
- alternate quantization methods such as GPTQ and AWQ through configuration
- Unsloth model loading
- mixture-of-depths loading or conversion
- KV-cache controls for inference
- LongLoRA-related attention behavior
- RoPE scaling
- Liger kernel support
- temporary borrowing of `v1` kernels through `use_v1_kernels`

Several of these are gated by validation in `hparams/parser.py`.

## Model Utility Modules

`src/llamafactory/model/model_utils/` contains feature-specific helpers such as:

- `attention.py`
- `checkpointing.py`
- `embedding.py`
- `kv_cache.py`
- `liger_kernel.py`
- `longlora.py`
- `mod.py`
- `moe.py`
- `packing.py`
- `quantization.py`
- `rope.py`
- `unsloth.py`
- `valuehead.py`
- `visual.py`

This is a strong signal that LlamaFactory treats model adaptation as a collection of orthogonal capabilities layered onto a Hugging Face base model.

## Export Path

Model export is implemented in `train/tuner.py::export_model`.

It does more than save weights:

- validates export-specific constraints
- loads tokenizer, processor, template, and model
- handles dtype conversion
- saves model shards
- can push to the Hugging Face hub
- copies reward-model value-head weights when needed
- saves tokenizer and processor artifacts
- generates an Ollama `Modelfile` from the active template

## Mental Model

```mermaid
flowchart TD
    Args["ModelArguments + FinetuningArguments"] --> Tok["load_tokenizer()"]
    Args --> Cfg["load_config()"]
    Tok --> Patch["patch_* helpers"]
    Cfg --> Patch
    Patch --> Model["load_model()"]
    Model --> Adapter["init_adapter()"]
    Adapter --> ValueHead["optional value head"]
    ValueHead --> TrainerOrEngine["trainer or inference engine"]
```

## Related Reading

- `src/llamafactory/hparams/model_args.py`
- `src/llamafactory/hparams/finetuning_args.py`
- `tests/model/`
- `tests/model/model_utils/`
- `examples/train_lora/`, `examples/train_full/`, `examples/train_qlora/`, and `examples/merge_lora/`
