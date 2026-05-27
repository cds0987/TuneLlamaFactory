# Training Workflows

The modern training stack is centered on `src/llamafactory/train/tuner.py`. It is the orchestration layer that turns parsed arguments into stage-specific runs.

## Core Responsibilities

`train/tuner.py` is responsible for:

- Parsing and validating training args through `src/llamafactory/hparams/parser.py`
- Choosing the execution mode:
  - local process
  - `torchrun`-based distributed launch
  - Ray workers
  - MCA variants
  - HyperParallel SFT
- Building shared callbacks
- Dispatching to the stage workflow
- Cleaning up distributed state

## Main Stages

The `train/` package is organized by training stage:

- `pt/`: pretraining-style next-token training
- `sft/`: supervised fine-tuning
- `rm/`: reward model training
- `ppo/`: policy optimization with reward model
- `dpo/`: preference optimization
- `kto/`: Kahneman-Tversky optimization
- `hyper_parallel/`: alternate SFT backend
- `mca/`: Megatron Core Adapter-backed variants

See `stages.md` for the stage-by-stage behavior.

## Shared Runtime Pattern

Most stage workflows follow the same broad shape:

1. Load tokenizer and optional processor.
2. Resolve the chat/data template and patch tokenizer state.
3. Build the dataset module from `data/`.
4. Load the base model and apply adaptation.
5. Build a task-specific collator and trainer.
6. Train, evaluate, and optionally predict.
7. Save metrics, checkpoints, and model cards.

## Orchestration Flow

```mermaid
flowchart TD
    A["run_exp()"] --> B["read_args() / get_train_args()"]
    B --> C{"use_ray?"}
    C -- no --> D["_training_function()"]
    C -- yes --> E["_ray_training_function()"]

    D --> F["add callbacks"]
    F --> G{"stage?"}
    G --> PT["run_pt"]
    G --> SFT["run_sft"]
    G --> RM["run_rm"]
    G --> PPO["run_ppo"]
    G --> DPO["run_dpo"]
    G --> KTO["run_kto"]

    D --> HP["HyperParallel SFT"]
    D --> MCA["MCA PT/SFT/DPO"]
```

## Argument Validation Lives In `hparams/`

The heavy rules are mostly in `src/llamafactory/hparams/parser.py`, not in the stage workflows themselves.

Examples of checks handled there:

- Stage-specific incompatibilities such as `predict_with_generate` outside SFT
- Constraints around quantization, LoRA, OFT, and adapter count
- Distributed restrictions for DeepSpeed, GaLore, APOLLO, BAdam, Unsloth, and KT
- Backend restrictions for vLLM and SGLang
- Resume behavior and checkpoint safety

That separation is important: the workflow files are comparatively lean because argument legality is checked earlier.

## Distributed And Alternate Backends

There are several execution modes to keep in mind:

- Default distributed launch through `torchrun`
- Ray-based worker launch in `train/tuner.py`
- DeepSpeed through `TrainingArguments.deepspeed`
- HyperParallel for SFT full tuning
- MCA variants enabled via `USE_MCA`
- KT-specific handling through model/training arguments

## Logging, Metrics, And Reporting

Shared callbacks are appended in `train/tuner.py`, including:

- logging callbacks
- reporter callbacks
- early stopping
- profiler callbacks
- optional SwanLab integration
- PiSSA conversion callback

Metrics and plotting are stage-specific. For example:

- SFT can compute similarity or token accuracy.
- DPO tracks reward-oriented metrics.
- Many stages can plot loss curves when `plot_loss=True`.

## Closely Related Packages

- `src/llamafactory/hparams/`: argument dataclasses and validation
- `src/llamafactory/data/`: dataset loading and preprocessing
- `src/llamafactory/model/`: base model construction and adaptation
- `src/llamafactory/train/trainer_utils.py`: shared training helpers
- `examples/`: user-facing config patterns across stages and hardware backends
