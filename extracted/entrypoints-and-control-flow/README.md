# Entrypoints And Control Flow

This folder describes how commands enter the codebase and how LlamaFactory chooses between its current runtime and the legacy `v1` runtime.

## Primary Entrypoint

`src/llamafactory/cli.py` is the top-level script target for both `llamafactory-cli` and `lmf`.

Its only real job is to decide which launcher to import:

- If `USE_V1` is enabled, it imports `llamafactory.v1.launcher`.
- Otherwise it imports `llamafactory.launcher`.

That means the environment variable is not a small feature flag. It changes the entire runtime stack.

## New Runtime Command Router

`src/llamafactory/launcher.py` handles the modern command set:

- `train`
- `export`
- `chat`
- `api`
- `webchat`
- `webui`
- `env`
- `version`

Notable behaviors:

- `USE_MCA` forces `FORCE_TORCHRUN=1`.
- `train` auto-relaunches through `torchrun` when multiple devices are detected and neither Ray nor KT is being used.
- Distributed launch settings come from environment variables like `NNODES`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT`.

## New Runtime Control Flow

```mermaid
flowchart TD
    A["llamafactory-cli <command>"] --> B["src/llamafactory/cli.py"]
    B --> C{"USE_V1 enabled?"}
    C -- no --> D["src/llamafactory/launcher.py"]
    C -- yes --> E["src/llamafactory/v1/launcher.py"]

    D --> F["train -> train/tuner.py"]
    D --> G["export -> train/tuner.py::export_model"]
    D --> H["chat -> chat/chat_model.py"]
    D --> I["api -> api/app.py"]
    D --> J["webui/webchat -> webui/interface.py"]
```

## Training Path In The New Runtime

When `train` lands in `src/llamafactory/launcher.py`:

1. The launcher may re-exec via `torchrun`.
2. The final process calls `src/llamafactory/train/tuner.py`.
3. `run_exp()` reads args, checks whether Ray is enabled, and dispatches to `_training_function()` or `_ray_training_function()`.
4. `_training_function()` chooses the stage implementation:
   - `run_pt`
   - `run_sft`
   - `run_rm`
   - `run_ppo`
   - `run_dpo`
   - `run_kto`
   - or the MCA / HyperParallel variants

## Inference Paths

- `chat` wraps the `ChatModel` abstraction in `src/llamafactory/chat/chat_model.py`.
- `api` builds a FastAPI server in `src/llamafactory/api/app.py`.
- `webchat` and `webui` build Gradio interfaces in `src/llamafactory/webui/interface.py`.

All three routes converge on the same model-loading and template machinery through `get_infer_args()`, `load_tokenizer()`, and the selected inference engine.

## Legacy Runtime Router

`src/llamafactory/v1/launcher.py` is a distinct command router with its own assumptions.

Key differences from the new runtime:

- It uses subcommands like `sft`, `dpo`, and `rm` more directly.
- It has its own config system under `src/llamafactory/v1/config`.
- It uses `v1` core engines and plugins rather than the newer `train/`, `model/`, and `hparams/` stack.

See `../legacy-v1-runtime/README.md` for the deeper breakdown.
