# Legacy V1 Runtime

The `src/llamafactory/v1/` tree is a separate runtime, not just a compatibility helper.

It still has meaningful surface area:

- its own launcher
- its own config system
- its own core engines
- its own trainers
- its own plugin architecture
- its own tests and examples

## Why It Matters

The top-level CLI still routes into `v1` when `USE_V1` is enabled. That means contributors may need to understand both runtimes at once.

## Main Subsystems

- `launcher.py`: v1 command routing and distributed relaunch logic
- `config/`: dataclass-style config and arg parsing
- `core/`: model engine, data engine, base trainer, base sampler, and utilities
- `trainers/`: SFT, RM, and DPO-style trainer implementations
- `plugins/`: extensibility across data, model, sampler, and trainer behavior
- `accelerator/`: device and distributed abstraction helpers
- `samplers/`: CLI chat-style sampling
- `utils/`: logging, packages, environment, plugin helpers

## Architectural Style

Compared with the modern runtime, `v1` is more explicitly plugin-centric.

Examples:

- data plugins under `plugins/data_plugins`
- model plugins under `plugins/model_plugins`
- trainer plugins under `plugins/trainer_plugins`
- kernel and parallelization plugins nested under model plugins

The modern runtime also supports many features, but its organization is centered more on direct packages like `train/`, `model/`, and `data/`.

## Core Engine Pattern

One good anchor is `src/llamafactory/v1/core/model_engine.py`.

It shows the `v1` style clearly:

- initialize processor
- initialize renderer
- initialize model config
- initialize model
- apply PEFT / quantization / kernel plugins
- integrate distributed concerns such as DeepSpeed Zero-3 loading

That is a different decomposition from the modern `model/loader.py` path.

## Plugin-Rich Areas

Especially important plugin families include:

- model initialization plugins
- quantization plugins
- PEFT plugins
- custom kernels
- distributed trainer plugins
- sequence parallel and Ulysses parallelization helpers

## When To Read V1 First

Start in `v1` before the modern runtime if:

- the user explicitly enables `USE_V1`
- the bug only reproduces in `examples/v1`
- the code path goes through `llamafactory.v1.launcher`
- the relevant tests are under `tests_v1/`

## Suggested V1 Reading Order

1. `src/llamafactory/v1/launcher.py`
2. `src/llamafactory/v1/config/arg_parser.py`
3. `src/llamafactory/v1/core/model_engine.py`
4. `src/llamafactory/v1/core/data_engine.py`
5. `src/llamafactory/v1/trainers/`
6. `src/llamafactory/v1/plugins/`
