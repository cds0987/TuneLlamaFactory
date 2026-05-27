# LlamaBoard Web UI

The Gradio-based UI lives under `src/llamafactory/webui/` and is distinct from the lower-level training and inference packages it drives.

## Main Pieces

- `interface.py`: top-level Gradio app construction
- `engine.py`: high-level UI coordinator
- `manager.py`: element registry and lookup
- `runner.py`: subprocess launch and monitoring for train/eval jobs
- `chatter.py`: Web UI chat model wrapper
- `components/`: tab and widget construction
- `locales.py`: UI text definitions
- `common.py`: config persistence and shared helpers

## App Modes

The UI has two related modes:

- full `webui`: train, evaluate, chat, and export tabs
- lightweight `webchat`: pure-chat mode

Both are built in `interface.py`, but the full app wires up the training and export controls that the demo mode omits.

## Engine Role

`webui/engine.py` is the coordination layer. It owns:

- the `Manager`
- the `Runner`
- the `WebChatModel`
- initial UI state restoration
- language switching

Think of it as the app controller sitting between raw Gradio components and the core LlamaFactory features.

## Runner Role

`webui/runner.py` is the most operationally important file in this package.

It is responsible for:

- validating UI state
- converting widget values into CLI-style training or eval arguments
- previewing the generated command
- spawning `llamafactory-cli train <config>`
- monitoring logs and progress
- saving and reloading UI configs
- restoring prior job state from output directories

This design keeps the Web UI thin: it is mostly a structured frontend over the same CLI training system.

## Training From The UI

```mermaid
flowchart TD
    UI["Gradio controls"] --> Engine["webui/engine.py"]
    Engine --> Runner["webui/runner.py"]
    Runner --> Args["build args dict"]
    Args --> Proc["spawn llamafactory-cli train"]
    Proc --> Logs["monitor logs and progress"]
```

## Why This Design Matters

Because the Web UI shells out to the CLI instead of calling trainers in-process:

- it reuses the same launcher and argument-validation logic
- it is easier to reason about parity with CLI runs
- long jobs are isolated in a subprocess
- resume and monitoring can be modeled around output directories

## Multimodal And Advanced Options

The UI also exposes advanced flags such as:

- LoRA vs freeze vs full tuning
- quantization choices
- DeepSpeed stage selection
- multimodal pixel settings
- RLHF options
- booster choices like Unsloth and Liger

Those choices are translated into the same argument names expected by the core runtime.
