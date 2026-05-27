# Prompting And Multimodal

This part of the codebase handles two closely related concerns:

- how messages are serialized into model-specific prompt formats
- how images, videos, audios, and tool calls are embedded into those prompts

## Template Registry

`src/llamafactory/data/template.py` defines a large registry of named templates for supported model families.

The registry encodes:

- user / assistant / system formatting
- optional function and observation formatting
- stop words and EOS handling
- reasoning markers such as `<think>...</think>`
- optional multimodal plugin attachment

The main abstraction is the `Template` dataclass, with specializations such as:

- `Llama2Template`
- `ReasoningTemplate`

## Why Templates Matter

The template layer is used in several places:

- training data preprocessing
- inference prompt construction
- tool-call extraction from generated text
- tokenizer patching
- export-time Ollama modelfile generation

That makes it one of the most cross-cutting features in the repository.

## Tool Calling

Tool calling is represented through:

- formatter classes in `data/formatter.py`
- template-level function and observation formats
- extraction via `Template.extract_tool()`
- API protocol translation in `src/llamafactory/api/chat.py`

In the OpenAI-style API path, incoming `tool_calls` are converted into internal function-role messages before generation. After generation, the output can be converted back into tool calls if the template supports it.

## Multimodal Plugin System

`src/llamafactory/data/mm_plugin.py` provides model-family-specific multimodal behavior.

Each plugin decides how to:

- validate that a model supports a given modality
- expand message placeholders into the token strings expected by that model family
- preprocess images, videos, and audios
- return extra tensors needed by the processor or model

Examples of supported families include:

- LLaVA-style models
- Qwen2/3 VL and Omni variants
- Gemma multimodal variants
- MiniCPM-V
- mLLaMA
- Youtu-VL

## Placeholder Expansion

The multimodal path is driven by placeholders inside message text:

- image placeholder
- video placeholder
- audio placeholder

Plugins count placeholders, validate counts against the provided media inputs, and replace them with model-specific token patterns. Some plugins also expand placeholders to variable-length token spans based on image patches, frame counts, or audio feature length.

## Reasoning Models

Templates can also encode reasoning-specific behavior:

- auto-inserting empty thought spans
- removing prior chain-of-thought from history
- preserving or stripping reasoning text depending on mode

That logic lives in the template layer, not in trainers or chat engines.

## Mental Model

Think of this subsystem as a serialization layer between high-level messages and the exact token sequence a specific model expects.

```mermaid
flowchart LR
    Messages["messages + tools + media"] --> Template["template.py"]
    Template --> MM["mm_plugin.py"]
    MM --> Tokens["token ids + media tensors"]
    Tokens --> TrainOrInfer["trainer or chat engine"]
```

## Best Places To Read Together

- `src/llamafactory/data/template.py`
- `src/llamafactory/data/formatter.py`
- `src/llamafactory/data/tool_utils.py`
- `src/llamafactory/data/mm_plugin.py`
- `src/llamafactory/api/chat.py`
