# Inference And Serving

Inference in the modern runtime is built around a single high-level abstraction: `ChatModel` in `src/llamafactory/chat/chat_model.py`.

## ChatModel

`ChatModel` is a frontend over multiple engines. It exposes:

- sync chat
- async chat
- streaming chat
- reward-style score evaluation

It also spins up a background asyncio loop so the sync and async APIs can share one engine object.

## Engine Backends

The backend is selected by `model_args.infer_backend`:

- Hugging Face engine
- vLLM engine
- SGLang engine

Each engine is responsible for the backend-specific generation logic, while `ChatModel` keeps the public interface stable.

## Common Inference Inputs

The inference path accepts more than text:

- messages
- optional system prompt
- optional tool schema
- images
- videos
- audios

That means the inference stack reuses the same template and multimodal plugin system that training uses.

## OpenAI-Style API

`src/llamafactory/api/app.py` creates a FastAPI app with endpoints such as:

- `GET /v1/models`
- `POST /v1/chat/completions`
- `POST /v1/score/evaluation`

`src/llamafactory/api/chat.py` is the protocol bridge. It:

- validates OpenAI-style requests
- converts message roles into internal data roles
- decodes base64, local-file, or URL media inputs
- applies SSRF and local-file checks
- calls `ChatModel`
- converts responses back into OpenAI-style payloads

Streaming is supported for text generation, but not for tool-call responses.

## CLI Chat

`run_chat()` in `chat/chat_model.py` provides a minimal terminal interface.

It:

- keeps local conversation history
- supports `clear`
- supports `exit`
- streams tokens from the selected engine

## Offline Evaluation

`src/llamafactory/eval/evaluator.py` is a separate path from chat serving.

It:

- parses eval args
- loads tokenizer, template, and model
- formats benchmark examples through an eval template
- performs batched next-token choice scoring
- aggregates subject and category accuracy

This is closer to benchmark harness logic than to interactive serving.

## Serving Topology

```mermaid
flowchart TD
    CLI["chat command"] --> ChatModel
    API["FastAPI app"] --> ChatModel
    WebUI["Gradio web chat"] --> ChatModel

    ChatModel --> HF["HuggingfaceEngine"]
    ChatModel --> VLLM["VllmEngine"]
    ChatModel --> SGL["SGLangEngine"]
```

## Good Entry Files

- `src/llamafactory/chat/chat_model.py`
- `src/llamafactory/chat/base_engine.py`
- `src/llamafactory/chat/hf_engine.py`
- `src/llamafactory/chat/vllm_engine.py`
- `src/llamafactory/chat/sglang_engine.py`
- `src/llamafactory/api/app.py`
- `src/llamafactory/api/chat.py`
- `src/llamafactory/eval/evaluator.py`
