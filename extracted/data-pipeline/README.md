# Data Pipeline

The `src/llamafactory/data/` package is where raw datasets become model-ready batches.

## Core Files

- `loader.py`: top-level dataset loading and preprocessing orchestration
- `parser.py`: dataset metadata resolution
- `converter.py`: source data alignment into the internal schema
- `template.py`: chat template registry and token formatting rules
- `collator.py`: batch collation for different training modes
- `processor/`: stage-specific preprocessing logic
- `mm_plugin.py`: multimodal placeholder expansion and processor-specific handling

## Main Flow

`get_dataset()` in `loader.py` is the central entrypoint.

Its job is to:

1. Optionally load a previously tokenized dataset from disk.
2. Load one or more raw datasets from the configured source.
3. Merge or split train and eval data.
4. Select the proper dataset processor for the stage.
5. Run tokenization and formatting through `dataset.map(...)`.
6. Optionally save the tokenized dataset for reuse.

## Supported Dataset Sources

`_load_single_dataset()` supports multiple source types:

- Hugging Face hub
- ModelScope hub
- OpenMind hub
- local scripts
- local files or directories
- cloud-file JSON input

That is why dataset resolution is split into dataset attributes plus a loader, instead of just calling `load_dataset()` directly everywhere.

## Processor Selection

`loader.py` chooses a processor class based on stage and generation mode:

- `PretrainDatasetProcessor`
- `SupervisedDatasetProcessor`
- `PackedSupervisedDatasetProcessor`
- `PairwiseDatasetProcessor`
- `FeedbackDatasetProcessor`
- `UnsupervisedDatasetProcessor`

This is where stage semantics become concrete at the sample level.

## Important Behaviors

- Packed SFT changes processor choice and attention-mask behavior.
- `neat_packing` patches a datasets internal type path to preserve the mask dtype it needs.
- Streaming mode changes how datasets are loaded and forbids some save-to-disk flows.
- `tokenized_path` bypasses most raw-data logic and is treated as a cache boundary.

## Dataset Lifecycle

```mermaid
flowchart TD
    A["dataset names in args"] --> B["parser.py -> dataset attrs"]
    B --> C["loader.py -> load raw datasets"]
    C --> D["converter.py -> align to internal schema"]
    D --> E["merge/split"]
    E --> F["processor/*.py -> tokenize and format"]
    F --> G["DatasetDict / IterableDataset"]
    G --> H["collator.py -> trainer batches"]
```

## Templating And Roles

The data pipeline depends on the chat-template system to turn messages into token ids.

Important role types include:

- user
- assistant
- system
- function
- observation

Those roles matter both for plain instruction tuning and for tool-calling datasets.

## Multimodal Data

Multimodal handling is not isolated to inference. It is part of the dataset pipeline:

- message content uses placeholders such as image, video, and audio markers
- `mm_plugin.py` validates placeholder counts against actual inputs
- plugin classes expand placeholders differently for each model family
- processors and collators carry the resulting extra tensors forward

## Related Fixtures

Useful repo areas when editing this subsystem:

- `data/`: sample datasets and `dataset_info.json`
- `tests/data/`: unit tests for loader, converter, template, collator, and multimodal behavior
- `tests/data/processor/`: stage-specific processor tests
