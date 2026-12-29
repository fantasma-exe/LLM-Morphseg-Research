# Repository architecture

## Research task

This project studies how LLMs perform morphological segmentation. Given a word, the model predicts morphemes and their tags in the form `morpheme:TAG/morpheme:TAG`. Separators mark morpheme boundaries, and concatenating the morphemes should reconstruct the input word. This document covers the code and workflow, not findings from individual experiments.

The main stack is Python 3.13+, Hydra/OmegaConf, PyTorch Lightning, Hugging Face Transformers/Datasets, and PEFT. Dependencies and console entry points are declared in [`pyproject.toml`](../pyproject.toml).

## Code and artifact map

| Path | Role |
| --- | --- |
| `src/morphseg/cli/` | Hydra entry points for training (`train.py`) and evaluation (`test.py`). |
| `src/morphseg/configs/` | Defaults and config groups for data and prompts, the model and generation, the Trainer, and logging. |
| `src/morphseg/datamodules/` | Data loading, prompts, tokenization, caching, DataLoaders, and sampling. |
| `src/morphseg/models/` | LLM loading, LoRA, training, generation, validation, and test. |
| `src/morphseg/stage/`, `src/morphseg/utils/` | Stage state, checkpoints, metrics, and shared utilities. |
| `analyzers/` | AI-generated scripts for separate analysis tasks, with no unified pipeline. Inspect each script's inputs and assumptions before use. |
| `scripts/` | Local synchronization and cluster run scripts. Local scripts are ignored by default. The multi18 language-code launcher is versioned alongside its configs. |
| `outputs/`, `cluster_results/`, `plots/` | Run outputs, results pulled from the cluster, and saved plots, respectively. The first two directories are excluded from Git. |
| `tools/` | Local tools, excluded from Git. |
| `data/` | Datasets on the cluster and local smoke data under `data/smoke/`; excluded from Git. |
| `model/` | Model weights on the cluster; absent from the local checkout. |

## Execution flow

```text
local edit → synchronize with cluster → scripts/run/*.sh on the cluster
    → do-train / run-test with Hydra overrides → cli/train.py / cli/test.py
    → DataModule + model + Lightning Trainer → outputs/
    → pull results into cluster_results/ → analysis with analyzers/
```

This is the workflow described by the project owner. Local scripts and tools vary across the local and cluster environments. Regular train/test runs do not execute locally. The separate `scripts/run/smoke.sh` is a local integration test of the same pipeline: it uses a small model, smoke configurations, a limited dataset under `data/smoke/`, and a CPU Trainer. The smoke dataset and script are present in the owner's local working copy but are not part of a clean Git checkout.

`do-train` and `run-test` are declared in `pyproject.toml` and lead to `cli/train.py` and `cli/test.py`. These entry points instantiate the tokenizer, DataModule, model, logger, and Trainer through Hydra. A run script overrides values from `configs/train.yaml` or `configs/test.yaml` and their config groups. Identify a particular run's parameters from the script used and the saved `.hydra/config.yaml`, not from one default file. For example, the default model in `configs/model/morphseg_module.yaml` is a tiny-random model and does not identify the LLM used in an experiment.

## Data and evaluation

The DataModule uses `input` (the word), `output` (the reference segmentation), and `lang`; some modes also use `reasoning`. It reads text and JSON/JSONL files, can combine multiple sources, and supports size limits or upsampling through `configs/datamodule/data_paths/`. It builds messages from a prompt template, tokenizes them, and stores the cache under `.cache/tokenized/`. Building the cache requires train and validation data even for a test run; a test split is added when available.

The model loads Hugging Face weights available in the execution environment, applies PEFT LoRA, and can use quantization. Validation computes loss and scores the first greedy generation. Test scores the first greedy generation as well. Set `model.generation.max_retries` above zero to opt in to additional sampled attempts after reconstruction failures.

Evaluation scores the first decoded line after Unicode NFC normalization. Predictions with malformed syntax or a failed reconstruction receive zero credit for exact segmentation, boundary matches, tag matches, and character accuracy. For span precision and recall, parsed predicted spans and all gold spans still count in the denominators. Any nonblank tag field is syntactically valid. Tags are compared with the reference during scoring, so a wrong tag can still receive credit for correct boundaries. Opt-in retry also checks the tag inventory of the language. `format_error_rate` and `hallucination_rate` count failures of the separate `valid_format` and `reconstructs` checks saved for each prediction. Metrics are computed per language and aggregated into macro averages.

## Stage state and run artifacts

`src/morphseg/stage/run_info.py` manages `run_info.json`: a training stage can start, resume from `last.ckpt`, or be skipped after completion. A new stage can initialize from the weights of a completed stage. Evaluation can use a checkpoint recorded in `run_info.json`, an explicit checkpoint path, or the base model without a checkpoint.

Hydra saves the effective configuration under `.hydra/`. The run directory also contains checkpoints, logs, metrics, and JSON files with predictions and errors. The owner pulls cluster results into local `cluster_results/`; inspect an individual script in `analyzers/` to determine its inputs and purpose.
