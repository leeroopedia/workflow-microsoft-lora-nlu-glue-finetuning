# LoRA Fine-Tuning for NLU on GLUE Benchmark

> Fine-tune RoBERTa and DeBERTa V2 models with LoRA (Low-Rank Adaptation) on GLUE benchmark tasks, achieving comparable accuracy to full fine-tuning while training less than 1% of the parameters.

## Overview

### What is this?

This workflow fine-tunes pretrained language models for natural language understanding (NLU) tasks using LoRA, a parameter-efficient technique that adds small trainable adapter matrices to frozen model weights. Instead of updating all 125M–1.5B parameters during fine-tuning, LoRA trains only 0.3M–4.7M parameters while matching or exceeding full fine-tuning performance on the GLUE benchmark.

### Why use this?

Full fine-tuning of large language models requires storing a separate copy of all parameters for each downstream task. With LoRA, you keep one shared base model and swap in tiny task-specific adapters (3–27 MB each). This reduces storage by over 99%, lowers GPU memory requirements, and makes it practical to serve many task-specific models from a single base checkpoint.

### When to use this?

Use this workflow when you need to:
- Adapt RoBERTa or DeBERTa to classification, entailment, or similarity tasks
- Reproduce the LoRA paper's NLU results on the GLUE benchmark
- Fine-tune with limited GPU memory (LoRA requires less than full fine-tuning)
- Maintain multiple task-specific models without duplicating base weights

**Example use cases:**
- Fine-tuning RoBERTa-base on MNLI for natural language inference
- Adapting DeBERTa V2 XXLarge to STS-B for semantic similarity scoring
- Training a sentiment classifier on SST-2 with minimal parameter overhead
- Transfer learning: pre-train LoRA on MNLI, then fine-tune on smaller tasks (RTE, MRPC, STS-B)

---

## Quick Start

### Prerequisites

- Python 3.8+
- PyTorch >= 1.9.0 with CUDA support
- NVIDIA GPU(s) — experiments in the LoRA paper used 4–8x Tesla V100

**Important:** This workflow requires a [modified HuggingFace Transformers fork](https://github.com/microsoft/LoRA/tree/main/examples/NLU) (v4.4.2) that has LoRA injection points in the RoBERTa and DeBERTa model classes. See the [Environment Setup](#environment-setup) section for details.

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-microsoft-lora-nlu-glue-finetuning.git
cd workflow-microsoft-lora-nlu-glue-finetuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train RoBERTa-base with LoRA on MNLI using a config file
python scripts/train.py --config configs/roberta_base_mnli.yaml

# Or specify all options via CLI flags
python scripts/train.py \
  --model_name_or_path roberta-base \
  --task_name mnli \
  --do_train --do_eval \
  --apply_lora --lora_r 8 --lora_alpha 16 \
  --per_device_train_batch_size 16 \
  --learning_rate 5e-4 \
  --num_train_epochs 30 \
  --output_dir outputs/roberta_base_mnli/model
```

---

## Project Structure

```
workflow-microsoft-lora-nlu-glue-finetuning/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/                          # YAML experiment configurations
│   ├── roberta_base_mnli.yaml        # RoBERTa-base on MNLI
│   └── deberta_v2_xxlarge_mnli.yaml  # DeBERTa V2 XXLarge on MNLI
├── src/                              # Core library modules
│   ├── __init__.py
│   ├── args.py                       # Argument dataclasses (model, data, LoRA)
│   ├── data.py                       # Dataset loading and preprocessing
│   ├── model.py                      # Model loading with LoRA injection
│   ├── metrics.py                    # Task-specific metric computation
│   └── trainer.py                    # Training orchestration
├── scripts/                          # Runnable entry points
│   ├── train.py                      # Main training script
│   ├── evaluate.py                   # Evaluation-only script
│   ├── download_glue_data.py         # GLUE dataset downloader
│   └── extract_lora_weights.py       # Extract LoRA weights from checkpoints
└── utils/                            # Standalone utilities
    ├── __init__.py
    └── convert_lora_names.py         # Convert LoRA naming conventions
```

**Why this structure?** This is an ML training workflow, so the code is organized by responsibility: `src/` contains reusable library modules (data loading, model setup, metrics), `scripts/` has executable entry points, and `configs/` holds reproducible experiment configurations as YAML files. This separation makes it straightforward to add new tasks or models without modifying the core logic.

---

## Configuration

Experiments are configured via YAML files in `configs/` or directly through CLI flags. YAML configs are passed with `--config`:

```bash
python scripts/train.py --config configs/roberta_base_mnli.yaml
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_name_or_path` | HuggingFace model identifier | (required) |
| `task_name` | GLUE task: cola, mnli, mrpc, qnli, qqp, rte, sst2, stsb, wnli | (required) |
| `apply_lora` | Enable LoRA adapters | `false` |
| `lora_r` | LoRA rank dimension | `None` |
| `lora_alpha` | LoRA scaling factor | `None` |
| `lora_path` | Path to saved LoRA checkpoint (for eval or transfer) | `None` |
| `max_seq_length` | Max tokens after tokenization | `128` |
| `learning_rate` | Optimizer learning rate | `5e-5` |
| `num_train_epochs` | Number of training epochs | `3` |
| `per_device_train_batch_size` | Batch size per GPU | `8` |
| `fp16` | Enable mixed-precision training | `false` |

### Recommended Hyperparameters

**RoBERTa-base:**
| Setting | Value |
|---------|-------|
| `lora_r` | 8 |
| `lora_alpha` | 16 |
| `learning_rate` | 5e-4 |
| `num_train_epochs` | 30 |
| `max_seq_length` | 512 |
| `weight_decay` | 0.1 |
| `warmup_ratio` | 0.06 |

**DeBERTa V2 XXLarge:**
| Setting | Value |
|---------|-------|
| `lora_r` | 16 |
| `lora_alpha` | 32 |
| `learning_rate` | 1e-4 |
| `num_train_epochs` | 5 |
| `max_seq_length` | 256 |
| `weight_decay` | 0.0 |
| `warmup_steps` | 1000 |
| `fp16` | true |
| `cls_dropout` | 0.15 |

---

## Detailed Usage

### Step 1: Environment Setup

This workflow depends on a modified HuggingFace Transformers fork from the [Microsoft LoRA repository](https://github.com/microsoft/LoRA). The fork injects LoRA layers into the self-attention query and value projections of RoBERTa and DeBERTa V2 models.

```bash
# Clone the Microsoft LoRA repository
git clone https://github.com/microsoft/LoRA.git
cd LoRA

# Install loralib
pip install -e .

# Install the modified Transformers fork
cd examples/NLU
pip install -e .
```

For full reproducibility, use the provided conda environment:

```bash
conda env create -f examples/NLU/environment.yml
conda activate NLU
```

### Step 2: Download GLUE Data

```bash
# Download all GLUE tasks
python scripts/download_glue_data.py --data_dir glue_data --tasks all

# Or download specific tasks
python scripts/download_glue_data.py --data_dir glue_data --tasks MNLI,SST,CoLA
```

Note: The HuggingFace `datasets` library can also download GLUE data automatically during training. The download script is provided for offline use or manual inspection.

### Step 3: Train with LoRA

**Single GPU:**
```bash
python scripts/train.py --config configs/roberta_base_mnli.yaml
```

**Distributed training (multi-GPU):**
```bash
python -m torch.distributed.launch --nproc_per_node=4 \
  scripts/train.py --config configs/roberta_base_mnli.yaml
```

**DeBERTa V2 XXLarge (requires more GPUs and FP16):**
```bash
python -m torch.distributed.launch --nproc_per_node=8 \
  scripts/train.py --config configs/deberta_v2_xxlarge_mnli.yaml
```

Environment variables for deterministic training:
```bash
export CUBLAS_WORKSPACE_CONFIG=":16:8"
export PYTHONHASHSEED=0
```

### Step 4: Evaluate a Checkpoint

```bash
python scripts/evaluate.py \
  --model_name_or_path roberta-base \
  --task_name mnli \
  --apply_lora --lora_r 8 --lora_alpha 16 \
  --lora_path outputs/roberta_base_mnli/model/pytorch_model.bin \
  --output_dir outputs/roberta_base_mnli/eval
```

### Step 5: Extract LoRA Weights

After training, extract only the LoRA adapter weights for compact storage:

```bash
python scripts/extract_lora_weights.py \
  --input outputs/roberta_base_mnli/model/pytorch_model.bin \
  --output outputs/roberta_base_mnli/lora_only.bin
```

The extracted checkpoint is typically 3–27 MB compared to hundreds of MB for the full model.

### Step 6: Transfer Learning

For smaller GLUE tasks (MRPC, RTE, STS-B), initializing from an MNLI-trained LoRA checkpoint can improve results:

```bash
python scripts/train.py \
  --model_name_or_path roberta-base \
  --task_name rte \
  --apply_lora --lora_r 8 --lora_alpha 16 \
  --lora_path outputs/roberta_base_mnli/lora_only.bin \
  --do_train --do_eval \
  --output_dir outputs/roberta_base_rte/model
```

### Advanced: Name Convention Conversion

Convert between the HuggingFace-fork naming and loralib naming:

```bash
python utils/convert_lora_names.py \
  --input lora_checkpoint.bin \
  --output lora_checkpoint_loralib.bin
```

---

## GLUE Benchmark Tasks

| Task | Type | Metric | Train Size |
|------|------|--------|------------|
| MNLI | Natural Language Inference | Accuracy (matched/mismatched) | 393K |
| SST-2 | Sentiment Analysis | Accuracy | 67K |
| MRPC | Paraphrase Detection | Accuracy / F1 | 3.7K |
| CoLA | Linguistic Acceptability | Matthew's Correlation | 8.5K |
| QNLI | Question NLI | Accuracy | 105K |
| QQP | Question Pair Similarity | Accuracy / F1 | 364K |
| RTE | Textual Entailment | Accuracy | 2.5K |
| STS-B | Semantic Similarity | Pearson / Spearman | 5.7K |

---

## References

- **LoRA Paper:** [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Hu et al., 2021)
- **Microsoft LoRA Repository:** [github.com/microsoft/LoRA](https://github.com/microsoft/LoRA)
- **GLUE Benchmark:** [gluebenchmark.com](https://gluebenchmark.com)
- **HuggingFace Transformers:** [huggingface.co/docs/transformers](https://huggingface.co/docs/transformers)
- **loralib Package:** [pypi.org/project/loralib](https://pypi.org/project/loralib/)

---

## License

This project follows the licensing of the original [Microsoft LoRA repository](https://github.com/microsoft/LoRA) (MIT License). The modified HuggingFace Transformers code is under the Apache License 2.0.
