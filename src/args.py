"""
Argument dataclasses for model, data, and LoRA configuration.

Defines the CLI/YAML-configurable parameters used throughout the training
and evaluation pipeline. Uses HuggingFace's HfArgumentParser pattern.
"""

from dataclasses import dataclass, field
from typing import Optional


# Supported GLUE tasks and their input column names
TASK_TO_KEYS = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}


@dataclass
class ModelArguments:
    """Arguments for model selection and LoRA configuration."""

    model_name_or_path: str = field(
        metadata={
            "help": (
                "Path to a pretrained model or model identifier from "
                "huggingface.co/models (e.g. 'roberta-base', "
                "'microsoft/deberta-v2-xxlarge')."
            )
        },
    )
    config_name: Optional[str] = field(
        default=None,
        metadata={"help": "Pretrained config name or path if different from model_name_or_path."},
    )
    tokenizer_name: Optional[str] = field(
        default=None,
        metadata={"help": "Pretrained tokenizer name or path if different from model_name_or_path."},
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Directory for caching downloaded models."},
    )
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "Whether to use a fast tokenizer (backed by the tokenizers library)."},
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "The specific model version to use (branch, tag, or commit id)."},
    )

    # LoRA parameters
    apply_lora: bool = field(
        default=False,
        metadata={"help": "Whether to apply LoRA adapters to the model."},
    )
    lora_r: Optional[int] = field(
        default=None,
        metadata={"help": "LoRA rank. Typical values: 8 for RoBERTa, 16 for DeBERTa V2 XXLarge."},
    )
    lora_alpha: Optional[int] = field(
        default=None,
        metadata={"help": "LoRA scaling alpha. Typical values: 16 for RoBERTa, 32 for DeBERTa V2."},
    )
    lora_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to a saved LoRA checkpoint to load (for evaluation or transfer)."},
    )


@dataclass
class DataTrainingArguments:
    """Arguments for dataset selection and preprocessing."""

    task_name: Optional[str] = field(
        default=None,
        metadata={
            "help": "The GLUE task to train on: " + ", ".join(TASK_TO_KEYS.keys()),
        },
    )
    max_seq_length: int = field(
        default=128,
        metadata={
            "help": (
                "Maximum total input sequence length after tokenization. "
                "Sequences longer are truncated, shorter are padded."
            )
        },
    )
    overwrite_cache: bool = field(
        default=False,
        metadata={"help": "Overwrite the cached preprocessed datasets."},
    )
    pad_to_max_length: bool = field(
        default=True,
        metadata={
            "help": (
                "Whether to pad all samples to max_seq_length. "
                "If False, pads dynamically to the longest in each batch."
            )
        },
    )
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={"help": "Truncate training set to this many examples (for debugging)."},
    )
    max_val_samples: Optional[int] = field(
        default=None,
        metadata={"help": "Truncate validation set to this many examples (for debugging)."},
    )
    train_file: Optional[str] = field(
        default=None,
        metadata={"help": "A CSV or JSON file containing the training data."},
    )
    validation_file: Optional[str] = field(
        default=None,
        metadata={"help": "A CSV or JSON file containing the validation data."},
    )

    def __post_init__(self) -> None:
        if self.task_name is not None:
            self.task_name = self.task_name.lower()
            if self.task_name not in TASK_TO_KEYS:
                raise ValueError(
                    f"Unknown task '{self.task_name}'. Choose from: "
                    + ", ".join(TASK_TO_KEYS.keys())
                )
        elif self.train_file is None or self.validation_file is None:
            raise ValueError("Provide either a GLUE task name or both train_file and validation_file.")
