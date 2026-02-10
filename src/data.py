"""
Dataset loading and preprocessing for GLUE benchmark tasks.

Handles loading datasets from the HuggingFace Hub (or local CSV/JSON files),
tokenizing inputs, and preparing train/eval/test splits.
"""

import logging
from typing import Dict, Optional, Tuple

from datasets import DatasetDict, load_dataset
from transformers import PreTrainedTokenizer

from src.args import TASK_TO_KEYS, DataTrainingArguments

logger = logging.getLogger(__name__)


def load_glue_dataset(
    task_name: Optional[str],
    train_file: Optional[str] = None,
    validation_file: Optional[str] = None,
) -> DatasetDict:
    """Load a GLUE task dataset or a custom CSV/JSON dataset.

    Args:
        task_name: Name of the GLUE task (e.g. 'mnli', 'sst2'). If provided,
            the dataset is downloaded from HuggingFace Hub.
        train_file: Path to a local training file (CSV or JSON).
        validation_file: Path to a local validation file (CSV or JSON).

    Returns:
        A ``DatasetDict`` with 'train' and 'validation' splits (and
        potentially 'test' and 'validation_matched' / 'validation_mismatched'
        for MNLI).
    """
    if task_name is not None:
        logger.info("Loading GLUE task '%s' from HuggingFace Hub.", task_name)
        return load_dataset("glue", task_name)

    if train_file is None or validation_file is None:
        raise ValueError("Provide either a GLUE task name or both train_file and validation_file.")

    data_files = {"train": train_file, "validation": validation_file}
    ext = train_file.rsplit(".", 1)[-1]
    if ext == "csv":
        return load_dataset("csv", data_files=data_files)
    return load_dataset("json", data_files=data_files)


def get_label_info(
    datasets: DatasetDict,
    task_name: Optional[str],
) -> Tuple[bool, int]:
    """Determine whether the task is regression and how many labels it has.

    Args:
        datasets: The loaded dataset dict.
        task_name: GLUE task name, or None for custom datasets.

    Returns:
        A tuple of (is_regression, num_labels).
    """
    if task_name is not None:
        is_regression = task_name == "stsb"
        if is_regression:
            return True, 1
        label_list = datasets["train"].features["label"].names
        return False, len(label_list)

    is_regression = datasets["train"].features["label"].dtype in ["float32", "float64"]
    if is_regression:
        return True, 1
    label_list = datasets["train"].unique("label")
    label_list.sort()
    return False, len(label_list)


def preprocess_dataset(
    datasets: DatasetDict,
    tokenizer: PreTrainedTokenizer,
    task_name: Optional[str],
    max_seq_length: int = 128,
    pad_to_max_length: bool = True,
    overwrite_cache: bool = False,
    label_to_id: Optional[Dict[int, int]] = None,
) -> DatasetDict:
    """Tokenize and preprocess the dataset for the given task.

    Args:
        datasets: Raw dataset dict from ``load_glue_dataset``.
        tokenizer: HuggingFace tokenizer.
        task_name: GLUE task name, or None for custom datasets.
        max_seq_length: Maximum sequence length after tokenization.
        pad_to_max_length: Whether to pad all samples to max_seq_length.
        overwrite_cache: If True, reprocess even if cached.
        label_to_id: Optional mapping from dataset label ids to model label ids.

    Returns:
        The tokenized ``DatasetDict``.
    """
    if task_name is not None:
        sentence1_key, sentence2_key = TASK_TO_KEYS[task_name]
    else:
        non_label_cols = [c for c in datasets["train"].column_names if c != "label"]
        if "sentence1" in non_label_cols and "sentence2" in non_label_cols:
            sentence1_key, sentence2_key = "sentence1", "sentence2"
        elif len(non_label_cols) >= 2:
            sentence1_key, sentence2_key = non_label_cols[0], non_label_cols[1]
        else:
            sentence1_key, sentence2_key = non_label_cols[0], None

    padding = "max_length" if pad_to_max_length else False
    max_seq_length = min(max_seq_length, tokenizer.model_max_length)

    def _tokenize(examples: dict) -> dict:
        args = (
            (examples[sentence1_key],)
            if sentence2_key is None
            else (examples[sentence1_key], examples[sentence2_key])
        )
        result = tokenizer(*args, padding=padding, max_length=max_seq_length, truncation=True)
        if label_to_id is not None and "label" in examples:
            result["label"] = [
                label_to_id[l] if l != -1 else -1 for l in examples["label"]
            ]
        return result

    return datasets.map(
        _tokenize,
        batched=True,
        load_from_cache_file=not overwrite_cache,
    )
