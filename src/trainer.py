"""
Training orchestration for LoRA fine-tuning on GLUE tasks.

Provides a high-level ``run_training`` function that wires together dataset
loading, model configuration, parameter freezing, and the HuggingFace
Trainer for a complete training or evaluation run.
"""

import logging
import os
import random
from typing import Optional

import numpy as np
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    PretrainedConfig,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
)

from src.args import TASK_TO_KEYS, DataTrainingArguments, ModelArguments
from src.data import get_label_info, load_glue_dataset, preprocess_dataset
from src.metrics import build_compute_metrics
from src.model import freeze_non_lora_params, load_model_with_lora

logger = logging.getLogger(__name__)


def run_training(
    model_args: ModelArguments,
    data_args: DataTrainingArguments,
    training_args: TrainingArguments,
) -> dict:
    """Execute a full training and/or evaluation run.

    This is the main entry point that orchestrates the entire pipeline:
    loading data, building the model with LoRA, freezing parameters,
    training, and evaluating.

    Args:
        model_args: Model and LoRA configuration.
        data_args: Dataset and preprocessing configuration.
        training_args: HuggingFace TrainingArguments.

    Returns:
        A dict with 'train_metrics' and/or 'eval_metrics' depending on
        which phases were run.
    """
    set_seed(training_args.seed)

    # Load dataset
    datasets = load_glue_dataset(
        task_name=data_args.task_name,
        train_file=data_args.train_file,
        validation_file=data_args.validation_file,
    )

    # Determine labels
    is_regression, num_labels = get_label_info(datasets, data_args.task_name)
    logger.info("Task: %s | Regression: %s | Num labels: %d", data_args.task_name, is_regression, num_labels)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name or model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        use_fast=model_args.use_fast_tokenizer,
        revision=model_args.model_revision,
    )

    # Load model with LoRA
    model = load_model_with_lora(
        model_name_or_path=model_args.model_name_or_path,
        num_labels=num_labels,
        task_name=data_args.task_name,
        apply_lora=model_args.apply_lora,
        lora_r=model_args.lora_r,
        lora_alpha=model_args.lora_alpha,
        lora_path=model_args.lora_path,
        config_name=model_args.config_name,
        cache_dir=model_args.cache_dir,
        model_revision=model_args.model_revision,
        cls_dropout=getattr(training_args, "cls_dropout", None),
    )

    # Freeze non-LoRA parameters
    freeze_non_lora_params(model, apply_lora=model_args.apply_lora)

    # Handle label-to-id mapping
    label_to_id = None
    if not is_regression and data_args.task_name is not None:
        if model.config.label2id != PretrainedConfig(num_labels=num_labels).label2id:
            label_name_to_id = {k.lower(): v for k, v in model.config.label2id.items()}
            label_list = datasets["train"].features["label"].names
            if list(sorted(label_name_to_id.keys())) == list(sorted(label_list)):
                label_to_id = {i: int(label_name_to_id[label_list[i]]) for i in range(num_labels)}

    # Preprocess
    datasets = preprocess_dataset(
        datasets=datasets,
        tokenizer=tokenizer,
        task_name=data_args.task_name,
        max_seq_length=data_args.max_seq_length,
        pad_to_max_length=data_args.pad_to_max_length,
        overwrite_cache=data_args.overwrite_cache,
        label_to_id=label_to_id,
    )

    # Prepare splits
    train_dataset = None
    if training_args.do_train:
        train_dataset = datasets["train"]
        if data_args.max_train_samples is not None:
            train_dataset = train_dataset.select(range(data_args.max_train_samples))

    eval_dataset = None
    if training_args.do_eval:
        eval_key = "validation_matched" if data_args.task_name == "mnli" else "validation"
        eval_dataset = datasets[eval_key]
        if data_args.max_val_samples is not None:
            eval_dataset = eval_dataset.select(range(data_args.max_val_samples))

    # Metrics
    compute_metrics = build_compute_metrics(data_args.task_name, is_regression)

    # Data collator
    if data_args.pad_to_max_length:
        data_collator = default_data_collator
    elif training_args.fp16:
        data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    else:
        data_collator = None

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    results = {}

    # Train
    if training_args.do_train:
        logger.info("Starting training...")
        train_result = trainer.train()
        metrics = train_result.metrics
        trainer.save_model()
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()
        results["train_metrics"] = metrics

    # Evaluate
    if training_args.do_eval:
        logger.info("Starting evaluation...")
        tasks = [data_args.task_name]
        eval_datasets = [eval_dataset]

        # MNLI has matched and mismatched validation sets
        if data_args.task_name == "mnli":
            tasks.append("mnli-mm")
            eval_datasets.append(datasets["validation_mismatched"])

        eval_results = {}
        for ds, task in zip(eval_datasets, tasks):
            metrics = trainer.evaluate(eval_dataset=ds)
            trainer.log_metrics("eval", metrics)
            trainer.save_metrics("eval", metrics)
            eval_results[task] = metrics

        results["eval_metrics"] = eval_results

    return results
