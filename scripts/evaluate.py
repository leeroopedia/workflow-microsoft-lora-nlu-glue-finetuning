#!/usr/bin/env python3
"""
Evaluate a saved LoRA checkpoint on a GLUE benchmark task.

Loads the base pretrained model, applies the LoRA adapter weights, and
runs evaluation on the validation set.

Usage:
  python scripts/evaluate.py \\
    --model_name_or_path roberta-base \\
    --task_name mnli \\
    --apply_lora --lora_r 8 --lora_alpha 16 \\
    --lora_path outputs/roberta_base_mnli/model/pytorch_model.bin \\
    --output_dir outputs/roberta_base_mnli/eval

For distributed evaluation:
  python -m torch.distributed.launch --nproc_per_node=4 scripts/evaluate.py \\
    --model_name_or_path roberta-base \\
    --task_name mnli \\
    --apply_lora --lora_r 8 --lora_alpha 16 \\
    --lora_path outputs/roberta_base_mnli/model/pytorch_model.bin \\
    --output_dir outputs/roberta_base_mnli/eval
"""

import logging
import sys
import os

from transformers import HfArgumentParser, TrainingArguments

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.args import DataTrainingArguments, ModelArguments
from src.trainer import run_training

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Force evaluation mode
    training_args.do_train = False
    training_args.do_eval = True

    if not model_args.apply_lora or model_args.lora_path is None:
        logger.warning(
            "For LoRA evaluation, use --apply_lora with --lora_path pointing "
            "to a saved checkpoint. Running base model evaluation."
        )

    logger.info("Evaluating model: %s", model_args.model_name_or_path)
    logger.info("Task: %s", data_args.task_name)
    if model_args.lora_path:
        logger.info("LoRA checkpoint: %s", model_args.lora_path)

    results = run_training(model_args, data_args, training_args)

    if "eval_metrics" in results:
        for task, metrics in results["eval_metrics"].items():
            logger.info("Evaluation results [%s]:", task)
            for key, value in metrics.items():
                logger.info("  %s = %.4f", key, value)


if __name__ == "__main__":
    main()
