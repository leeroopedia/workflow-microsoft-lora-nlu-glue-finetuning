#!/usr/bin/env python3
"""
Train a RoBERTa or DeBERTa model with LoRA on a GLUE benchmark task.

This is the main entry point for fine-tuning. It supports two modes:

  1. CLI flags (standard HuggingFace style):
     python scripts/train.py \\
       --model_name_or_path roberta-base \\
       --task_name mnli \\
       --apply_lora --lora_r 8 --lora_alpha 16 \\
       --do_train --do_eval \\
       --output_dir outputs/roberta_base_mnli

  2. YAML config file:
     python scripts/train.py --config configs/roberta_base_mnli.yaml

For distributed training:
  python -m torch.distributed.launch --nproc_per_node=4 scripts/train.py \\
    --config configs/roberta_base_mnli.yaml
"""

import logging
import sys
import os

import yaml
from transformers import HfArgumentParser, TrainingArguments

# Allow imports from project root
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
    # Check if a YAML config was provided
    if "--config" in sys.argv:
        config_idx = sys.argv.index("--config")
        config_path = sys.argv[config_idx + 1]
        # Remove --config and its value from argv before parsing
        remaining_argv = sys.argv[:config_idx] + sys.argv[config_idx + 2:]

        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        # Convert YAML config to CLI args and combine with remaining args
        config_args = []
        for key, value in config.items():
            if isinstance(value, bool):
                if value:
                    config_args.append(f"--{key}")
            else:
                config_args.append(f"--{key}")
                config_args.append(str(value))

        sys.argv = remaining_argv + config_args

    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    logger.info("Model: %s", model_args.model_name_or_path)
    logger.info("Task: %s", data_args.task_name)
    logger.info("LoRA: enabled=%s, r=%s, alpha=%s", model_args.apply_lora, model_args.lora_r, model_args.lora_alpha)
    logger.info("Output: %s", training_args.output_dir)

    results = run_training(model_args, data_args, training_args)

    if "train_metrics" in results:
        logger.info("Training metrics: %s", results["train_metrics"])
    if "eval_metrics" in results:
        for task, metrics in results["eval_metrics"].items():
            logger.info("Eval metrics [%s]: %s", task, metrics)


if __name__ == "__main__":
    main()
