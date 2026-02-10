#!/usr/bin/env python3
"""
Convert LoRA weight naming conventions between formats.

The modified HuggingFace Transformers fork uses internal naming like
'self.query_lora_a.weight' while the loralib package expects
'self.query_proj.lora_A'. This utility converts between the two.

Usage:
  python utils/convert_lora_names.py \\
    --input lora_checkpoint.bin \\
    --output lora_checkpoint_converted.bin
"""

import argparse
import logging
import os
from collections import OrderedDict

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Mapping from internal names to loralib-compatible names
NAME_CONVERSIONS = [
    ("self.query_lora_a.weight", "self.query_proj.lora_A"),
    ("self.query_lora_b.weight", "self.query_proj.lora_B"),
    ("self.value_lora_a.weight", "self.value_proj.lora_A"),
    ("self.value_lora_b.weight", "self.value_proj.lora_B"),
]


def convert_names(state_dict: dict) -> OrderedDict:
    """Convert parameter names from HF-fork format to loralib format.

    Args:
        state_dict: A state dict with internal LoRA naming.

    Returns:
        A new OrderedDict with converted parameter names.
    """
    converted = OrderedDict()
    for name, value in state_dict.items():
        new_name = name
        for old, new in NAME_CONVERSIONS:
            new_name = new_name.replace(old, new)
        converted[new_name] = value
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert LoRA weight naming conventions.",
    )
    parser.add_argument("--input", type=str, required=True, help="Input checkpoint path.")
    parser.add_argument("--output", type=str, required=True, help="Output checkpoint path.")
    args = parser.parse_args()

    logger.info("Loading: %s", args.input)
    state_dict = torch.load(args.input, map_location="cpu")

    converted = convert_names(state_dict)

    renamed_count = sum(
        1 for old, new in zip(state_dict.keys(), converted.keys()) if old != new
    )
    logger.info("Renamed %d / %d parameters.", renamed_count, len(converted))

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    torch.save(converted, args.output)
    logger.info("Saved: %s", args.output)


if __name__ == "__main__":
    main()
