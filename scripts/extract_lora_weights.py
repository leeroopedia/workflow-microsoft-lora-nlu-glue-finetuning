#!/usr/bin/env python3
"""
Extract LoRA-only weights from a full training checkpoint.

After training with HuggingFace Trainer, the saved checkpoint contains
both the base model weights and the LoRA adapter weights. This script
extracts only the LoRA parameters (and the classification head) to
produce a minimal checkpoint file.

Usage:
  python scripts/extract_lora_weights.py \\
    --input outputs/roberta_base_mnli/model/pytorch_model.bin \\
    --output outputs/roberta_base_mnli/lora_weights.bin

  # With naming convention conversion (e.g. for loralib compatibility):
  python scripts/extract_lora_weights.py \\
    --input outputs/roberta_base_mnli/model/pytorch_model.bin \\
    --output outputs/roberta_base_mnli/lora_weights.bin \\
    --convert_names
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


def extract_lora_weights(
    state_dict: dict,
    convert_names: bool = False,
) -> OrderedDict:
    """Extract LoRA parameters from a full model state dict.

    Keeps parameters that contain 'lora' in their name, plus any
    parameters outside the backbone (i.e. the classification head).

    Args:
        state_dict: Full model state dict.
        convert_names: If True, convert internal LoRA naming to loralib
            conventions (e.g. 'query_lora_a.weight' -> 'query_proj.lora_A').

    Returns:
        An OrderedDict containing only LoRA and classifier parameters.
    """
    lora_dict = OrderedDict()

    for name, value in state_dict.items():
        is_backbone = name.startswith("deberta") or name.startswith("roberta")

        if "lora" in name or not is_backbone:
            new_name = name
            if convert_names:
                new_name = (
                    new_name
                    .replace("self.query_lora_a.weight", "self.query_proj.lora_A")
                    .replace("self.query_lora_b.weight", "self.query_proj.lora_B")
                    .replace("self.value_lora_a.weight", "self.value_proj.lora_A")
                    .replace("self.value_lora_b.weight", "self.value_proj.lora_B")
                )
            lora_dict[new_name] = value

    return lora_dict


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract LoRA weights from a full training checkpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the full model checkpoint (pytorch_model.bin).",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to save the extracted LoRA weights.",
    )
    parser.add_argument(
        "--convert_names",
        action="store_true",
        help="Convert internal LoRA naming to loralib conventions.",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"Input checkpoint not found: {args.input}")

    logger.info("Loading checkpoint: %s", args.input)
    state_dict = torch.load(args.input, map_location="cpu")

    lora_dict = extract_lora_weights(state_dict, convert_names=args.convert_names)
    logger.info(
        "Extracted %d LoRA parameters (from %d total).",
        len(lora_dict),
        len(state_dict),
    )

    # Report size
    total_params = sum(v.numel() for v in lora_dict.values())
    logger.info("Total trainable parameter count: %d", total_params)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    torch.save(lora_dict, args.output)
    file_size_mb = os.path.getsize(args.output) / (1024 * 1024)
    logger.info("Saved LoRA checkpoint: %s (%.1f MB)", args.output, file_size_mb)


if __name__ == "__main__":
    main()
