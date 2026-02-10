"""
Model loading with LoRA adapter injection and parameter freezing.

Loads a HuggingFace pretrained model for sequence classification and
optionally injects LoRA configuration through the model config. Implements
parameter freezing so only LoRA adapter weights (and the classification head)
are trainable.
"""

import logging
from typing import Optional

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, PretrainedConfig

logger = logging.getLogger(__name__)


def load_model_with_lora(
    model_name_or_path: str,
    num_labels: int,
    task_name: Optional[str] = None,
    apply_lora: bool = False,
    lora_r: Optional[int] = None,
    lora_alpha: Optional[int] = None,
    lora_path: Optional[str] = None,
    config_name: Optional[str] = None,
    cache_dir: Optional[str] = None,
    model_revision: str = "main",
    cls_dropout: Optional[float] = None,
) -> AutoModelForSequenceClassification:
    """Load a pretrained model with optional LoRA configuration.

    This function creates a model config with LoRA parameters injected,
    loads the pretrained weights, and optionally loads a saved LoRA
    checkpoint on top.

    Note: This requires a modified HuggingFace Transformers fork that
    supports LoRA injection via config parameters (``apply_lora``,
    ``lora_r``, ``lora_alpha``). See the README for environment setup.

    Args:
        model_name_or_path: HuggingFace model identifier or local path.
        num_labels: Number of output labels for the classification head.
        task_name: GLUE task name for finetuning_task config.
        apply_lora: Whether to enable LoRA adapters.
        lora_r: LoRA rank dimension.
        lora_alpha: LoRA scaling factor.
        lora_path: Path to a saved LoRA checkpoint file to load.
        config_name: Override config name/path if different from model.
        cache_dir: Directory for caching downloaded models.
        model_revision: Specific model version (branch, tag, or commit).
        cls_dropout: Classifier dropout (used by DeBERTa V2).

    Returns:
        A ``AutoModelForSequenceClassification`` instance with LoRA
        configured (if requested).
    """
    config_kwargs = {
        "num_labels": num_labels,
        "finetuning_task": task_name,
        "cache_dir": cache_dir,
        "revision": model_revision,
    }

    # Inject LoRA settings into config (requires modified Transformers fork)
    if apply_lora:
        config_kwargs["apply_lora"] = True
        config_kwargs["lora_r"] = lora_r
        config_kwargs["lora_alpha"] = lora_alpha
        logger.info("LoRA enabled: r=%s, alpha=%s", lora_r, lora_alpha)

    if cls_dropout is not None:
        config_kwargs["cls_dropout"] = cls_dropout

    config = AutoConfig.from_pretrained(
        config_name if config_name else model_name_or_path,
        **config_kwargs,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        config=config,
        cache_dir=cache_dir,
        revision=model_revision,
    )

    # Load saved LoRA weights if provided
    if apply_lora and lora_path is not None:
        lora_state_dict = torch.load(lora_path, map_location="cpu")
        logger.info("Loading LoRA state dict from %s (%d keys)", lora_path, len(lora_state_dict))
        model.load_state_dict(lora_state_dict, strict=False)

    return model


def freeze_non_lora_params(
    model: torch.nn.Module,
    apply_lora: bool = False,
) -> None:
    """Freeze all base model parameters, keeping only LoRA and classifier head trainable.

    For parameters within the encoder backbone (names starting with 'roberta'
    or 'deberta'), only those containing 'lora' remain trainable. The
    classification head is always kept trainable.

    Args:
        model: The model to freeze.
        apply_lora: Whether LoRA is active. If False, this is a no-op.
    """
    if not apply_lora:
        return

    trainable_count = 0
    frozen_count = 0

    for name, param in model.named_parameters():
        if name.startswith("deberta") or name.startswith("roberta"):
            if "lora" in name:
                param.requires_grad = True
                trainable_count += 1
            else:
                param.requires_grad = False
                frozen_count += 1
        else:
            # Classification head and other non-backbone params stay trainable
            param.requires_grad = True
            trainable_count += 1

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Parameter freeze complete: %d trainable / %d total (%.2f%%)",
        trainable_params,
        total_params,
        100.0 * trainable_params / total_params,
    )
