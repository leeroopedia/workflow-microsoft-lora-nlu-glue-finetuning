"""
Task-specific metric computation for GLUE benchmark evaluation.

Each GLUE task uses a different primary metric:
  - CoLA: Matthew's correlation coefficient
  - STS-B: Pearson and Spearman correlations (combined score)
  - MRPC, QQP: Accuracy and F1
  - All others: Accuracy
"""

import logging
from typing import Callable, Optional

import numpy as np
from datasets import load_metric
from transformers import EvalPrediction

logger = logging.getLogger(__name__)


def build_compute_metrics(
    task_name: Optional[str],
    is_regression: bool,
) -> Callable[[EvalPrediction], dict]:
    """Build a compute_metrics function for the HuggingFace Trainer.

    Args:
        task_name: GLUE task name, or None for custom tasks.
        is_regression: Whether the task is a regression problem (STS-B).

    Returns:
        A callable that takes an ``EvalPrediction`` and returns a dict of
        metric name to float value.
    """
    metric = None
    if task_name is not None:
        metric = load_metric("glue", task_name)

    def compute_metrics(p: EvalPrediction) -> dict:
        preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        preds = np.squeeze(preds) if is_regression else np.argmax(preds, axis=1)

        if metric is not None:
            result = metric.compute(predictions=preds, references=p.label_ids)
            if len(result) > 1:
                result["combined_score"] = np.mean(list(result.values())).item()
            return result

        if is_regression:
            return {"mse": ((preds - p.label_ids) ** 2).mean().item()}
        return {"accuracy": (preds == p.label_ids).astype(np.float32).mean().item()}

    return compute_metrics
