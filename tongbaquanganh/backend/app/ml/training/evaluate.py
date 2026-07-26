from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABEL_TO_ID = {"negative": 0, "neutral": 1, "positive": 2}


def expected_calibration_error(
    probabilities: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    accuracies = predictions == labels
    boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    score = 0.0
    for lower, upper in zip(boundaries[:-1], boundaries[1:], strict=True):
        mask = (confidences > lower) & (confidences <= upper)
        if mask.any():
            score += abs(accuracies[mask].mean() - confidences[mask].mean()) * mask.mean()
    return float(score)


@torch.inference_mode()
def evaluate_model(
    model_dir: str | Path,
    test_file: str | Path,
    output_file: str | Path,
    text_column: str = "text_en",
    label_column: str = "label",
    batch_size: int = 64,
    max_length: int = 256,
) -> dict[str, object]:
    frame = pd.read_parquet(test_file)
    labels = frame[label_column].map(LABEL_TO_ID).to_numpy()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    probabilities: list[np.ndarray] = []
    texts = frame[text_column].astype(str).tolist()
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[start : start + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)
        logits = model(**batch).logits
        probabilities.append(torch.softmax(logits, dim=-1).cpu().numpy())

    probability_matrix = np.concatenate(probabilities, axis=0)
    predictions = probability_matrix.argmax(axis=1)
    metrics: dict[str, object] = {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "weighted_f1": f1_score(labels, predictions, average="weighted"),
        "classification_report": classification_report(
            labels,
            predictions,
            target_names=["negative", "neutral", "positive"],
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
        "expected_calibration_error": expected_calibration_error(
            probability_matrix, labels
        ),
        "sample_count": int(len(labels)),
    }
    destination = Path(output_file)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics
