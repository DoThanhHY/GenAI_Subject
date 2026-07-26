from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from app.ml.training.trainers.text_classifier import (
    ClassifierTrainingConfig,
    train_classifier,
)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def run_training(config_path: str | Path) -> None:
    config = load_yaml(config_path)
    dataset_config = config["dataset"]
    model_config = config["model"]
    training_config = config["training"]
    processed_dir = Path(dataset_config["processed_dir"])

    train_frame = pd.read_parquet(processed_dir / "train.parquet")
    validation_frame = pd.read_parquet(processed_dir / "validation.parquet")

    trainer_config = ClassifierTrainingConfig(
        base_model=model_config["base_model"],
        output_dir=training_config["output_dir"],
        text_column=dataset_config["training_text_column"],
        label_column=dataset_config["label_column"],
        max_length=model_config["max_length"],
        epochs=training_config["epochs"],
        train_batch_size=training_config["train_batch_size"],
        evaluation_batch_size=training_config["evaluation_batch_size"],
        learning_rate=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
        warmup_ratio=training_config["warmup_ratio"],
        gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
        early_stopping_patience=training_config["early_stopping_patience"],
        seed=training_config["seed"],
    )
    train_classifier(train_frame, validation_frame, trainer_config)
