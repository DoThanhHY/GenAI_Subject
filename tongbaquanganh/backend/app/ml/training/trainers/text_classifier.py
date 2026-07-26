from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import evaluate
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)


class WeightedTrainer(Trainer):
    def __init__(self, *args: Any, class_weights: torch.Tensor | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        **_: Any,
    ) -> Any:
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weights = self.class_weights.to(outputs.logits.device) if self.class_weights is not None else None
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weights)
        return (loss, outputs) if return_outputs else loss


@dataclass(frozen=True)
class ClassifierTrainingConfig:
    base_model: str
    output_dir: str
    text_column: str = "text_en"
    label_column: str = "label"
    max_length: int = 256
    epochs: int = 4
    train_batch_size: int = 32
    evaluation_batch_size: int = 64
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 1
    early_stopping_patience: int = 2
    seed: int = 42


LABEL_TO_ID = {"negative": 0, "neutral": 1, "positive": 2}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}


def _to_dataset(dataframe: pd.DataFrame, config: ClassifierTrainingConfig) -> Dataset:
    subset = dataframe[[config.text_column, config.label_column]].copy()
    subset["labels"] = subset[config.label_column].map(LABEL_TO_ID)
    if subset["labels"].isna().any():
        raise ValueError("Unknown sentiment label detected")
    subset["labels"] = subset["labels"].astype(int)
    return Dataset.from_pandas(
        subset[[config.text_column, "labels"]], preserve_index=False
    )


def train_classifier(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    config: ClassifierTrainingConfig,
) -> Trainer:
    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.base_model,
        num_labels=len(LABEL_TO_ID),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    def tokenize(batch: dict[str, list[Any]]) -> dict[str, Any]:
        return tokenizer(
            batch[config.text_column],
            truncation=True,
            max_length=config.max_length,
        )

    train_dataset = _to_dataset(train_frame, config).map(tokenize, batched=True)
    validation_dataset = _to_dataset(validation_frame, config).map(tokenize, batched=True)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array(sorted(LABEL_TO_ID.values())),
        y=train_dataset["labels"],
    )
    accuracy = evaluate.load("accuracy")
    f1 = evaluate.load("f1")

    def compute_metrics(prediction: Any) -> dict[str, float]:
        logits, labels = prediction
        predictions = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy.compute(predictions=predictions, references=labels)["accuracy"],
            "macro_f1": f1.compute(
                predictions=predictions,
                references=labels,
                average="macro",
            )["f1"],
            "weighted_f1": f1.compute(
                predictions=predictions,
                references=labels,
                average="weighted",
            )["f1"],
        }

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.evaluation_batch_size,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        seed=config.seed,
        report_to="none",
    )

    trainer = WeightedTrainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        class_weights=torch.tensor(class_weights, dtype=torch.float32),
        callbacks=[EarlyStoppingCallback(config.early_stopping_patience)],
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return trainer
