from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass(frozen=True)
class SentimentPrediction:
    label: str
    confidence: float
    probabilities: dict[str, float]


class EnglishSentimentPredictor:
    def __init__(self, model_path: str, max_length: int = 256) -> None:
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, texts: Sequence[str]) -> list[SentimentPrediction]:
        encoded = self.tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)
        probability_matrix = torch.softmax(self.model(**encoded).logits, dim=-1).cpu()
        results: list[SentimentPrediction] = []
        for probabilities in probability_matrix:
            index = int(probabilities.argmax())
            label = self.model.config.id2label[index]
            mapping = {
                self.model.config.id2label[i]: float(value)
                for i, value in enumerate(probabilities)
            }
            results.append(
                SentimentPrediction(
                    label=label,
                    confidence=float(probabilities[index]),
                    probabilities=mapping,
                )
            )
        return results
