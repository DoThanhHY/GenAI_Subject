from __future__ import annotations

from typing import Literal

SentimentLabel = Literal["negative", "neutral", "positive"]


def score_to_sentiment(score: int) -> SentimentLabel:
    if score in (1, 2):
        return "negative"
    if score == 3:
        return "neutral"
    if score in (4, 5):
        return "positive"
    raise ValueError(f"Invalid Olist review score: {score}")
