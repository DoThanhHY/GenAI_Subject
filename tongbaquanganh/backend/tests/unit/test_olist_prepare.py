import pandas as pd

from app.ml.training.datasets.olist.labels import score_to_sentiment
from app.ml.training.datasets.olist.prepare import normalize_text


def test_score_to_sentiment() -> None:
    assert score_to_sentiment(1) == "negative"
    assert score_to_sentiment(3) == "neutral"
    assert score_to_sentiment(5) == "positive"


def test_normalize_text() -> None:
    assert normalize_text("  muito   bom  ") == "muito bom"
    assert normalize_text(pd.NA) == ""
