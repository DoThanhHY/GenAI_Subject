from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

from app.ml.training.datasets.olist.labels import score_to_sentiment

REQUIRED_COLUMNS = {
    "review_id",
    "order_id",
    "review_score",
    "review_comment_title",
    "review_comment_message",
}


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    return re.sub(r"\s+", " ", text)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prepare_olist_reviews(source_path: str | Path) -> pd.DataFrame:
    dataframe = pd.read_csv(source_path)
    missing = REQUIRED_COLUMNS.difference(dataframe.columns)
    if missing:
        raise ValueError(f"Missing required Olist columns: {sorted(missing)}")

    dataframe["review_title_pt"] = dataframe["review_comment_title"].map(normalize_text)
    dataframe["review_message_pt"] = dataframe["review_comment_message"].map(normalize_text)

    has_title = dataframe["review_title_pt"].str.len().gt(0)
    has_message = dataframe["review_message_pt"].str.len().gt(0)
    dataframe["text_pt"] = dataframe["review_title_pt"]
    dataframe.loc[has_title & has_message, "text_pt"] += ". "
    dataframe["text_pt"] += dataframe["review_message_pt"]
    dataframe["text_pt"] = dataframe["text_pt"].str.strip(" .")

    dataframe["label"] = dataframe["review_score"].astype("Int64").map(
        lambda value: score_to_sentiment(int(value)) if pd.notna(value) else None
    )
    dataframe = dataframe.loc[
        dataframe["text_pt"].str.len().gt(0) & dataframe["label"].notna()
    ].copy()
    dataframe["text_pt_hash"] = dataframe["text_pt"].map(text_hash)

    optional_columns = [
        column
        for column in ["review_creation_date", "review_answer_timestamp"]
        if column in dataframe.columns
    ]
    return dataframe[
        [
            "review_id",
            "order_id",
            "review_score",
            "label",
            "review_title_pt",
            "review_message_pt",
            "text_pt",
            "text_pt_hash",
            *optional_columns,
        ]
    ].reset_index(drop=True)


def save_prepared_reviews(source_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    dataframe = prepare_olist_reviews(source_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_parquet(output, index=False)
    return dataframe
