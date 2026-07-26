from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
from fastapi import UploadFile


NUMERIC_HINTS = (
    "revenue",
    "amount",
    "total",
    "price",
    "sales",
    "qty",
    "quantity",
    "payment",
    "freight",
    "discount",
    "value",
    "cost",
)
TEXT_HINTS = ("review", "feedback", "comment", "message", "text", "content", "title")
DATE_HINTS = ("date", "time", "timestamp", "created", "approved", "delivered")
CATEGORY_HINTS = ("category", "product", "seller", "customer", "segment", "state", "city")
RATING_HINTS = ("rating", "score", "stars", "review_score")


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    role: str
    confidence: float
    non_null_ratio: float
    unique_count: int


@dataclass
class ParsedDataset:
    filename: str
    dataframe: pd.DataFrame
    schema_profile: list[ColumnProfile]
    numeric_columns: list[str] = field(default_factory=list)
    text_columns: list[str] = field(default_factory=list)
    date_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    rating_columns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def numeric_matrix(self) -> np.ndarray:
        if not self.numeric_columns:
            return np.empty((len(self.dataframe), 0), dtype=np.float32)
        frame = self.dataframe[self.numeric_columns].apply(pd.to_numeric, errors="coerce")
        frame = frame.replace([np.inf, -np.inf], np.nan).fillna(frame.median(numeric_only=True))
        frame = frame.fillna(0.0)
        values = frame.to_numpy(dtype=np.float32)
        mean = values.mean(axis=0, keepdims=True)
        std = values.std(axis=0, keepdims=True)
        return (values - mean) / np.where(std < 1e-6, 1.0, std)


async def parse_upload_file(file: UploadFile) -> ParsedDataset:
    content = await file.read()
    return parse_bytes(content, file.filename or "uploaded.csv")


def parse_bytes(content: bytes, filename: str) -> ParsedDataset:
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else "csv"
    if suffix == "csv":
        df = pd.read_csv(BytesIO(content))
    elif suffix in {"xlsx", "xls"}:
        df = pd.read_excel(BytesIO(content))
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    df = normalize_columns(df)
    parsed = infer_schema(df, filename)
    if not parsed.numeric_columns:
        parsed.warnings.append("Không phát hiện cột số phù hợp cho VAE latent parser.")
    if not parsed.text_columns:
        parsed.warnings.append("Không phát hiện cột text phù hợp cho sentiment classifier.")
    return parsed


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized.columns = [
        str(col).strip().replace(" ", "_").replace("-", "_").lower() for col in normalized.columns
    ]
    return normalized


def infer_schema(df: pd.DataFrame, filename: str = "dataset") -> ParsedDataset:
    profiles: list[ColumnProfile] = []
    numeric_columns: list[str] = []
    text_columns: list[str] = []
    date_columns: list[str] = []
    categorical_columns: list[str] = []
    rating_columns: list[str] = []

    for column in df.columns:
        series = df[column]
        lower = column.lower()
        non_null_ratio = float(series.notna().mean()) if len(series) else 0.0
        unique_count = int(series.nunique(dropna=True))
        role = "unknown"
        confidence = 0.35

        numeric_series = pd.to_numeric(series, errors="coerce")
        numeric_ratio = float(numeric_series.notna().mean()) if len(series) else 0.0

        if any(hint in lower for hint in RATING_HINTS) and numeric_ratio > 0.5:
            role, confidence = "rating", 0.9
            rating_columns.append(column)
            numeric_columns.append(column)
        elif any(hint in lower for hint in NUMERIC_HINTS) or numeric_ratio > 0.85:
            role, confidence = "numeric", 0.85 if numeric_ratio > 0.85 else 0.7
            numeric_columns.append(column)
        elif any(hint in lower for hint in DATE_HINTS):
            role, confidence = "date", 0.8
            date_columns.append(column)
        elif any(hint in lower for hint in TEXT_HINTS):
            role, confidence = "text", 0.85
            text_columns.append(column)
        elif series.dtype == "object":
            avg_len = series.dropna().astype(str).str.len().mean() if series.notna().any() else 0
            if avg_len and avg_len > 30:
                role, confidence = "text", 0.65
                text_columns.append(column)
            elif any(hint in lower for hint in CATEGORY_HINTS) or unique_count < max(50, len(df) // 10):
                role, confidence = "categorical", 0.65
                categorical_columns.append(column)

        profiles.append(
            ColumnProfile(
                name=column,
                dtype=str(series.dtype),
                role=role,
                confidence=confidence,
                non_null_ratio=non_null_ratio,
                unique_count=unique_count,
            )
        )

    return ParsedDataset(
        filename=filename,
        dataframe=df,
        schema_profile=profiles,
        numeric_columns=list(dict.fromkeys(numeric_columns)),
        text_columns=list(dict.fromkeys(text_columns)),
        date_columns=list(dict.fromkeys(date_columns)),
        categorical_columns=list(dict.fromkeys(categorical_columns)),
        rating_columns=list(dict.fromkeys(rating_columns)),
    )


def profile_to_dict(profile: ColumnProfile) -> dict[str, Any]:
    return {
        "name": profile.name,
        "dtype": profile.dtype,
        "role": profile.role,
        "confidence": profile.confidence,
        "non_null_ratio": profile.non_null_ratio,
        "unique_count": profile.unique_count,
    }