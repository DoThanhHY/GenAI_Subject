from __future__ import annotations

import hashlib
import io
from collections import Counter
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

router = APIRouter(tags=["Dashboard"])

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_EXTENSIONS = {".csv", ".xlsx"}

# In-memory store for last uploaded dashboard result.
# For production, replace with a proper database or file-based store.
_last_upload_result: dict[str, Any] | None = None


def _file_extension(filename: str) -> str:
    name = filename.lower().strip()
    for extension in ALLOWED_EXTENSIONS:
        if name.endswith(extension):
            return extension
    raise HTTPException(status_code=400, detail="Only CSV and XLSX uploads are supported")


async def _read_upload(file: UploadFile) -> tuple[bytes, str]:
    extension = _file_extension(file.filename or "")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 25MB limit")
    return content, extension


def _load_dataframe(content: bytes, extension: str) -> pd.DataFrame:
    try:
        if extension == ".csv":
            return pd.read_csv(io.BytesIO(content))
        return pd.read_excel(io.BytesIO(content))
    except Exception as exc:  # pragma: no cover - pandas/openpyxl error details vary
        message = f"Could not parse uploaded file: {exc}"
        raise HTTPException(status_code=400, detail=message) from exc


def _json_safe(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _profile_columns(df: pd.DataFrame) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    for column in df.columns:
        series = df[column]
        name = str(column).lower()
        non_null_ratio = float(series.notna().mean()) if len(series) else 0.0
        evidence: list[str] = []
        alternatives: list[str] = []

        numeric = pd.to_numeric(series, errors="coerce")
        numeric_ratio = float(numeric.notna().mean()) if len(series) else 0.0
        parsed_dates = pd.to_datetime(series, errors="coerce")
        date_ratio = float(parsed_dates.notna().mean()) if len(series) else 0.0

        text_series = series.dropna().astype(str)
        avg_text_length = float(text_series.str.len().mean()) if not text_series.empty else 0.0
        unique_ratio = float(series.nunique(dropna=True) / max(len(series), 1))

        role = "dimension"
        confidence = 0.55

        date_name_tokens = ["date", "time", "timestamp", "created", "order_purchase"]
        if any(token in name for token in date_name_tokens):
            evidence.append("name_hint")
            if date_ratio > 0.6:
                role, confidence = "datetime", max(0.88, date_ratio)
                evidence.append("parseable_datetime_ratio")
        elif date_ratio > 0.85:
            role, confidence = "datetime", date_ratio
            evidence.append("parseable_datetime_ratio")
        elif any(
            token in name
            for token in ["revenue", "sales", "amount", "price", "profit", "payment"]
        ):
            role, confidence = "currency_amount", 0.88 if numeric_ratio > 0.7 else 0.65
            evidence.extend(["name_hint", "numeric_ratio"])
            alternatives.append("measure")
        elif any(token in name for token in ["quantity", "qty", "units"]):
            role, confidence = "quantity", 0.88 if numeric_ratio > 0.7 else 0.65
            evidence.extend(["name_hint", "numeric_ratio"])
        elif any(token in name for token in ["unit_price", "unit price"]):
            role, confidence = "unit_price", 0.88 if numeric_ratio > 0.7 else 0.65
            evidence.extend(["name_hint", "numeric_ratio"])
        elif "discount" in name:
            role, confidence = "discount", 0.88 if numeric_ratio > 0.7 else 0.65
            evidence.extend(["name_hint", "numeric_ratio"])
        elif any(token in name for token in ["review", "feedback", "comment", "message", "text"]):
            role, confidence = "feedback_text", 0.92 if avg_text_length >= 12 else 0.72
            evidence.extend(["name_hint", "average_text_length", "non_numeric_ratio"])
            alternatives.append("dimension")
        elif "sentiment" in name or "label" in name:
            role, confidence = "sentiment_label", 0.9
            evidence.append("name_hint")
        elif any(token in name for token in ["customer", "buyer", "client"]):
            role, confidence = "customer", 0.84
            evidence.append("name_hint")
            alternatives.append("identifier")
        elif any(token in name for token in ["product", "item", "sku"]):
            role, confidence = "product", 0.84
            evidence.append("name_hint")
            alternatives.append("dimension")
        elif any(token in name for token in ["category", "segment"]):
            role, confidence = "category", 0.84
            evidence.append("name_hint")
        elif any(token in name for token in ["region", "state", "city", "country"]):
            role, confidence = "region", 0.84
            evidence.append("name_hint")
        elif any(token in name for token in ["id", "code", "uuid"]):
            role, confidence = "identifier", 0.8 if unique_ratio > 0.5 else 0.65
            evidence.extend(["name_hint", "unique_ratio"])
        elif numeric_ratio > 0.85:
            role, confidence = "measure", numeric_ratio
            evidence.append("numeric_ratio")
        else:
            evidence.append("categorical_or_text_distribution")

        profiles.append(
            {
                "column": str(column),
                "role": role,
                "confidence": round(min(float(confidence), 0.99), 2),
                "evidence": evidence,
                "alternatives": alternatives or ["ignore"],
                "non_null_ratio": round(non_null_ratio, 3),
            }
        )

    return profiles


def _first_column_by_role(profile: list[dict[str, Any]], *roles: str) -> str | None:
    matches = [item for item in profile if item["role"] in roles]
    matches.sort(key=lambda item: item["confidence"], reverse=True)
    return matches[0]["column"] if matches else None


def _calculate_dashboard(df: pd.DataFrame, profile: list[dict[str, Any]]) -> dict[str, Any]:
    amount_col = _first_column_by_role(profile, "currency_amount")
    quantity_col = _first_column_by_role(profile, "quantity")
    date_col = _first_column_by_role(profile, "datetime")
    product_col = _first_column_by_role(profile, "product", "category")
    region_col = _first_column_by_role(profile, "region")
    feedback_col = _first_column_by_role(profile, "feedback_text")
    sentiment_col = _first_column_by_role(profile, "sentiment_label")

    metrics: list[dict[str, Any]] = []
    total_revenue = None
    if amount_col:
        amount = pd.to_numeric(df[amount_col], errors="coerce")
        total_revenue = float(amount.dropna().sum())
        metrics.append(
            {
                "key": "total_revenue",
                "label": "Tổng doanh thu",
                "value": round(total_revenue, 2),
                "unit": "detected_currency",
                "formula": f"sum({amount_col})",
                "source_columns": [amount_col],
                "row_count": int(amount.notna().sum()),
            }
        )

    if quantity_col:
        quantity = pd.to_numeric(df[quantity_col], errors="coerce")
        metrics.append(
            {
                "key": "total_quantity",
                "label": "Tổng số lượng",
                "value": round(float(quantity.dropna().sum()), 2),
                "unit": "items",
                "formula": f"sum({quantity_col})",
                "source_columns": [quantity_col],
                "row_count": int(quantity.notna().sum()),
            }
        )

    identifier_cols = [item["column"] for item in profile if item["role"] == "identifier"]
    order_count = int(df[identifier_cols[0]].nunique()) if identifier_cols else int(len(df))
    metrics.append(
        {
            "key": "order_count",
            "label": "Số bản ghi/đơn hàng",
            "value": order_count,
            "unit": "records",
            "formula": f"nunique({identifier_cols[0]})" if identifier_cols else "count(rows)",
            "source_columns": identifier_cols[:1],
            "row_count": int(len(df)),
        }
    )

    revenue_series: list[dict[str, Any]] = []
    if amount_col and date_col:
        temp = df[[amount_col, date_col]].copy()
        temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")
        temp[amount_col] = pd.to_numeric(temp[amount_col], errors="coerce")
        temp = temp.dropna()
        if not temp.empty:
            grouped = (
                temp.groupby(temp[date_col].dt.to_period("M"))[amount_col]
                .sum()
                .reset_index(name="revenue")
            )
            revenue_series = [
                {"period": str(row[date_col]), "revenue": round(float(row["revenue"]), 2)}
                for _, row in grouped.iterrows()
            ]

    sentiment_summary: list[dict[str, Any]] = []
    if sentiment_col:
        counts = Counter(df[sentiment_col].dropna().astype(str).str.lower())
        sentiment_summary = [{"label": label, "count": count} for label, count in counts.items()]
    elif feedback_col:
        sentiment_summary = [
            {"label": "unprocessed_feedback", "count": int(df[feedback_col].notna().sum())}
        ]

    top_products: list[dict[str, Any]] = []
    if product_col and amount_col:
        temp = df[[product_col, amount_col]].copy()
        temp[amount_col] = pd.to_numeric(temp[amount_col], errors="coerce")
        temp = temp.dropna()
        top_products = [
            {"name": str(row[product_col]), "revenue": round(float(row[amount_col]), 2)}
            for _, row in temp.groupby(product_col, as_index=False)[amount_col]
            .sum()
            .sort_values(amount_col, ascending=False)
            .head(10)
            .iterrows()
        ]

    negative_feedback: list[dict[str, Any]] = []
    if feedback_col and sentiment_col:
        mask = df[sentiment_col].dropna().astype(str).str.lower().eq("negative")
        negative_feedback = [
            {str(col): _json_safe(value) for col, value in row.items()}
            for _, row in df.loc[mask].head(20).iterrows()
        ]

    insights = []
    if sentiment_summary:
        total_sentiment = sum(item["count"] for item in sentiment_summary)
        negative_count = next(
            (item["count"] for item in sentiment_summary if item["label"] == "negative"),
            0,
        )
        if total_sentiment:
            insights.append(
                {
                    "type": "sentiment",
                    "message": (
                        "Feedback tiêu cực chiếm "
                        f"{negative_count / total_sentiment:.1%} trong dữ liệu có nhãn."
                    ),
                }
            )
    if region_col and amount_col:
        temp = df[[region_col, amount_col]].copy()
        temp[amount_col] = pd.to_numeric(temp[amount_col], errors="coerce")
        temp = temp.dropna()
        if not temp.empty:
            top_region = (
                temp.groupby(region_col)[amount_col].sum().sort_values(ascending=False).head(1)
            )
            insights.append(
                {
                    "type": "region",
                    "message": (
                        f"Khu vực đóng góp cao nhất: {top_region.index[0]} "
                        f"({float(top_region.iloc[0]):.2f})."
                    ),
                }
            )

    anomalies: list[dict[str, Any]] = []
    if amount_col:
        amount = pd.to_numeric(df[amount_col], errors="coerce")
        q1, q3 = amount.quantile(0.25), amount.quantile(0.75)
        iqr = q3 - q1
        if pd.notna(iqr) and iqr > 0:
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            anomaly_rows = df[(amount < lower) | (amount > upper)].head(20)
            anomalies = [
                {
                    "row_index": int(index),
                    "column": amount_col,
                    "value": _json_safe(row[amount_col]),
                    "method": "IQR",
                    "note": "Statistical flag only; not a business cause.",
                }
                for index, row in anomaly_rows.iterrows()
            ]

    return {
        "kpis": metrics,
        "charts": {
            "revenue_by_period": revenue_series,
            "sentiment_distribution": sentiment_summary,
        },
        "top_products": top_products,
        "insights": insights,
        "feedback_needs_attention": negative_feedback,
        "anomalies": anomalies,
        "detected_columns": {
            "amount": amount_col,
            "quantity": quantity_col,
            "datetime": date_col,
            "product": product_col,
            "region": region_col,
            "feedback_text": feedback_col,
            "sentiment_label": sentiment_col,
        },
    }


@router.post("/upload")
async def upload_dataset(file: Annotated[UploadFile, File(...)]) -> dict[str, Any]:
    global _last_upload_result

    content, extension = await _read_upload(file)
    df = _load_dataframe(content, extension)
    profile = _profile_columns(df)
    dashboard = _calculate_dashboard(df, profile)

    result = {
        "file": {
            "name": file.filename,
            "sha256": hashlib.sha256(content).hexdigest(),
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
        },
        "schema_profile": profile,
        "preview": [
            {str(column): _json_safe(value) for column, value in row.items()}
            for _, row in df.head(20).iterrows()
        ],
        "dashboard": dashboard,
        "llm_calls": 0,
        "mode": "ANALYZE",
    }

    # Persist the dashboard result so /overview returns it on subsequent requests
    _last_upload_result = result
    return result


@router.get("/overview")
async def dashboard_overview() -> dict[str, Any]:
    if _last_upload_result is not None:
        # Return the persisted dashboard from the last upload
        dashboard = _last_upload_result.get("dashboard", {})
        return {
            "mode": "ANALYZE",
            "file": _last_upload_result.get("file"),
            "kpis": dashboard.get("kpis", []),
            "charts": dashboard.get("charts", {"revenue_by_period": [], "sentiment_distribution": []}),
            "top_products": dashboard.get("top_products", []),
            "insights": dashboard.get("insights", []),
            "feedback_needs_attention": dashboard.get("feedback_needs_attention", []),
            "anomalies": dashboard.get("anomalies", []),
            "detected_columns": dashboard.get("detected_columns", {}),
            "llm_calls": 0,
        }
    return {
        "mode": "ANALYZE",
        "message": "Upload a CSV/XLSX file to compute pandas/numpy-derived dashboard metrics.",
        "kpis": [],
        "charts": {"revenue_by_period": [], "sentiment_distribution": []},
        "top_products": [],
        "insights": [],
        "feedback_needs_attention": [],
        "llm_calls": 0,
    }
