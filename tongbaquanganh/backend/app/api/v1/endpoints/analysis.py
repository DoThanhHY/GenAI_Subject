from __future__ import annotations

import hashlib
import io
import json
from collections import Counter
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.api.v1.endpoints.sentiment import predict_one

router = APIRouter(tags=["Unified Analysis"])

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_EXTENSIONS = {".csv", ".xlsx"}

MappingRole = Literal[
    "ignore",
    "order_id",
    "order_date",
    "revenue",
    "unit_price",
    "quantity",
    "discount",
    "shipping_fee",
    "product_id",
    "product_name",
    "category",
    "category_english",
    "seller_id",
    "customer_id",
    "region",
    "feedback_text",
    "feedback_title",
    "sentiment_label",
    "rating_score",
    "review_date",
    "language",
]


class BusinessRules(BaseModel):
    include_shipping_in_revenue: bool = False
    quantity_default: float | None = 1


class MappingConfig(BaseModel):
    version: int = 1
    columns: dict[str, MappingRole] = Field(default_factory=dict)
    business_rules: BusinessRules = Field(default_factory=BusinessRules)


_last_analysis_result: dict[str, Any] | None = None


def _file_extension(filename: str) -> str:
    lowered = filename.lower().strip()
    for extension in ALLOWED_EXTENSIONS:
        if lowered.endswith(extension):
            return extension
    raise HTTPException(
        status_code=400,
        detail="Only CSV and XLSX uploads are supported",
    )


async def _read_upload(file: UploadFile) -> tuple[bytes, str]:
    extension = _file_extension(file.filename or "")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Uploaded file exceeds 25MB limit",
        )
    return content, extension


def _load_dataframe(content: bytes, extension: str) -> pd.DataFrame:
    try:
        if extension == ".csv":
            return pd.read_csv(io.BytesIO(content))
        return pd.read_excel(io.BytesIO(content))
    except Exception as exc:  # pragma: no cover
        raise HTTPException(
            status_code=400,
            detail=f"Could not parse uploaded file: {exc}",
        ) from exc


def _json_safe(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _parse_mapping(raw_mapping: str) -> MappingConfig:
    try:
        return MappingConfig.model_validate(json.loads(raw_mapping))
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mapping payload: {exc}",
        ) from exc


def _parse_file_mappings(
    raw_mappings: str,
    files: list[UploadFile],
) -> list[MappingConfig]:
    try:
        payload = json.loads(raw_mappings)
        if not isinstance(payload, list):
            raise ValueError("mappings must be a list")
        if len(payload) != len(files):
            raise ValueError("number of mappings must match number of files")

        result: list[MappingConfig] = []
        for item in payload:
            mapping_payload = item.get("mapping") if isinstance(item, dict) else item
            result.append(MappingConfig.model_validate(mapping_payload))
        return result
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mappings payload: {exc}",
        ) from exc


def _role_to_column(mapping: MappingConfig) -> dict[str, str]:
    result: dict[str, str] = {}
    for column, role in mapping.columns.items():
        if role != "ignore" and role not in result:
            result[role] = column
    return result


def _validate_mapping_columns(df: pd.DataFrame, mapping: MappingConfig) -> None:
    missing = [column for column in mapping.columns if column not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=(
                "Mapping contains columns that do not exist in the uploaded "
                f"file: {missing}"
            ),
        )


def _normalize_dataframe_by_role(
    df: pd.DataFrame,
    mapping: MappingConfig,
    filename: str,
) -> pd.DataFrame:
    data: dict[str, pd.Series] = {}
    for column, role in mapping.columns.items():
        if role == "ignore" or role in data:
            continue
        data[role] = df[column]

    normalized = pd.DataFrame(data, index=df.index)
    normalized["__source_file"] = filename
    normalized["__source_row"] = df.index
    return normalized


def _non_empty_string_series(series: pd.Series) -> pd.Series:
    return series.dropna().astype(str).str.strip().loc[lambda values: values.ne("")]


def _first_valid_pair_mapping(
    df: pd.DataFrame,
    source_col: str,
    target_col: str,
) -> dict[str, str]:
    pairs = df[[source_col, target_col]].dropna()
    if pairs.empty:
        return {}

    pairs[source_col] = pairs[source_col].astype(str).str.strip()
    pairs[target_col] = pairs[target_col].astype(str).str.strip()
    pairs = pairs[pairs[source_col].ne("") & pairs[target_col].ne("")]
    return dict(zip(pairs[source_col], pairs[target_col], strict=False))


def _enrich_product_categories(normalized_frames: list[pd.DataFrame]) -> list[pd.DataFrame]:
    """Join Olist product/category lookup files into sales rows before analytics.

    Supported upload pattern:
    - olist_order_items_dataset.csv: product_id + unit_price/revenue
    - olist_products_dataset.csv: product_id + product_category_name
    - product_category_name_translation.csv: product_category_name + product_category_name_english

    The function is conservative: it only adds/replaces normalized columns used for
    analytics and never mutates raw source columns.
    """

    category_translation: dict[str, str] = {}
    product_category: dict[str, str] = {}

    for frame in normalized_frames:
        if {"category", "category_english"}.issubset(frame.columns):
            category_translation.update(
                _first_valid_pair_mapping(frame, "category", "category_english")
            )

    for frame in normalized_frames:
        if {"product_id", "category"}.issubset(frame.columns):
            categories = frame["category"]
            if category_translation:
                categories = categories.map(category_translation).combine_first(categories)
            if "category_english" in frame.columns:
                categories = frame["category_english"].combine_first(categories)
            product_category.update(
                _first_valid_pair_mapping(
                    pd.DataFrame(
                        {
                            "product_id": frame["product_id"],
                            "category": categories,
                        }
                    ),
                    "product_id",
                    "category",
                )
            )

    if not category_translation and not product_category:
        return normalized_frames

    enriched_frames: list[pd.DataFrame] = []
    for frame in normalized_frames:
        enriched = frame.copy()

        if "category" in enriched.columns and category_translation:
            translated = enriched["category"].map(category_translation)
            enriched["category"] = translated.combine_first(enriched["category"])

        has_revenue_source = any(
            column in enriched.columns
            for column in ["revenue", "unit_price"]
        )
        if (
            has_revenue_source
            and "product_id" in enriched.columns
            and product_category
            and (
                "category" not in enriched.columns
                or _non_empty_string_series(enriched["category"]).empty
            )
        ):
            enriched["category"] = enriched["product_id"].map(product_category)

        enriched_frames.append(enriched)

    return enriched_frames


def _combined_mapping_config(mappings: list[MappingConfig]) -> MappingConfig:
    columns: dict[str, MappingRole] = {}
    include_shipping = False
    quantity_default: float | None = None

    for mapping in mappings:
        include_shipping = (
            include_shipping or mapping.business_rules.include_shipping_in_revenue
        )
        if quantity_default is None:
            quantity_default = mapping.business_rules.quantity_default

        for role in mapping.columns.values():
            if role != "ignore" and role not in columns:
                columns[role] = role

    return MappingConfig(
        columns=columns,
        business_rules=BusinessRules(
            include_shipping_in_revenue=include_shipping,
            quantity_default=quantity_default,
        ),
    )


def _capability(
    available: bool,
    level: str,
    message: str,
    missing_required_roles: list[str] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "available": available,
        "level": level,
        "message": message,
        "missing_required_roles": missing_required_roles or [],
        "warnings": warnings or [],
    }


def _evaluate_capabilities(
    role_cols: dict[str, str],
    mapping: MappingConfig,
) -> dict[str, Any]:
    has_revenue = "revenue" in role_cols or "unit_price" in role_cols
    has_order = "order_id" in role_cols
    has_sales_date = "order_date" in role_cols
    has_product = any(
        role in role_cols
        for role in ["product_id", "product_name", "category", "category_english"]
    )
    has_seller = "seller_id" in role_cols

    has_feedback_text = "feedback_text" in role_cols
    has_sentiment_label = "sentiment_label" in role_cols
    has_rating_score = "rating_score" in role_cols
    has_review_date = "review_date" in role_cols

    sales_warnings: list[str] = []
    if has_revenue and not has_order:
        sales_warnings.append(
            "No order_id mapping; order count falls back to row count."
        )
    if (
        has_revenue
        and "quantity" not in role_cols
        and mapping.business_rules.quantity_default is not None
    ):
        sales_warnings.append(
            "No explicit quantity column; each row can be treated as one item."
        )

    if not has_revenue:
        sales = _capability(
            False,
            "none",
            "Dữ liệu cung cấp chưa đầy đủ để thực hiện phân tích bán hàng.",
            ["revenue or unit_price"],
        )
    elif has_order and has_sales_date and (has_product or has_seller):
        sales = _capability(
            True,
            "full",
            "Có đủ dữ liệu để phân tích bán hàng đầy đủ.",
            warnings=sales_warnings,
        )
    elif has_order:
        sales = _capability(
            True,
            "standard",
            "Có đủ dữ liệu để phân tích bán hàng cơ bản.",
            warnings=sales_warnings,
        )
    else:
        sales = _capability(
            True,
            "basic",
            "Có thể phân tích doanh thu cơ bản.",
            warnings=sales_warnings,
        )

    if has_feedback_text:
        sentiment = _capability(
            True,
            "text_classifier",
            "Có thể phân tích cảm xúc từ nội dung phản hồi.",
        )
    elif has_sentiment_label:
        sentiment = _capability(
            True,
            "label_based",
            "Có thể phân tích cảm xúc từ nhãn có sẵn.",
        )
    elif has_rating_score:
        sentiment = _capability(
            True,
            "rating_proxy",
            "Có thể suy ra cảm xúc từ rating_score theo weak/proxy labels.",
        )
    else:
        sentiment = _capability(
            False,
            "none",
            "Dữ liệu cung cấp chưa đầy đủ để thực hiện phân tích cảm xúc.",
            ["feedback_text or sentiment_label or rating_score"],
        )

    combined_available = sales["available"] and sentiment["available"] and (
        has_order or has_product or has_seller or (has_sales_date and has_review_date)
    )
    if combined_available and has_order:
        combined = _capability(
            True,
            "order",
            "Có thể phân tích tích hợp sales + sentiment theo order_id.",
        )
    elif combined_available and (has_product or has_seller):
        combined = _capability(
            True,
            "segment",
            "Có thể phân tích tích hợp theo product/category/seller.",
        )
    elif combined_available:
        combined = _capability(
            True,
            "time",
            "Có thể phân tích tích hợp theo thời gian.",
        )
    else:
        combined = _capability(
            False,
            "none",
            (
                "Cần đủ dữ liệu bán hàng, cảm xúc và khóa liên kết/date/segment "
                "để phân tích tích hợp."
            ),
            ["sales fields", "sentiment fields", "order_id or product/category/seller/date"],
        )

    return {"sales": sales, "sentiment": sentiment, "combined": combined}


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce")


def _revenue_series(
    df: pd.DataFrame,
    role_cols: dict[str, str],
    mapping: MappingConfig,
) -> pd.Series:
    if "revenue" in role_cols:
        revenue = _numeric(df, role_cols["revenue"])
    else:
        unit = _numeric(df, role_cols["unit_price"])
        if "quantity" in role_cols:
            quantity = _numeric(df, role_cols["quantity"])
        else:
            quantity = pd.Series(
                mapping.business_rules.quantity_default or 1,
                index=df.index,
            )
        revenue = unit * quantity

    if mapping.business_rules.include_shipping_in_revenue and "shipping_fee" in role_cols:
        revenue = revenue + _numeric(df, role_cols["shipping_fee"]).fillna(0)
    return revenue


def _sales_analysis(
    df: pd.DataFrame,
    role_cols: dict[str, str],
    mapping: MappingConfig,
) -> dict[str, Any]:
    revenue = _revenue_series(df, role_cols, mapping)
    valid_revenue = revenue.dropna()
    revenue_formula = (
        "sum(revenue)"
        if "revenue" in role_cols
        else "sum(unit_price * quantity_or_default)"
    )

    kpis: list[dict[str, Any]] = [
        {
            "key": "total_revenue",
            "label": "Tổng doanh thu",
            "value": round(float(valid_revenue.sum()), 2),
            "unit": "detected_currency",
            "formula": revenue_formula,
            "source_columns": [role_cols.get("revenue") or role_cols["unit_price"]]
            + ([role_cols["quantity"]] if "quantity" in role_cols else []),
            "row_count": int(valid_revenue.count()),
        }
    ]

    if "shipping_fee" in role_cols:
        shipping = _numeric(df, role_cols["shipping_fee"])
        kpis.append(
            {
                "key": "total_shipping_fee",
                "label": "Tổng phí vận chuyển",
                "value": round(float(shipping.dropna().sum()), 2),
                "unit": "detected_currency",
                "formula": f"sum({role_cols['shipping_fee']})",
                "source_columns": [role_cols["shipping_fee"]],
                "row_count": int(shipping.notna().sum()),
            }
        )

    if "order_id" in role_cols:
        order_count = int(df[role_cols["order_id"]].nunique(dropna=True))
        formula = f"nunique({role_cols['order_id']})"
    else:
        order_count = int(len(df))
        formula = "count(rows)"

    kpis.append(
        {
            "key": "order_count",
            "label": "Số đơn/bản ghi",
            "value": order_count,
            "unit": "orders_or_records",
            "formula": formula,
            "source_columns": [role_cols["order_id"]] if "order_id" in role_cols else [],
            "row_count": int(len(df)),
        }
    )

    if order_count:
        kpis.append(
            {
                "key": "average_order_value",
                "label": "Giá trị trung bình",
                "value": round(float(valid_revenue.sum()) / order_count, 2),
                "unit": "detected_currency",
                "formula": "total_revenue / order_count",
                "source_columns": [],
                "row_count": int(len(df)),
            }
        )

    by_period: list[dict[str, Any]] = []
    if "order_date" in role_cols:
        date = pd.to_datetime(df[role_cols["order_date"]], errors="coerce")
        temp = pd.DataFrame({"date": date, "revenue": revenue}).dropna()
        if not temp.empty:
            grouped = temp.groupby(temp["date"].dt.to_period("M"))["revenue"].sum()
            by_period = [
                {"period": str(period), "revenue": round(float(value), 2)}
                for period, value in grouped.items()
            ]

    def top_by(role_names: list[str]) -> list[dict[str, Any]]:
        column = next((role_cols[role] for role in role_names if role in role_cols), None)
        if not column:
            return []

        temp = pd.DataFrame({"name": df[column], "revenue": revenue}).dropna()
        return [
            {"name": str(row["name"]), "revenue": round(float(row["revenue"]), 2)}
            for _, row in (
                temp.groupby("name", as_index=False)["revenue"]
                .sum()
                .sort_values("revenue", ascending=False)
                .head(10)
                .iterrows()
            )
        ]

    anomalies: list[dict[str, Any]] = []
    q1, q3 = revenue.quantile(0.25), revenue.quantile(0.75)
    iqr = q3 - q1
    if pd.notna(iqr) and iqr > 0:
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        flagged = df[(revenue < lower) | (revenue > upper)].head(20)
        for index in flagged.index:
            anomalies.append(
                {
                    "row_index": int(index),
                    "value": _json_safe(revenue.loc[index]),
                    "method": "IQR",
                    "note": "Statistical flag only; not a business cause.",
                }
            )

    return {
        "available": True,
        "kpis": kpis,
        "charts": {"revenue_by_period": by_period},
        "top_products": top_by(["product_name", "product_id", "category"]),
        "top_categories": top_by(["category", "category_english"]),
        "top_sellers": top_by(["seller_id"]),
        "anomalies": anomalies,
    }


def _label_from_rating(value: Any) -> str | None:
    rating = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(rating):
        return None
    if rating <= 2:
        return "negative"
    if rating == 3:
        return "neutral"
    return "positive"


def _sentiment_analysis(
    df: pd.DataFrame,
    role_cols: dict[str, str],
) -> dict[str, Any]:
    source = "none"
    labels: list[str] = []
    confidences: list[float] = []
    needs_attention_indices: list[int] = []

    if "sentiment_label" in role_cols:
        source = "sentiment_label"
        labels = (
            df[role_cols["sentiment_label"]]
            .dropna()
            .astype(str)
            .str.lower()
            .tolist()
        )
    elif "rating_score" in role_cols:
        source = "rating_proxy"
        derived = df[role_cols["rating_score"]].map(_label_from_rating)
        labels = derived.dropna().astype(str).tolist()
        needs_attention_indices = (
            derived[derived.eq("negative")].head(20).index.tolist()
        )
    elif "feedback_text" in role_cols:
        source = "local_text_classifier"
        title = (
            df[role_cols["feedback_title"]].fillna("").astype(str)
            if "feedback_title" in role_cols
            else ""
        )
        text = df[role_cols["feedback_text"]].fillna("").astype(str)
        combined = (title + ". " + text) if "feedback_title" in role_cols else text

        for index, value in combined[combined.str.strip().ne("")].head(500).items():
            prediction = predict_one(str(value), allow_llm_fallback=True)
            labels.append(prediction["prediction"])
            confidences.append(float(prediction["confidence"]))
            if prediction["prediction"] == "negative":
                needs_attention_indices.append(int(index))

    counts = Counter(labels)
    distribution = [
        {"label": label, "count": int(count)}
        for label, count in counts.items()
    ]
    feedback_rows = [
        {str(col): _json_safe(value) for col, value in row.items()}
        for _, row in df.loc[needs_attention_indices[:20]].iterrows()
    ]

    return {
        "available": True,
        "source": source,
        "distribution": distribution,
        "feedback_needs_attention": feedback_rows,
        "confidence_summary": {
            "count": len(confidences),
            "average_confidence": (
                round(float(np.mean(confidences)), 4) if confidences else None
            ),
            "low_confidence_count": int(sum(score < 0.72 for score in confidences)),
        },
    }


def _kpi_value(sales: dict[str, Any], key: str) -> float | int | None:
    for kpi in sales.get("kpis", []):
        if kpi.get("key") == key:
            return kpi.get("value")
    return None


def _sentiment_series_for_rows(
    df: pd.DataFrame,
    role_cols: dict[str, str],
) -> pd.Series:
    if "sentiment_label" in role_cols:
        labels = df[role_cols["sentiment_label"]].astype("string").str.lower().str.strip()
        return labels.where(labels.isin(["negative", "neutral", "positive"]))

    if "rating_score" in role_cols:
        return df[role_cols["rating_score"]].map(_label_from_rating)

    if "feedback_text" not in role_cols:
        return pd.Series(index=df.index, dtype="object")

    title = (
        df[role_cols["feedback_title"]].fillna("").astype(str)
        if "feedback_title" in role_cols
        else ""
    )
    text = df[role_cols["feedback_text"]].fillna("").astype(str)
    combined = (title + ". " + text) if "feedback_title" in role_cols else text
    labels = pd.Series(index=df.index, dtype="object")

    for index, value in combined[combined.str.strip().ne("")].head(500).items():
        labels.loc[index] = predict_one(str(value), allow_llm_fallback=True)["prediction"]

    return labels


def _make_insight(
    insight_type: str,
    title: str,
    message: str,
    severity: str = "info",
    evidence: dict[str, Any] | None = None,
    recommendation: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "type": insight_type,
        "title": title,
        "message": message,
        "severity": severity,
    }
    if evidence:
        result["evidence"] = evidence
    if recommendation:
        result["recommendation"] = recommendation
    return result


def _combined_segments(
    df: pd.DataFrame,
    role_cols: dict[str, str],
    mapping: MappingConfig,
    sentiment_labels: pd.Series,
    total_revenue: float,
) -> list[dict[str, Any]]:
    segment_roles = [
        ("category", "category"),
        ("category_english", "category"),
        ("product_name", "product"),
        ("product_id", "product"),
        ("seller_id", "seller"),
        ("region", "region"),
    ]
    segment_role = next((item for item in segment_roles if item[0] in role_cols), None)
    if not segment_role or total_revenue <= 0:
        return []

    source_role, segment_type = segment_role
    revenue = _revenue_series(df, role_cols, mapping)
    temp = pd.DataFrame(
        {
            "segment": df[role_cols[source_role]].astype("string").str.strip(),
            "revenue": revenue,
            "sentiment": sentiment_labels,
        }
    ).dropna(subset=["segment"])
    temp = temp[temp["segment"].ne("")]
    if temp.empty:
        return []

    grouped = temp.groupby("segment", dropna=True)
    segments: list[dict[str, Any]] = []
    for name, group in grouped:
        revenue_sum = float(group["revenue"].dropna().sum())
        valid_sentiment = group["sentiment"].dropna()
        sentiment_total = int(valid_sentiment.count())
        negative_count = int(valid_sentiment.eq("negative").sum())
        negative_rate = negative_count / sentiment_total if sentiment_total else None
        revenue_share = revenue_sum / total_revenue if total_revenue else 0

        segments.append(
            {
                "segment_type": segment_type,
                "name": str(name),
                "revenue": round(revenue_sum, 2),
                "revenue_share": round(revenue_share, 4),
                "sentiment_total": sentiment_total,
                "negative_count": negative_count,
                "negative_rate": round(negative_rate, 4) if negative_rate is not None else None,
                "risk_score": round(revenue_share * (negative_rate or 0), 4),
            }
        )

    return sorted(
        segments,
        key=lambda item: (item["risk_score"], item["revenue"]),
        reverse=True,
    )[:10]


def _combined_analysis(
    df: pd.DataFrame,
    role_cols: dict[str, str],
    mapping: MappingConfig,
    sales: dict[str, Any],
    sentiment: dict[str, Any],
) -> dict[str, Any]:
    insights: list[dict[str, Any]] = []
    if not sales.get("available") or not sentiment.get("available"):
        return {"available": False, "insights": [], "segments": []}

    total_revenue = float(_kpi_value(sales, "total_revenue") or 0)
    order_count = int(_kpi_value(sales, "order_count") or len(df))
    average_order_value = float(_kpi_value(sales, "average_order_value") or 0)
    distribution = sentiment.get("distribution", [])
    sentiment_total = int(sum(item["count"] for item in distribution))
    negative = int(
        next((item["count"] for item in distribution if item["label"] == "negative"), 0)
    )
    neutral = int(
        next((item["count"] for item in distribution if item["label"] == "neutral"), 0)
    )
    positive = int(
        next((item["count"] for item in distribution if item["label"] == "positive"), 0)
    )
    negative_rate = negative / sentiment_total if sentiment_total else 0

    insights.append(
        _make_insight(
            "executive_summary",
            "Tổng quan hiệu quả",
            (
                f"Doanh thu đạt {total_revenue:,.2f} trên {order_count:,} đơn/bản ghi; "
                f"giá trị trung bình {average_order_value:,.2f}."
            ),
            "success" if total_revenue > 0 else "warning",
            {
                "total_revenue": round(total_revenue, 2),
                "order_count": order_count,
                "average_order_value": round(average_order_value, 2),
            },
        )
    )

    if sentiment_total:
        severity = "critical" if negative_rate >= 0.25 else "warning" if negative_rate >= 0.1 else "success"
        insights.append(
            _make_insight(
                "sentiment_risk",
                "Rủi ro cảm xúc khách hàng",
                (
                    f"Có {negative:,}/{sentiment_total:,} phản hồi tiêu cực "
                    f"({negative_rate:.1%}); positive {positive:,}, neutral {neutral:,}."
                ),
                severity,
                {
                    "negative_count": negative,
                    "neutral_count": neutral,
                    "positive_count": positive,
                    "negative_rate": round(negative_rate, 4),
                    "sentiment_source": sentiment.get("source"),
                },
                "Ưu tiên đọc nhóm feedback tiêu cực/cần chú ý để tìm vấn đề lặp lại."
                if negative
                else "Duy trì theo dõi sentiment khi có thêm dữ liệu mới.",
            )
        )

    confidence = sentiment.get("confidence_summary") or {}
    if confidence.get("count"):
        low_confidence_count = int(confidence.get("low_confidence_count") or 0)
        insights.append(
            _make_insight(
                "model_confidence",
                "Độ tin cậy phân loại cảm xúc",
                (
                    f"Classifier xử lý {confidence['count']:,} phản hồi với confidence "
                    f"trung bình {confidence.get('average_confidence')}; "
                    f"{low_confidence_count:,} mẫu dưới ngưỡng 0.72."
                ),
                "warning" if low_confidence_count else "info",
                confidence,
                "Đưa các mẫu confidence thấp vào hàng đợi review trước khi fine-tune offline."
                if low_confidence_count
                else None,
            )
        )
    elif sentiment.get("source") == "rating_proxy":
        insights.append(
            _make_insight(
                "weak_label_notice",
                "Sentiment suy ra từ rating",
                "Cảm xúc được suy ra theo proxy: 1–2 sao negative, 3 sao neutral, 4–5 sao positive.",
                "info",
                {"label_policy": "1-2=negative, 3=neutral, 4-5=positive"},
                "Nên bổ sung feedback_text nếu cần phân tích nguyên nhân chi tiết hơn.",
            )
        )

    periods = sales.get("charts", {}).get("revenue_by_period") or []
    if periods:
        best = max(periods, key=lambda item: item["revenue"])
        weakest = min(periods, key=lambda item: item["revenue"])
        insights.append(
            _make_insight(
                "revenue_trend",
                "Xu hướng doanh thu theo thời gian",
                (
                    f"Kỳ cao nhất là {best['period']} với {best['revenue']:,.2f}; "
                    f"kỳ thấp nhất là {weakest['period']} với {weakest['revenue']:,.2f}."
                ),
                "info",
                {"best_period": best, "weakest_period": weakest, "period_count": len(periods)},
            )
        )
        if len(periods) >= 2 and periods[0]["revenue"]:
            change = (periods[-1]["revenue"] - periods[0]["revenue"]) / periods[0]["revenue"]
            insights.append(
                _make_insight(
                    "period_change",
                    "Thay đổi từ kỳ đầu đến kỳ cuối",
                    f"Doanh thu kỳ cuối thay đổi {change:.1%} so với kỳ đầu.",
                    "success" if change >= 0 else "warning",
                    {
                        "first_period": periods[0],
                        "last_period": periods[-1],
                        "change_rate": round(change, 4),
                    },
                    "Kiểm tra nguyên nhân sụt giảm theo category/seller trong cùng giai đoạn."
                    if change < -0.1
                    else None,
                )
            )

    for insight_type, title, items in [
        ("top_category", "Danh mục đóng góp lớn", sales.get("top_categories", [])),
        ("top_product", "Sản phẩm/nhóm sản phẩm nổi bật", sales.get("top_products", [])),
        ("top_seller", "Seller đóng góp lớn", sales.get("top_sellers", [])),
    ]:
        if items and total_revenue > 0:
            top = items[0]
            share = float(top["revenue"]) / total_revenue
            insights.append(
                _make_insight(
                    insight_type,
                    title,
                    f"{top['name']} dẫn đầu với doanh thu {top['revenue']:,.2f}, chiếm {share:.1%} tổng doanh thu.",
                    "warning" if share >= 0.3 else "info",
                    {"name": top["name"], "revenue": top["revenue"], "revenue_share": round(share, 4)},
                    "Theo dõi rủi ro phụ thuộc doanh thu vào một nhóm quá lớn."
                    if share >= 0.3
                    else None,
                )
            )

    anomaly_count = len(sales.get("anomalies", []))
    if anomaly_count:
        insights.append(
            _make_insight(
                "revenue_anomaly",
                "Bất thường doanh thu",
                f"Phát hiện {anomaly_count:,} dòng doanh thu bị flag bởi IQR.",
                "warning",
                {"anomaly_count": anomaly_count, "method": "IQR"},
                "Rà soát các dòng bất thường; đây là cờ thống kê, chưa phải kết luận nguyên nhân kinh doanh.",
            )
        )

    sentiment_labels = _sentiment_series_for_rows(df, role_cols)
    segments = _combined_segments(df, role_cols, mapping, sentiment_labels, total_revenue)
    if segments:
        riskiest = segments[0]
        if riskiest.get("negative_rate") is not None and riskiest.get("negative_count", 0) > 0:
            insights.append(
                _make_insight(
                    "segment_risk",
                    "Phân khúc cần ưu tiên",
                    (
                        f"{riskiest['name']} vừa đóng góp {riskiest['revenue_share']:.1%} doanh thu "
                        f"vừa có negative rate {riskiest['negative_rate']:.1%}."
                    ),
                    "critical" if riskiest["negative_rate"] >= 0.25 else "warning",
                    riskiest,
                    "Ưu tiên điều tra chất lượng sản phẩm, fulfillment hoặc seller liên quan đến phân khúc này.",
                )
            )

    if not periods:
        insights.append(
            _make_insight(
                "data_depth_recommendation",
                "Thiếu chiều thời gian",
                "Chưa có order_date nên hệ thống chưa phân tích được xu hướng doanh thu theo kỳ.",
                "info",
                {"missing_role": "order_date"},
                "Bổ sung mapping order_date để có trend, seasonality và cảnh báo sụt giảm.",
            )
        )

    return {"available": True, "insights": insights, "segments": segments}


@router.post("/analyze")
async def analyze_dataset(
    files: Annotated[list[UploadFile], File(...)],
    mappings: Annotated[str, Form(...)],
) -> dict[str, Any]:
    global _last_analysis_result

    if not files:
        raise HTTPException(
            status_code=400,
            detail="At least one CSV/XLSX file is required",
        )

    mapping_configs = _parse_file_mappings(mappings, files)
    normalized_frames: list[pd.DataFrame] = []
    file_summaries: list[dict[str, Any]] = []

    for file, mapping_config in zip(files, mapping_configs, strict=True):
        content, extension = await _read_upload(file)
        df = _load_dataframe(content, extension)
        _validate_mapping_columns(df, mapping_config)
        normalized_frames.append(
            _normalize_dataframe_by_role(
                df,
                mapping_config,
                file.filename or "",
            )
        )
        file_summaries.append(
            {
                "name": file.filename,
                "sha256": hashlib.sha256(content).hexdigest(),
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
            }
        )

    normalized_frames = _enrich_product_categories(normalized_frames)
    df = pd.concat(normalized_frames, ignore_index=True, sort=False)
    combined_mapping = _combined_mapping_config(mapping_configs)
    role_cols = _role_to_column(combined_mapping)
    capabilities = _evaluate_capabilities(role_cols, combined_mapping)

    empty_sales = {
        "available": False,
        "kpis": [],
        "charts": {},
        "top_products": [],
        "top_categories": [],
        "top_sellers": [],
        "anomalies": [],
    }
    empty_sentiment = {
        "available": False,
        "distribution": [],
        "feedback_needs_attention": [],
        "confidence_summary": None,
    }
    empty_combined = {
        "available": False,
        "insights": [],
        "segments": [],
    }

    sales = (
        _sales_analysis(df, role_cols, combined_mapping)
        if capabilities["sales"]["available"]
        else empty_sales
    )
    sentiment = (
        _sentiment_analysis(df, role_cols)
        if capabilities["sentiment"]["available"]
        else empty_sentiment
    )
    combined = (
        _combined_analysis(df, role_cols, combined_mapping, sales, sentiment)
        if capabilities["combined"]["available"]
        else empty_combined
    )

    data_limitations = [
        cap["message"]
        for cap in capabilities.values()
        if not cap["available"]
    ]

    result = {
        "mode": "ANALYZE",
        "llm_calls": 0,
        "file": file_summaries[0] if len(file_summaries) == 1 else None,
        "files": file_summaries,
        "mapping": {
            "confirmed": True,
            "columns": combined_mapping.columns,
        },
        "mappings": [
            {
                "fileName": file.filename,
                "confirmed": True,
                "columns": mapping_config.columns,
            }
            for file, mapping_config in zip(files, mapping_configs, strict=True)
        ],
        "capabilities": capabilities,
        "sales": sales,
        "sentiment": sentiment,
        "combined": combined,
        "data_limitations": data_limitations,
    }
    _last_analysis_result = result
    return result


@router.get("/overview")
async def analysis_overview() -> dict[str, Any]:
    if _last_analysis_result is not None:
        return _last_analysis_result

    return {
        "mode": "ANALYZE",
        "llm_calls": 0,
        "message": (
            "Upload a CSV/XLSX file and confirm column mapping to run unified "
            "analysis."
        ),
        "capabilities": {
            "sales": _capability(
                False,
                "none",
                "Chưa có dữ liệu phân tích bán hàng.",
            ),
            "sentiment": _capability(
                False,
                "none",
                "Chưa có dữ liệu phân tích cảm xúc.",
            ),
            "combined": _capability(
                False,
                "none",
                "Chưa có dữ liệu phân tích tích hợp.",
            ),
        },
        "sales": {
            "available": False,
            "kpis": [],
            "charts": {},
            "top_products": [],
            "top_categories": [],
            "top_sellers": [],
            "anomalies": [],
        },
        "sentiment": {
            "available": False,
            "distribution": [],
            "feedback_needs_attention": [],
            "confidence_summary": None,
        },
        "combined": {
            "available": False,
            "insights": [],
            "segments": [],
        },
        "data_limitations": [],
    }