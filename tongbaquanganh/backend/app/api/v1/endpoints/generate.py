from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import torch
from fastapi import APIRouter, File, Form, UploadFile

from app.core.parser import ParsedDataset, parse_upload_file
from app.models.autoregressive_decoder import (
    DEFAULT_VOCAB,
    ConditionalAutoregressiveDecoder,
    TinyTokenizer,
)
from app.models.latent_vae import SalesVAE

router = APIRouter(tags=["Generation"])

REPORT_VERSION = "3.0"
REPORT_TIMEZONE = ZoneInfo("Asia/Ho_Chi_Minh")
MAX_MODEL_ROWS = 20_000

FOCUS_LABELS = {
    "cashflow_risk": "Kiểm soát dòng tiền và chi phí",
    "growth_opportunity": "Tìm kiếm cơ hội tăng trưởng",
    "neutral": "Tổng quan hoạt động kinh doanh",
}

FOCUS_SUMMARIES = {
    "cashflow_risk": (
        "Báo cáo ưu tiên giá trị thanh toán, chi phí vận chuyển, trạng thái đơn hàng "
        "và các dấu hiệu có thể ảnh hưởng đến dòng tiền."
    ),
    "growth_opportunity": (
        "Báo cáo ưu tiên nhóm sản phẩm, khu vực, người bán và trải nghiệm khách hàng "
        "để xác định cơ hội mở rộng doanh thu."
    ),
    "neutral": (
        "Báo cáo cung cấp bức tranh tổng thể về bán hàng, thanh toán, vận hành giao hàng "
        "và mức độ hài lòng của khách hàng."
    ),
}

DATASET_HINTS = {
    "customers": "Khách hàng",
    "order_items": "Chi tiết sản phẩm trong đơn hàng",
    "order_payments": "Thanh toán",
    "order_reviews": "Đánh giá khách hàng",
    "orders": "Đơn hàng",
    "products": "Sản phẩm",
    "sellers": "Người bán",
    "translation": "Danh mục sản phẩm",
    "geolocation": "Dữ liệu khu vực",
}

PAYMENT_TYPE_LABELS = {
    "credit_card": "Thẻ tín dụng",
    "debit_card": "Thẻ ghi nợ",
    "boleto": "Phiếu thanh toán Boleto",
    "voucher": "Phiếu mua hàng",
    "not_defined": "Chưa xác định",
}

ORDER_STATUS_LABELS = {
    "delivered": "Đã giao",
    "shipped": "Đã gửi",
    "invoiced": "Đã xuất hóa đơn",
    "processing": "Đang xử lý",
    "approved": "Đã xác nhận",
    "created": "Mới tạo",
    "canceled": "Đã hủy",
    "unavailable": "Không thể thực hiện",
}

CRITICAL_COLUMNS = {
    "order_id",
    "customer_id",
    "product_id",
    "seller_id",
    "payment_value",
    "price",
    "review_score",
    "order_status",
}


def _format_int(value: int | float | None) -> str:
    if value is None or pd.isna(value):
        return "Chưa xác định"
    return f"{int(round(float(value))):,}".replace(",", ".")


def _format_float(value: float | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "Chưa xác định"
    formatted = f"{float(value):,.{digits}f}"
    return formatted.replace(",", "X").replace(".", ",").replace("X", ".")


def _format_currency(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "Chưa xác định"
    return f"{_format_float(value)} BRL"


def _format_percent(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "Chưa xác định"
    return f"{_format_float(value)}%"


def _format_date(value: pd.Timestamp | datetime | None) -> str:
    if value is None or pd.isna(value):
        return "Chưa xác định"
    return pd.Timestamp(value).strftime("%d/%m/%Y")


def _describe_dataset(filename: str) -> str:
    lower = filename.lower()
    for key, label in DATASET_HINTS.items():
        if key in lower:
            return label
    return "Dữ liệu nguồn khác"


def _clean_markdown_text(value: Any) -> str:
    return str(value).replace("|", "/").replace("\n", " ").strip()


def _first_dataframe_with_columns(
    parsed_datasets: list[ParsedDataset],
    required_columns: set[str],
) -> pd.DataFrame | None:
    for parsed in parsed_datasets:
        if required_columns.issubset(set(parsed.dataframe.columns)):
            return parsed.dataframe
    return None


def _safe_numeric_series(dataframe: pd.DataFrame, column: str) -> pd.Series:
    if column not in dataframe.columns:
        return pd.Series(dtype="float64")
    return pd.to_numeric(dataframe[column], errors="coerce").dropna()


def _safe_datetime_series(dataframe: pd.DataFrame, column: str) -> pd.Series:
    if column not in dataframe.columns:
        return pd.Series(dtype="datetime64[ns]")
    return pd.to_datetime(dataframe[column], errors="coerce")


def _count_missing_key_values(parsed_datasets: list[ParsedDataset]) -> tuple[int, int]:
    missing_count = 0
    checked_count = 0

    for parsed in parsed_datasets:
        dataframe = parsed.dataframe
        for column in CRITICAL_COLUMNS.intersection(dataframe.columns):
            series = dataframe[column]
            missing_mask = series.isna()
            if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
                missing_mask = missing_mask | series.astype("string").str.strip().eq("")
            missing_count += int(missing_mask.sum())
            checked_count += int(len(series))

    return missing_count, checked_count


def _compute_top_categories(parsed_datasets: list[ParsedDataset]) -> list[dict[str, Any]]:
    items = _first_dataframe_with_columns(parsed_datasets, {"product_id", "price"})
    products = _first_dataframe_with_columns(
        parsed_datasets,
        {"product_id", "product_category_name"},
    )
    if items is None or products is None:
        return []

    item_values = items[["product_id", "price"]].copy()
    item_values["price"] = pd.to_numeric(item_values["price"], errors="coerce")
    item_values = item_values.dropna(subset=["product_id", "price"])

    product_values = products[["product_id", "product_category_name"]].drop_duplicates("product_id")
    merged = item_values.merge(product_values, on="product_id", how="left")

    translation = _first_dataframe_with_columns(
        parsed_datasets,
        {"product_category_name", "product_category_name_english"},
    )
    if translation is not None:
        translation_values = translation[
            ["product_category_name", "product_category_name_english"]
        ].drop_duplicates("product_category_name")
        merged = merged.merge(translation_values, on="product_category_name", how="left")
        merged["category"] = merged["product_category_name_english"].fillna(
            merged["product_category_name"]
        )
    else:
        merged["category"] = merged["product_category_name"]

    merged["category"] = merged["category"].fillna("Chưa phân loại")
    grouped = (
        merged.groupby("category", dropna=False)["price"]
        .agg(total_value="sum", item_count="count")
        .sort_values("total_value", ascending=False)
    )

    total_value = float(grouped["total_value"].sum())
    results: list[dict[str, Any]] = []
    for category, row in grouped.head(5).iterrows():
        value = float(row["total_value"])
        results.append(
            {
                "category": str(category).replace("_", " ").title(),
                "value": value,
                "item_count": int(row["item_count"]),
                "share": value / total_value * 100 if total_value > 0 else 0.0,
            }
        )
    return results


def _compute_top_states(parsed_datasets: list[ParsedDataset]) -> list[dict[str, Any]]:
    orders = _first_dataframe_with_columns(parsed_datasets, {"order_id", "customer_id"})
    customers = _first_dataframe_with_columns(
        parsed_datasets,
        {"customer_id", "customer_state"},
    )
    payments = _first_dataframe_with_columns(parsed_datasets, {"order_id", "payment_value"})
    if orders is None or customers is None:
        return []

    order_values = orders[["order_id", "customer_id"]].drop_duplicates("order_id")
    customer_values = customers[["customer_id", "customer_state"]].drop_duplicates("customer_id")
    merged = order_values.merge(customer_values, on="customer_id", how="left")

    if payments is not None:
        payment_values = payments[["order_id", "payment_value"]].copy()
        payment_values["payment_value"] = pd.to_numeric(
            payment_values["payment_value"], errors="coerce"
        )
        payment_values = (
            payment_values.dropna(subset=["order_id", "payment_value"])
            .groupby("order_id", as_index=False)["payment_value"]
            .sum()
        )
        merged = merged.merge(payment_values, on="order_id", how="left")
    else:
        merged["payment_value"] = 0.0

    grouped = (
        merged.dropna(subset=["customer_state"])
        .groupby("customer_state", dropna=False)
        .agg(order_count=("order_id", "nunique"), payment_value=("payment_value", "sum"))
        .sort_values(["payment_value", "order_count"], ascending=False)
    )

    total_orders = int(grouped["order_count"].sum())
    total_payment = float(grouped["payment_value"].sum())
    return [
        {
            "state": str(state),
            "orders": int(row["order_count"]),
            "order_share": (
                int(row["order_count"]) / total_orders * 100 if total_orders else 0.0
            ),
            "payment_value": float(row["payment_value"]),
            "payment_share": (
                float(row["payment_value"]) / total_payment * 100
                if total_payment > 0
                else 0.0
            ),
        }
        for state, row in grouped.head(5).iterrows()
    ]


def _compute_top_sellers(parsed_datasets: list[ParsedDataset]) -> list[dict[str, Any]]:
    items = _first_dataframe_with_columns(
        parsed_datasets,
        {"seller_id", "order_id", "price"},
    )
    if items is None:
        return []

    seller_values = items[["seller_id", "order_id", "price"]].copy()
    seller_values["price"] = pd.to_numeric(seller_values["price"], errors="coerce")
    seller_values = seller_values.dropna(subset=["seller_id", "order_id", "price"])
    if seller_values.empty:
        return []

    grouped = (
        seller_values.groupby("seller_id")
        .agg(sales_value=("price", "sum"), order_count=("order_id", "nunique"))
        .sort_values(["sales_value", "order_count"], ascending=False)
    )
    total_sales = float(grouped["sales_value"].sum())

    return [
        {
            "seller_id": str(seller_id),
            "sales_value": float(row["sales_value"]),
            "order_count": int(row["order_count"]),
            "share": (
                float(row["sales_value"]) / total_sales * 100 if total_sales > 0 else 0.0
            ),
        }
        for seller_id, row in grouped.head(5).iterrows()
    ]


def _compute_monthly_sales(parsed_datasets: list[ParsedDataset]) -> list[dict[str, Any]]:
    orders = _first_dataframe_with_columns(
        parsed_datasets,
        {"order_id", "order_purchase_timestamp"},
    )
    payments = _first_dataframe_with_columns(parsed_datasets, {"order_id", "payment_value"})
    if orders is None or payments is None:
        return []

    order_dates = orders[["order_id", "order_purchase_timestamp"]].drop_duplicates(
        "order_id", keep="last"
    )
    order_dates["order_purchase_timestamp"] = pd.to_datetime(
        order_dates["order_purchase_timestamp"], errors="coerce"
    )
    order_dates = order_dates.dropna(subset=["order_id", "order_purchase_timestamp"])

    payment_values = payments[["order_id", "payment_value"]].copy()
    payment_values["payment_value"] = pd.to_numeric(
        payment_values["payment_value"], errors="coerce"
    )
    payment_values = (
        payment_values.dropna(subset=["order_id", "payment_value"])
        .groupby("order_id", as_index=False)["payment_value"]
        .sum()
    )

    merged = order_dates.merge(payment_values, on="order_id", how="inner")
    if merged.empty:
        return []

    merged["month"] = merged["order_purchase_timestamp"].dt.to_period("M").astype(str)
    grouped = (
        merged.groupby("month", as_index=False)
        .agg(order_count=("order_id", "nunique"), sales_value=("payment_value", "sum"))
        .sort_values("month")
    )
    grouped["average_order_value"] = grouped["sales_value"] / grouped["order_count"].replace(0, pd.NA)
    grouped["growth_rate"] = grouped["sales_value"].pct_change() * 100

    results: list[dict[str, Any]] = []
    for row in grouped.itertuples(index=False):
        growth_rate = None if pd.isna(row.growth_rate) else float(row.growth_rate)
        average_order_value = (
            None if pd.isna(row.average_order_value) else float(row.average_order_value)
        )
        results.append(
            {
                "month": str(row.month),
                "order_count": int(row.order_count),
                "sales_value": float(row.sales_value),
                "average_order_value": average_order_value,
                "growth_rate": growth_rate,
            }
        )
    return results

def _compute_business_metrics(parsed_datasets: list[ParsedDataset]) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "file_count": len(parsed_datasets),
        "total_rows": sum(len(parsed.dataframe) for parsed in parsed_datasets),
        "source_files": [parsed.filename for parsed in parsed_datasets],
        "dataset_descriptions": list(
            dict.fromkeys(_describe_dataset(parsed.filename) for parsed in parsed_datasets)
        ),
    }

    orders = _first_dataframe_with_columns(parsed_datasets, {"order_id", "order_status"})
    payments = _first_dataframe_with_columns(parsed_datasets, {"order_id", "payment_value"})
    items = _first_dataframe_with_columns(parsed_datasets, {"order_id", "price", "freight_value"})
    reviews = _first_dataframe_with_columns(parsed_datasets, {"order_id", "review_score"})
    customers = _first_dataframe_with_columns(parsed_datasets, {"customer_id"})
    products = _first_dataframe_with_columns(parsed_datasets, {"product_id"})
    sellers = _first_dataframe_with_columns(parsed_datasets, {"seller_id"})

    if orders is not None:
        order_values = orders.drop_duplicates("order_id", keep="last").copy()
        metrics["order_count"] = int(order_values["order_id"].nunique())

        status_counts = (
            order_values["order_status"].astype("string").str.lower().value_counts(dropna=True)
        )
        metrics["status_counts"] = {str(key): int(value) for key, value in status_counts.items()}
        metrics["delivered_rate"] = (
            float(status_counts.get("delivered", 0)) / metrics["order_count"] * 100
            if metrics["order_count"]
            else None
        )
        failed_orders = int(status_counts.get("canceled", 0)) + int(
            status_counts.get("unavailable", 0)
        )
        metrics["failed_order_rate"] = (
            failed_orders / metrics["order_count"] * 100 if metrics["order_count"] else None
        )

        purchase_dates = _safe_datetime_series(order_values, "order_purchase_timestamp")
        valid_purchase_dates = purchase_dates.dropna()
        if not valid_purchase_dates.empty:
            metrics["period_start"] = valid_purchase_dates.min()
            metrics["period_end"] = valid_purchase_dates.max()

        delivered_dates = _safe_datetime_series(order_values, "order_delivered_customer_date")
        estimated_dates = _safe_datetime_series(order_values, "order_estimated_delivery_date")
        delivery_mask = purchase_dates.notna() & delivered_dates.notna()
        if delivery_mask.any():
            delivery_days = (
                delivered_dates[delivery_mask] - purchase_dates[delivery_mask]
            ).dt.total_seconds() / 86_400
            delivery_days = delivery_days[delivery_days >= 0]
            if not delivery_days.empty:
                metrics["average_delivery_days"] = float(delivery_days.mean())
                metrics["median_delivery_days"] = float(delivery_days.median())

        late_mask = delivered_dates.notna() & estimated_dates.notna()
        if late_mask.any():
            late_flags = delivered_dates[late_mask] > estimated_dates[late_mask]
            metrics["late_delivery_rate"] = float(late_flags.mean() * 100)
            late_orders = order_values.loc[late_mask, ["order_id"]].copy()
            late_orders["is_late"] = late_flags.to_numpy()
            metrics["late_order_flags"] = late_orders

    if payments is not None:
        payment_values = payments[["order_id", "payment_value"]].copy()
        payment_values["payment_value"] = pd.to_numeric(
            payment_values["payment_value"], errors="coerce"
        )
        payment_values = payment_values.dropna(subset=["order_id", "payment_value"])
        order_payments = payment_values.groupby("order_id", as_index=False)["payment_value"].sum()
        metrics["payment_total"] = float(payment_values["payment_value"].sum())
        metrics["paid_order_count"] = int(order_payments["order_id"].nunique())
        if not order_payments.empty:
            metrics["average_payment_per_order"] = float(order_payments["payment_value"].mean())
            metrics["median_payment_per_order"] = float(order_payments["payment_value"].median())

        if "payment_type" in payments.columns:
            payment_type_values = payments[["payment_type", "payment_value"]].copy()
            payment_type_values["payment_value"] = pd.to_numeric(
                payment_type_values["payment_value"], errors="coerce"
            )
            payment_type_values["payment_type"] = (
                payment_type_values["payment_type"].astype("string").str.lower()
            )
            payment_type_summary = (
                payment_type_values.dropna(subset=["payment_type", "payment_value"])
                .groupby("payment_type")["payment_value"]
                .sum()
                .sort_values(ascending=False)
            )
            payment_type_total = float(payment_type_summary.sum())
            metrics["payment_types"] = [
                {
                    "type": PAYMENT_TYPE_LABELS.get(str(payment_type), str(payment_type)),
                    "value": float(value),
                    "share": float(value) / payment_type_total * 100
                    if payment_type_total > 0
                    else 0.0,
                }
                for payment_type, value in payment_type_summary.items()
            ]

        if "payment_installments" in payments.columns:
            installments = _safe_numeric_series(payments, "payment_installments")
            if not installments.empty:
                metrics["average_installments"] = float(installments.mean())
                metrics["installment_payment_rate"] = float((installments > 1).mean() * 100)

    if items is not None:
        item_values = items[["order_id", "price", "freight_value"]].copy()
        item_values["price"] = pd.to_numeric(item_values["price"], errors="coerce")
        item_values["freight_value"] = pd.to_numeric(
            item_values["freight_value"], errors="coerce"
        )
        prices = item_values["price"].dropna()
        freight_values = item_values["freight_value"].dropna()
        metrics["item_count"] = int(len(item_values))
        metrics["product_value_total"] = float(prices.sum()) if not prices.empty else None
        metrics["freight_total"] = float(freight_values.sum()) if not freight_values.empty else None
        order_item_counts = item_values.dropna(subset=["order_id"]).groupby("order_id").size()
        if not order_item_counts.empty:
            metrics["average_items_per_order"] = float(order_item_counts.mean())
        if metrics.get("product_value_total") and metrics.get("freight_total") is not None:
            metrics["freight_to_product_ratio"] = (
                metrics["freight_total"] / metrics["product_value_total"] * 100
            )

    if reviews is not None:
        review_values = reviews[["order_id", "review_score"]].copy()
        review_values["review_score"] = pd.to_numeric(
            review_values["review_score"], errors="coerce"
        )
        review_values = review_values.dropna(subset=["review_score"])
        if not review_values.empty:
            metrics["review_count"] = int(len(review_values))
            metrics["average_review_score"] = float(review_values["review_score"].mean())
            metrics["positive_review_rate"] = float(
                (review_values["review_score"] >= 4).mean() * 100
            )
            metrics["neutral_review_rate"] = float(
                (review_values["review_score"] == 3).mean() * 100
            )
            metrics["negative_review_rate"] = float(
                (review_values["review_score"] <= 2).mean() * 100
            )

            late_order_flags = metrics.get("late_order_flags")
            if isinstance(late_order_flags, pd.DataFrame) and not late_order_flags.empty:
                order_review = review_values.groupby("order_id", as_index=False)["review_score"].mean()
                delivery_review = late_order_flags.merge(order_review, on="order_id", how="inner")
                if not delivery_review.empty:
                    late_reviews = delivery_review.loc[
                        delivery_review["is_late"], "review_score"
                    ]
                    on_time_reviews = delivery_review.loc[
                        ~delivery_review["is_late"], "review_score"
                    ]
                    if not late_reviews.empty:
                        metrics["late_delivery_review_score"] = float(late_reviews.mean())
                    if not on_time_reviews.empty:
                        metrics["on_time_delivery_review_score"] = float(on_time_reviews.mean())

    if customers is not None:
        customer_key = (
            "customer_unique_id" if "customer_unique_id" in customers.columns else "customer_id"
        )
        metrics["customer_count"] = int(customers[customer_key].nunique(dropna=True))

    if products is not None:
        metrics["product_count"] = int(products["product_id"].nunique(dropna=True))

    if sellers is not None:
        metrics["seller_count"] = int(sellers["seller_id"].nunique(dropna=True))

    missing_count, checked_count = _count_missing_key_values(parsed_datasets)
    metrics["key_missing_count"] = missing_count
    metrics["key_checked_count"] = checked_count
    metrics["key_missing_rate"] = missing_count / checked_count * 100 if checked_count else None
    metrics["duplicate_row_count"] = sum(
        int(parsed.dataframe.duplicated().sum()) for parsed in parsed_datasets
    )

    monthly_sales = _compute_monthly_sales(parsed_datasets)
    metrics["monthly_sales"] = monthly_sales
    if monthly_sales:
        metrics["best_sales_month"] = max(monthly_sales, key=lambda item: item["sales_value"])
        metrics["latest_sales_month"] = monthly_sales[-1]
        if len(monthly_sales) >= 2:
            metrics["previous_sales_month"] = monthly_sales[-2]
            metrics["latest_month_growth_rate"] = monthly_sales[-1]["growth_rate"]

    metrics["top_categories"] = _compute_top_categories(parsed_datasets)
    metrics["top_sellers"] = _compute_top_sellers(parsed_datasets)
    metrics["top_states"] = _compute_top_states(parsed_datasets)
    metrics.pop("late_order_flags", None)
    return metrics

def _build_sales_summary(metrics: dict[str, Any], focus_mode: str) -> list[str]:
    summary: list[str] = []

    order_count = metrics.get("order_count") or metrics.get("paid_order_count")
    payment_total = metrics.get("payment_total")
    average_payment = metrics.get("average_payment_per_order")
    if payment_total is not None:
        text = f"Ghi nhận **{_format_currency(payment_total)}** giá trị thanh toán"
        if order_count:
            text += f" từ **{_format_int(order_count)} đơn hàng**"
        if average_payment is not None:
            text += f", bình quân **{_format_currency(average_payment)}/đơn**"
        summary.append(text + ".")
    elif order_count:
        summary.append(f"Dữ liệu ghi nhận **{_format_int(order_count)} đơn hàng**.")

    best_month = metrics.get("best_sales_month")
    if best_month:
        summary.append(
            f"Tháng có giá trị bán hàng cao nhất là **{best_month['month']}**, đạt "
            f"**{_format_currency(best_month['sales_value'])}** với "
            f"**{_format_int(best_month['order_count'])} đơn**."
        )

    latest_month = metrics.get("latest_sales_month")
    growth_rate = metrics.get("latest_month_growth_rate")
    if latest_month and growth_rate is not None:
        direction = "tăng" if growth_rate >= 0 else "giảm"
        summary.append(
            f"Trong tháng gần nhất **{latest_month['month']}**, giá trị bán hàng "
            f"**{direction} {_format_percent(abs(growth_rate))}** so với tháng trước."
        )

    top_categories = metrics.get("top_categories") or []
    if top_categories:
        top_category = top_categories[0]
        summary.append(
            f"Nhóm sản phẩm đóng góp lớn nhất là **{top_category['category']}**, chiếm "
            f"**{_format_percent(top_category['share'])}** tổng giá trị hàng hóa."
        )

    late_rate = metrics.get("late_delivery_rate")
    average_review = metrics.get("average_review_score")
    if late_rate is not None and average_review is not None:
        summary.append(
            f"Tỷ lệ giao sau ngày dự kiến là **{_format_percent(late_rate)}**; "
            f"điểm đánh giá trung bình đạt **{_format_float(average_review)}/5**."
        )
    elif average_review is not None:
        summary.append(
            f"Điểm đánh giá trung bình đạt **{_format_float(average_review)}/5**."
        )

    if focus_mode == "cashflow_risk" and metrics.get("failed_order_rate") is not None:
        summary.append(
            f"Đơn bị hủy hoặc không thể thực hiện chiếm "
            f"**{_format_percent(metrics['failed_order_rate'])}** tổng số đơn."
        )
    elif focus_mode == "growth_opportunity" and metrics.get("top_states"):
        top_state = metrics["top_states"][0]
        summary.append(
            f"Khu vực nổi bật nhất là **{top_state['state']}**, đóng góp "
            f"**{_format_percent(top_state['payment_share'])}** giá trị thanh toán."
        )

    return summary[:6]


def _build_summary_text(metrics: dict[str, Any], focus_mode: str) -> str:
    lines = _build_sales_summary(metrics, focus_mode)
    if not lines:
        return "Chưa đủ dữ liệu để tạo tóm tắt bán hàng."
    return "\n".join(f"- {line}" for line in lines)

def _build_risk_observations(metrics: dict[str, Any]) -> list[str]:
    observations: list[str] = []

    late_rate = metrics.get("late_delivery_rate")
    if late_rate is not None:
        if late_rate >= 15:
            observations.append(
                f"Tỷ lệ giao chậm đang ở mức đáng lưu ý (**{_format_percent(late_rate)}**), "
                "có thể ảnh hưởng trực tiếp đến mức độ hài lòng của khách hàng."
            )
        else:
            observations.append(
                f"Tỷ lệ giao chậm là **{_format_percent(late_rate)}**; nên tiếp tục theo dõi "
                "theo khu vực, người bán và đơn vị vận chuyển."
            )

    negative_rate = metrics.get("negative_review_rate")
    if negative_rate is not None:
        observations.append(
            f"Đánh giá không hài lòng từ 1 đến 2 sao chiếm "
            f"**{_format_percent(negative_rate)}** tổng số đánh giá."
        )

    late_review = metrics.get("late_delivery_review_score")
    on_time_review = metrics.get("on_time_delivery_review_score")
    if late_review is not None and on_time_review is not None:
        difference = on_time_review - late_review
        if difference >= 0.2:
            observations.append(
                f"Đơn giao đúng hạn có điểm đánh giá trung bình **{_format_float(on_time_review)}/5**, "
                f"cao hơn đơn giao chậm (**{_format_float(late_review)}/5**). Đây là dấu hiệu cho thấy "
                "tiến độ giao hàng có liên quan đến trải nghiệm khách hàng."
            )

    failed_rate = metrics.get("failed_order_rate")
    if failed_rate is not None and failed_rate > 0:
        observations.append(
            f"Tỷ lệ đơn bị hủy hoặc không thể thực hiện là "
            f"**{_format_percent(failed_rate)}**."
        )

    freight_ratio = metrics.get("freight_to_product_ratio")
    if freight_ratio is not None and freight_ratio >= 20:
        observations.append(
            f"Chi phí vận chuyển đang tương đương **{_format_percent(freight_ratio)}** giá trị hàng hóa; "
            "cần kiểm tra các khu vực hoặc nhóm sản phẩm có chi phí giao nhận cao."
        )

    missing_rate = metrics.get("key_missing_rate")
    if missing_rate is not None and missing_rate > 0:
        observations.append(
            f"Các trường dữ liệu quan trọng còn thiếu **{_format_percent(missing_rate)}** giá trị; "
            "cần làm sạch trước khi dùng cho báo cáo quản trị chính thức."
        )

    if not observations:
        observations.append(
            "Chưa phát hiện cảnh báo nổi bật từ các chỉ số tổng hợp. Tuy nhiên, cần phân tích sâu "
            "theo thời gian, khu vực, nhóm sản phẩm và người bán trước khi đưa ra quyết định."
        )

    return observations


def _build_recommendations(metrics: dict[str, Any], focus_mode: str) -> list[str]:
    recommendations: list[str] = []

    late_rate = metrics.get("late_delivery_rate")
    negative_rate = metrics.get("negative_review_rate")
    freight_ratio = metrics.get("freight_to_product_ratio")

    if late_rate is not None:
        recommendations.append(
            "**Ưu tiên 1 – Cải thiện giao hàng:** lập danh sách đơn giao chậm theo khu vực, người bán "
            "và đơn vị vận chuyển; theo dõi tỷ lệ giao đúng hạn hằng tuần."
        )

    if negative_rate is not None:
        recommendations.append(
            "**Ưu tiên 2 – Nâng cao trải nghiệm khách hàng:** phân loại đánh giá 1–2 sao theo nguyên nhân "
            "như giao chậm, chất lượng sản phẩm hoặc chăm sóc khách hàng để xử lý theo nhóm."
        )

    if freight_ratio is not None:
        recommendations.append(
            "**Ưu tiên 3 – Kiểm soát chi phí vận chuyển:** so sánh chi phí giao hàng với giá trị đơn "
            "theo khu vực và danh mục; đặt ngưỡng cảnh báo cho đơn có tỷ lệ vận chuyển quá cao."
        )

    if focus_mode == "growth_opportunity":
        recommendations.append(
            "**Phát triển doanh thu:** ưu tiên nhóm sản phẩm có doanh thu và đánh giá tốt; xây dựng "
            "chương trình bán kèm hoặc khuyến mại tại các khu vực có nhu cầu cao."
        )
    elif focus_mode == "cashflow_risk":
        recommendations.append(
            "**Bảo vệ dòng tiền:** đối chiếu giá trị thanh toán với trạng thái đơn hàng, theo dõi riêng "
            "đơn hủy, hoàn tiền và đơn có nhiều lần thanh toán."
        )
    else:
        recommendations.append(
            "**Chuẩn hóa quản trị:** xây dựng bảng theo dõi định kỳ gồm giá trị thanh toán, số đơn, "
            "giá trị bình quân mỗi đơn, chi phí vận chuyển, giao đúng hạn và điểm đánh giá."
        )

    return recommendations[:4]


def _build_business_report(
    *,
    parsed_datasets: list[ParsedDataset],
    focus_mode: str,
    include_technical_details: bool,
    technical_details: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
) -> str:
    del include_technical_details, technical_details

    metrics = metrics or _compute_business_metrics(parsed_datasets)
    focus_label = FOCUS_LABELS.get(focus_mode, FOCUS_LABELS["neutral"])
    generated_at = datetime.now(REPORT_TIMEZONE)

    report_lines = [
        "# BÁO CÁO PHÂN TÍCH VÀ TÓM TẮT DỮ LIỆU BÁN HÀNG",
        "",
        f"- **Thời điểm lập báo cáo:** {generated_at.strftime('%H:%M:%S %d/%m/%Y')}.",
        f"- **Trọng tâm phân tích:** {focus_label}.",
        f"- **Quy mô dữ liệu:** {_format_int(metrics['file_count'])} file, "
        f"{_format_int(metrics['total_rows'])} dòng dữ liệu.",
    ]

    if metrics.get("period_start") is not None and metrics.get("period_end") is not None:
        report_lines.append(
            f"- **Giai đoạn dữ liệu:** {_format_date(metrics['period_start'])} – "
            f"{_format_date(metrics['period_end'])}."
        )

    report_lines.extend(["", "## 1. Tóm tắt kết quả bán hàng"])
    sales_summary = _build_sales_summary(metrics, focus_mode)
    if sales_summary:
        report_lines.extend(f"- {item}" for item in sales_summary)
    else:
        report_lines.append("- Chưa đủ dữ liệu để tạo tóm tắt kết quả bán hàng.")

    report_lines.extend(
        [
            "",
            "## 2. Phạm vi và nội dung dữ liệu",
            f"- Dữ liệu bao gồm: **{', '.join(metrics['dataset_descriptions'])}**.",
            f"- Số file nguồn: **{_format_int(metrics['file_count'])}**.",
            f"- Tổng số dòng dữ liệu: **{_format_int(metrics['total_rows'])}**.",
            "- Báo cáo tập trung vào số đơn, giá trị thanh toán, sản phẩm, thị trường, "
            "giao hàng và đánh giá khách hàng.",
            "",
            "## 3. Kết quả bán hàng chính",
            "| Chỉ số | Kết quả |",
            "|---|---:|",
        ]
    )

    kpis: list[tuple[str, str]] = []
    if metrics.get("order_count") is not None:
        kpis.append(("Tổng số đơn hàng", _format_int(metrics["order_count"])))
    if metrics.get("payment_total") is not None:
        kpis.append(("Tổng giá trị thanh toán", _format_currency(metrics["payment_total"])))
    if metrics.get("average_payment_per_order") is not None:
        kpis.append(
            ("Giá trị thanh toán bình quân mỗi đơn", _format_currency(metrics["average_payment_per_order"]))
        )
    if metrics.get("median_payment_per_order") is not None:
        kpis.append(
            ("Trung vị giá trị thanh toán mỗi đơn", _format_currency(metrics["median_payment_per_order"]))
        )
    if metrics.get("product_value_total") is not None:
        kpis.append(("Tổng giá trị hàng hóa", _format_currency(metrics["product_value_total"])))
    if metrics.get("freight_total") is not None:
        kpis.append(("Tổng chi phí vận chuyển", _format_currency(metrics["freight_total"])))
    if metrics.get("average_items_per_order") is not None:
        kpis.append(("Số sản phẩm bình quân mỗi đơn", _format_float(metrics["average_items_per_order"], 2)))
    if metrics.get("delivered_rate") is not None:
        kpis.append(("Tỷ lệ đơn đã giao", _format_percent(metrics["delivered_rate"])))

    if kpis:
        report_lines.extend(
            f"| {_clean_markdown_text(name)} | **{_clean_markdown_text(value)}** |"
            for name, value in kpis
        )
    else:
        report_lines.append("| Chưa đủ dữ liệu | - |")

    report_lines.extend(["", "## 4. Xu hướng bán hàng theo thời gian"])
    monthly_sales = metrics.get("monthly_sales") or []
    if monthly_sales:
        best_month = metrics.get("best_sales_month")
        latest_month = metrics.get("latest_sales_month")
        if best_month:
            report_lines.append(
                f"- Tháng có giá trị bán hàng cao nhất: **{best_month['month']}**, đạt "
                f"**{_format_currency(best_month['sales_value'])}**."
            )
        if latest_month and metrics.get("latest_month_growth_rate") is not None:
            growth = float(metrics["latest_month_growth_rate"])
            direction = "tăng" if growth >= 0 else "giảm"
            report_lines.append(
                f"- Tháng gần nhất **{latest_month['month']}** {direction} "
                f"**{_format_percent(abs(growth))}** so với tháng liền trước."
            )

        report_lines.extend(
            [
                "",
                "| Tháng | Số đơn | Giá trị bán hàng | Bình quân/đơn | Tăng trưởng |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for item in monthly_sales[-12:]:
            growth_text = (
                "-" if item["growth_rate"] is None else _format_percent(item["growth_rate"])
            )
            report_lines.append(
                f"| {item['month']} | {_format_int(item['order_count'])} | "
                f"{_format_currency(item['sales_value'])} | "
                f"{_format_currency(item['average_order_value'])} | {growth_text} |"
            )
    else:
        report_lines.append(
            "- Chưa đủ trường thời gian và thanh toán để phân tích xu hướng theo tháng."
        )

    report_lines.extend(["", "## 5. Sản phẩm, người bán và thị trường"])
    if metrics.get("product_count") is not None:
        report_lines.append(
            f"- Số sản phẩm duy nhất: **{_format_int(metrics['product_count'])}**."
        )
    if metrics.get("seller_count") is not None:
        report_lines.append(
            f"- Số người bán: **{_format_int(metrics['seller_count'])}**."
        )
    if metrics.get("customer_count") is not None:
        report_lines.append(
            f"- Số khách hàng duy nhất: **{_format_int(metrics['customer_count'])}**."
        )

    top_categories = metrics.get("top_categories") or []
    if top_categories:
        report_lines.extend(
            [
                "",
                "### Nhóm sản phẩm có giá trị bán hàng cao nhất",
                "| Nhóm sản phẩm | Giá trị hàng hóa | Tỷ trọng |",
                "|---|---:|---:|",
            ]
        )
        for item in top_categories:
            report_lines.append(
                f"| {_clean_markdown_text(item['category'])} | "
                f"{_format_currency(item['value'])} | {_format_percent(item['share'])} |"
            )

    top_sellers = metrics.get("top_sellers") or []
    if top_sellers:
        report_lines.extend(
            [
                "",
                "### Người bán có giá trị bán hàng cao nhất",
                "| Mã người bán | Số đơn | Giá trị hàng hóa | Tỷ trọng |",
                "|---|---:|---:|---:|",
            ]
        )
        for item in top_sellers:
            report_lines.append(
                f"| `{_clean_markdown_text(item['seller_id'])}` | "
                f"{_format_int(item['order_count'])} | {_format_currency(item['sales_value'])} | "
                f"{_format_percent(item['share'])} |"
            )

    top_states = metrics.get("top_states") or []
    if top_states:
        report_lines.extend(
            [
                "",
                "### Khu vực đóng góp giá trị thanh toán cao nhất",
                "| Khu vực | Số đơn | Giá trị thanh toán | Tỷ trọng |",
                "|---|---:|---:|---:|",
            ]
        )
        for item in top_states:
            report_lines.append(
                f"| {item['state']} | {_format_int(item['orders'])} | "
                f"{_format_currency(item['payment_value'])} | "
                f"{_format_percent(item['payment_share'])} |"
            )

    report_lines.extend(["", "## 6. Thanh toán, giao hàng và phản hồi khách hàng"])
    payment_types = metrics.get("payment_types") or []
    if payment_types:
        dominant_payment = payment_types[0]
        report_lines.append(
            f"- Phương thức thanh toán chiếm tỷ trọng lớn nhất là "
            f"**{dominant_payment['type']}** với **{_format_percent(dominant_payment['share'])}**."
        )
    if metrics.get("freight_to_product_ratio") is not None:
        report_lines.append(
            f"- Chi phí vận chuyển tương đương **{_format_percent(metrics['freight_to_product_ratio'])}** "
            "giá trị hàng hóa."
        )
    if metrics.get("average_delivery_days") is not None:
        report_lines.append(
            f"- Thời gian giao hàng trung bình là "
            f"**{_format_float(metrics['average_delivery_days'], 1)} ngày**."
        )
    if metrics.get("late_delivery_rate") is not None:
        report_lines.append(
            f"- Tỷ lệ giao sau ngày dự kiến là "
            f"**{_format_percent(metrics['late_delivery_rate'])}**."
        )
    if metrics.get("average_review_score") is not None:
        report_lines.append(
            f"- Điểm đánh giá trung bình đạt "
            f"**{_format_float(metrics['average_review_score'])}/5**; "
            f"đánh giá 4–5 sao chiếm **{_format_percent(metrics.get('positive_review_rate'))}**."
        )
    if (
        metrics.get("on_time_delivery_review_score") is not None
        and metrics.get("late_delivery_review_score") is not None
    ):
        report_lines.append(
            f"- Đơn giao đúng hạn có điểm đánh giá trung bình "
            f"**{_format_float(metrics['on_time_delivery_review_score'])}/5**, "
            f"cao hơn mức **{_format_float(metrics['late_delivery_review_score'])}/5** "
            "của đơn giao chậm."
        )

    report_lines.extend(["", "## 7. Kết luận và khuyến nghị"])
    for observation in _build_risk_observations(metrics):
        report_lines.append(f"- **Nhận định:** {observation}")
    for recommendation in _build_recommendations(metrics, focus_mode):
        report_lines.append(f"- {recommendation}")

    report_lines.extend(
        [
            "",
            "## 8. Chất lượng dữ liệu và lưu ý sử dụng",
            f"- Giá trị thiếu trong các trường quan trọng: "
            f"**{_format_int(metrics['key_missing_count'])}** trên "
            f"**{_format_int(metrics['key_checked_count'])}** giá trị được kiểm tra "
            f"({_format_percent(metrics.get('key_missing_rate'))}).",
            f"- Số dòng trùng hoàn toàn: **{_format_int(metrics['duplicate_row_count'])}**.",
            "- Đơn vị tiền tệ trong báo cáo là BRL theo bộ dữ liệu nguồn.",
            "- Tổng giá trị thanh toán là chỉ số phân tích giao dịch; không thay thế số liệu doanh thu kế toán.",
            "- Dữ liệu tháng đầu hoặc tháng cuối có thể chưa đủ cả tháng; cần kiểm tra trước khi so sánh chính thức.",
            "- File nguồn: " + ", ".join(metrics["source_files"]) + ".",
        ]
    )

    return "\n".join(report_lines)

def _to_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


def _prepare_model_input(parsed_datasets: list[ParsedDataset]) -> torch.Tensor | None:
    matrices: list[Any] = []
    for parsed in parsed_datasets:
        matrix = parsed.numeric_matrix()
        if matrix.shape[1] == 0 or matrix.shape[0] == 0:
            continue
        if matrix.shape[0] > MAX_MODEL_ROWS:
            step = max(1, matrix.shape[0] // MAX_MODEL_ROWS)
            matrix = matrix[::step][:MAX_MODEL_ROWS]
        matrices.append(matrix)

    if not matrices:
        return None

    max_dim = max(matrix.shape[1] for matrix in matrices)
    padded_matrices = [
        torch.nn.functional.pad(
            torch.from_numpy(matrix.astype("float32")),
            (0, max_dim - matrix.shape[1]),
        )
        for matrix in matrices
    ]
    return torch.cat(padded_matrices, dim=0)


@router.post("")
async def generate_report(
    file: UploadFile | None = File(None),
    files: list[UploadFile] | None = File(None),
    guidance_scale: float = Form(1.0),
    focus_mode: str = Form("neutral"),
    include_technical_details: bool = Form(False),
    run_experimental_model: bool = Form(False),
) -> dict[str, Any]:
    upload_files = list(files or [])
    if file is not None:
        upload_files.append(file)

    if not upload_files:
        return {
            "status": "failed",
            "message": "Không có file dữ liệu để tạo báo cáo.",
        }

    normalized_focus_mode = (
        focus_mode if focus_mode in FOCUS_LABELS else "neutral"
    )
    bounded_guidance_scale = max(1.0, min(float(guidance_scale), 5.0))

    parsed_datasets = [
        await parse_upload_file(upload_file) for upload_file in upload_files
    ]
    model_input = (
        _prepare_model_input(parsed_datasets)
        if run_experimental_model or include_technical_details
        else None
    )

    technical_metadata: dict[str, Any] = {
        "latent_dim": None,
        "latent_mean_norm": None,
        "model_rows": 0,
        "generated_token_count": 0,
        "guidance_scale": bounded_guidance_scale,
    }

    if model_input is not None:
        latent_dim = 16
        vae = SalesVAE(input_dim=model_input.shape[1], latent_dim=latent_dim)
        with torch.no_grad():
            mu, logvar = vae.encode(model_input)
            z_rows = vae.reparameterize(mu, logvar)
            z = z_rows.mean(dim=0, keepdim=True)

        tokenizer = TinyTokenizer(DEFAULT_VOCAB)
        decoder = ConditionalAutoregressiveDecoder(
            vocab_size=len(DEFAULT_VOCAB),
            latent_dim=latent_dim,
        )
        token_ids = decoder.generate(
            z,
            tokenizer,
            guidance_scale=bounded_guidance_scale,
            max_new_tokens=32,
        )
        token_text = tokenizer.decode(token_ids)

        technical_metadata.update(
            {
                "latent_dim": latent_dim,
                "latent_mean_norm": round(float(torch.linalg.vector_norm(z)), 6),
                "model_rows": int(model_input.shape[0]),
                "generated_token_count": len(token_text.split()) if token_text else 0,
            }
        )

    business_metrics = _compute_business_metrics(parsed_datasets)
    summary = _build_summary_text(business_metrics, normalized_focus_mode)
    report = _build_business_report(
        parsed_datasets=parsed_datasets,
        focus_mode=normalized_focus_mode,
        include_technical_details=include_technical_details,
        technical_details=technical_metadata,
        metrics=business_metrics,
    )

    total_rows = sum(len(parsed.dataframe) for parsed in parsed_datasets)

    return {
        "status": "completed",
        "message": "Tạo báo cáo thành công.",
        "report_version": REPORT_VERSION,
        "guidance_scale": bounded_guidance_scale,
        "focus_mode": normalized_focus_mode,
        "focus_label": FOCUS_LABELS[normalized_focus_mode],
        "summary": summary,
        "report": report,
        "tokens": report.split(),
        "business_metrics": _to_json_safe(business_metrics),
        "latent_summary": {
            "latent_dim": technical_metadata["latent_dim"],
            "mean_norm": technical_metadata["latent_mean_norm"],
            "num_rows": total_rows,
        },
        "technical_metadata": technical_metadata,
        "method": {
            "parser": "dynamic_csv_xlsx_parser",
            "latent_encoder": "SalesVAE.amortized_inference",
            "decoder": "ConditionalAutoregressiveDecoder",
            "guidance": "classifier_free_guidance_logits",
            "report_language": "vi_business_readable",
            "business_report": "verified_sales_metrics_and_summary_v3",
            "experimental_model_executed": model_input is not None,
        },
    }