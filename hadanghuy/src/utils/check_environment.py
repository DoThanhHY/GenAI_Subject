from __future__ import annotations

import platform
import sys
from pathlib import Path

import pandas as pd
import sklearn
import torch
import transformers


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    raw_data_dir = project_root / "data" / "raw"

    expected_files = [
        "olist_customers_dataset.csv",
        "olist_geolocation_dataset.csv",
        "olist_order_items_dataset.csv",
        "olist_order_payments_dataset.csv",
        "olist_order_reviews_dataset.csv",
        "olist_orders_dataset.csv",
        "olist_products_dataset.csv",
        "olist_sellers_dataset.csv",
        "product_category_name_translation.csv",
    ]

    print("=" * 70)
    print("KIỂM TRA MÔI TRƯỜNG SALES SENTIMENT AI")
    print("=" * 70)

    print(f"Python: {sys.version}")
    print(f"Hệ điều hành: {platform.platform()}")
    print(f"Pandas: {pd.__version__}")
    print(f"Scikit-learn: {sklearn.__version__}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Transformers: {transformers.__version__}")

    print("\nThông tin thiết bị:")
    print(f"CUDA khả dụng: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Không phát hiện GPU NVIDIA. Có thể làm EDA trên máy và train bằng Colab.")

    print("\nKiểm tra dữ liệu:")

    missing_files: list[str] = []

    for filename in expected_files:
        file_path = raw_data_dir / filename

        if file_path.exists():
            size_mb = file_path.stat().st_size / (1024 * 1024)
            print(f"[OK] {filename} - {size_mb:.2f} MB")
        else:
            print(f"[THIẾU] {filename}")
            missing_files.append(filename)

    print("\nKết luận:")

    if missing_files:
        print(f"Đang thiếu {len(missing_files)} file dữ liệu.")
        print("Hãy sao chép các file còn thiếu vào data/raw.")
    else:
        print("Môi trường và 9 file dữ liệu đã sẵn sàng.")


if __name__ == "__main__":
    main()