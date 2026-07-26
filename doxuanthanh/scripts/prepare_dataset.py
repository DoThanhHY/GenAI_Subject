"""
Prepare dataset: clean, split, save processed files.

Usage:
    python scripts/prepare_dataset.py
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    os.makedirs("data/processed", exist_ok=True)

    input_path = "data/raw/Womens_Clothing_E_Commerce_Reviews.csv"
    if not os.path.exists(input_path):
        print(f"Dataset not found at {input_path}")
        print("Please download from Kaggle first:")
        print("kaggle datasets download -d nicapotato/womens-ecommerce-clothing-reviews")
        return

    df = pd.read_csv(input_path)
    print(f"Original shape: {df.shape}")

    df = df.dropna(subset=["Review Text"])
    print(f"After dropping null reviews: {df.shape}")

    def rating_to_label(r):
        if r <= 2:
            return 0
        elif r == 3:
            return 1
        else:
            return 2

    df["label"] = df["Rating"].apply(rating_to_label)
    df["label_name"] = df["label"].map({0: "Negative", 1: "Neutral", 2: "Positive"})

    print("\nLabel distribution:")
    print(df["label_name"].value_counts())

    train_val, test = train_test_split(
        df, test_size=0.1, random_state=42, stratify=df["label"]
    )
    train, val = train_test_split(
        train_val, test_size=0.1111, random_state=42, stratify=train_val["label"]
    )

    print(f"\nTrain: {len(train)}, Val: {len(val)}, Test: {len(test)}")

    train.to_csv("data/processed/train.csv", index=False)
    val.to_csv("data/processed/val.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)

    print("\nSaved:")
    print("  data/processed/train.csv")
    print("  data/processed/val.csv")
    print("  data/processed/test.csv")

    print("\nDone!")


if __name__ == "__main__":
    main()
