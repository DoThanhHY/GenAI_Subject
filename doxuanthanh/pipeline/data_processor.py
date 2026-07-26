import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


class DataProcessor:
    def __init__(self, csv_path=None):
        self.df = None
        self.csv_path = csv_path
        if csv_path:
            self.load(csv_path)

    def load(self, csv_path):
        self.df = pd.read_csv(csv_path)
        self.csv_path = csv_path
        return self

    def clean(self):
        self.df = self.df.dropna(subset=["Review Text"])
        return self

    def map_sentiment(self):
        def rating_to_label(r):
            if r <= 2:
                return "Negative"
            elif r == 3:
                return "Neutral"
            else:
                return "Positive"

        self.df["sentiment"] = self.df["Rating"].apply(rating_to_label)
        return self

    def get_sales_stats(self):
        df = self.df
        stats = {
            "total_reviews": len(df),
            "avg_rating": round(df["Rating"].mean(), 2),
            "rating_std": round(df["Rating"].std(), 2),
            "departments": df["Department Name"].nunique(),
            "top_department": df["Department Name"].mode().iloc[0] if len(df) else "N/A",
            "department_counts": df["Department Name"].value_counts().to_dict(),
            "avg_age": round(df["Age"].mean(), 1),
            "recommend_pct": round(df["Recommended IND"].mean() * 100, 1),
            "avg_positive_feedback": round(df["Positive Feedback Count"].mean(), 1),
            "rating_distribution": df["Rating"].value_counts().sort_index().to_dict(),
        }
        return stats

    def get_sentiment_stats(self):
        if "sentiment" not in self.df.columns:
            self.map_sentiment()
        counts = self.df["sentiment"].value_counts()
        return {
            "positive": int(counts.get("Positive", 0)),
            "neutral": int(counts.get("Neutral", 0)),
            "negative": int(counts.get("Negative", 0)),
            "positive_pct": round(counts.get("Positive", 0) / len(self.df) * 100, 1),
            "neutral_pct": round(counts.get("Neutral", 0) / len(self.df) * 100, 1),
            "negative_pct": round(counts.get("Negative", 0) / len(self.df) * 100, 1),
        }

    def get_reviews(self):
        return self.df["Review Text"].tolist()

    def get_top_products(self, n=5):
        return self.df["Class Name"].value_counts().head(n).to_dict()

    def train_val_test_split(self, test_size=0.1, val_size=0.1, random_state=42):
        df = self.df.copy()
        if "sentiment" not in df.columns:
            self.map_sentiment()
            df = self.df

        label_map = {"Negative": 0, "Neutral": 1, "Positive": 2}
        df["label"] = df["sentiment"].map(label_map)

        train_val, test = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=df["label"]
        )
        val_ratio = val_size / (1 - test_size)
        train, val = train_test_split(
            train_val, test_size=val_ratio, random_state=random_state, stratify=train_val["label"]
        )
        return train, val, test

    def get_summary(self):
        df = self.df
        return {
            "rows": len(df),
            "columns": list(df.columns),
            "null_counts": df.isnull().sum().to_dict(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "rating_range": [int(df["Rating"].min()), int(df["Rating"].max())],
            "review_length_avg": round(df["Review Text"].str.len().mean(), 1),
        }


if __name__ == "__main__":
    dp = DataProcessor("../data/raw/Womens_Clothing_E_Commerce_Reviews.csv")
    dp.clean().map_sentiment()
    print("Stats:", dp.get_sales_stats())
    print("Sentiment:", dp.get_sentiment_stats())
