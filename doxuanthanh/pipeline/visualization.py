import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os


class Visualizer:
    def __init__(self, style="seaborn-v0_8-whitegrid"):
        plt.style.use(style)
        sns.set_palette("husl")

    def plot_rating_distribution(self, df, save_path=None):
        fig, ax = plt.subplots(figsize=(8, 5))
        counts = df["Rating"].value_counts().sort_index()
        colors = ["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#27ae60"]
        ax.bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=1.5)
        ax.set_xlabel("Rating", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.set_title("Rating Distribution", fontsize=14, fontweight="bold")
        for i, v in enumerate(counts.values):
            ax.text(counts.index[i], v + 20, str(v), ha="center", fontsize=11)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def plot_department_sales(self, df, save_path=None):
        fig, ax = plt.subplots(figsize=(10, 5))
        counts = df["Department Name"].value_counts()
        colors = plt.cm.Set2(np.linspace(0, 1, len(counts)))
        bars = ax.barh(counts.index, counts.values, color=colors, edgecolor="white")
        ax.set_xlabel("Number of Reviews", fontsize=12)
        ax.set_title("Reviews by Department", fontsize=14, fontweight="bold")
        for bar, v in zip(bars, counts.values):
            ax.text(bar.get_width() + 50, bar.get_y() + bar.get_height() / 2, str(v),
                    va="center", fontsize=10)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def plot_sentiment_pie(self, sentiment_stats, save_path=None):
        fig, ax = plt.subplots(figsize=(7, 7))
        labels = ["Positive", "Neutral", "Negative"]
        sizes = [sentiment_stats["positive"], sentiment_stats["neutral"], sentiment_stats["negative"]]
        colors = ["#2ecc71", "#f1c40f", "#e74c3c"]
        explode = (0.05, 0.05, 0.05)
        wedges, texts, autotexts = ax.pie(
            sizes, explode=explode, labels=labels, colors=colors,
            autopct="%1.1f%%", startangle=90, shadow=True,
            textprops={"fontsize": 12}
        )
        ax.set_title("Sentiment Distribution", fontsize=14, fontweight="bold")
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def plot_sentiment_bar(self, sentiment_stats, save_path=None):
        fig, ax = plt.subplots(figsize=(8, 5))
        labels = ["Positive", "Neutral", "Negative"]
        values = [sentiment_stats["positive"], sentiment_stats["neutral"], sentiment_stats["negative"]]
        colors = ["#2ecc71", "#f1c40f", "#e74c3c"]
        bars = ax.bar(labels, values, color=colors, edgecolor="white", linewidth=1.5)
        ax.set_ylabel("Count", fontsize=12)
        ax.set_title("Sentiment Analysis Results", fontsize=14, fontweight="bold")
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                    str(v), ha="center", fontsize=12, fontweight="bold")
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def plot_top_products(self, df, n=10, save_path=None):
        fig, ax = plt.subplots(figsize=(10, 6))
        counts = df["Class Name"].value_counts().head(n)
        colors = plt.cm.viridis(np.linspace(0, 0.9, n))
        bars = ax.barh(range(len(counts)), counts.values, color=colors, edgecolor="white")
        ax.set_yticks(range(len(counts)))
        ax.set_yticklabels(counts.index)
        ax.set_xlabel("Number of Reviews", fontsize=12)
        ax.set_title(f"Top {n} Product Classes", fontsize=14, fontweight="bold")
        for bar, v in zip(bars, counts.values):
            ax.text(bar.get_width() + 10, bar.get_y() + bar.get_height() / 2,
                    str(v), va="center", fontsize=10)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def plot_age_distribution(self, df, save_path=None):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(df["Age"], bins=30, color="#3498db", edgecolor="white", alpha=0.8)
        ax.set_xlabel("Age", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.set_title("Customer Age Distribution", fontsize=14, fontweight="bold")
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def plot_recommendation_rate(self, df, save_path=None):
        fig, ax = plt.subplots(figsize=(6, 6))
        counts = df["Recommended IND"].value_counts()
        labels = ["Recommended", "Not Recommended"]
        colors = ["#2ecc71", "#e74c3c"]
        wedges, texts, autotexts = ax.pie(
            counts.values, labels=labels, colors=colors,
            autopct="%1.1f%%", startangle=90, shadow=True,
            textprops={"fontsize": 12}
        )
        ax.set_title("Recommendation Rate", fontsize=14, fontweight="bold")
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def save_all(self, df, output_dir="output/charts"):
        os.makedirs(output_dir, exist_ok=True)
        self.plot_rating_distribution(df, f"{output_dir}/rating_distribution.png")
        self.plot_department_sales(df, f"{output_dir}/department_sales.png")
        self.plot_top_products(df, f"{output_dir}/top_products.png")
        self.plot_age_distribution(df, f"{output_dir}/age_distribution.png")
        self.plot_recommendation_rate(df, f"{output_dir}/recommendation_rate.png")
        print(f"All charts saved to {output_dir}/")


if __name__ == "__main__":
    df = pd.read_csv("../data/raw/Womens_Clothing_E_Commerce_Reviews.csv")
    viz = Visualizer()
    viz.save_all(df)
