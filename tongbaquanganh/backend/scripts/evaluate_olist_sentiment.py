from pathlib import Path
import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import typer

app = typer.Typer(no_args_is_help=True)


@app.command()
def main(
    test_file: Path = typer.Option(..., exists=True, readable=True),
    model_path: Path = typer.Option(..., exists=True),
    output_dir: Path = typer.Option("models/english-sentiment/evaluate")
):
    """
    Evaluate trained sentiment model on test set.
    Outputs metrics JSON and confusion matrix image.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load test dataset
    df_test = pd.read_parquet(test_file)
    texts = df_test["text_en"].tolist()
    true_labels = df_test["label"].tolist()

    # 2. Load trained DistilBERT model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    classifier = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=-1  # CPU/MPS, transformer sẽ tự chọn MPS nếu trên Mac M
    )

    # 3. Predict batch
    batch_size = 16
    pred_labels = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        batch_preds = classifier(batch_texts)
        batch_labels = [p["label"].lower() for p in batch_preds]
        pred_labels.extend(batch_labels)

    # 4. Compute metrics
    acc = accuracy_score(true_labels, pred_labels)
    macro_f1 = f1_score(true_labels, pred_labels, average="macro")
    weighted_f1 = f1_score(true_labels, pred_labels, average="weighted")

    cm = confusion_matrix(true_labels, pred_labels, labels=["negative","neutral","positive"])
    report = classification_report(true_labels, pred_labels, target_names=["negative","neutral","positive"])

    print("Accuracy:", acc)
    print("Macro F1:", macro_f1)
    print("Weighted F1:", weighted_f1)
    print("Confusion Matrix:\n", cm)
    print("\nClassification Report:\n", report)

    # 5. Save metrics JSON
    metrics = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "confusion_matrix": cm.tolist(),
        "classification_report": report
    }
    metrics_file = output_dir / "metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_file}")

    # 6. Plot confusion matrix
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["negative","neutral","positive"], yticklabels=["negative","neutral","positive"])
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.title("Confusion Matrix")
    cm_file = output_dir / "confusion_matrix.png"
    plt.savefig(cm_file, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {cm_file}")


if __name__ == "__main__":
    app()

# python scripts/evaluate_olist_sentiment.py \
#   --test-file ../data/processed/olist_sentiment_en/test.parquet \
#   --model-path ../models/english-sentiment/v1 \
#   --output-dir ../models/english-sentiment/evaluate