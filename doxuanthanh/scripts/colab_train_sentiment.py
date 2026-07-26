"""
Google Colab Notebook: Train DistilBERT Sentiment Analysis
==========================================================
Copy each CELL block into a separate Colab cell and run sequentially.
"""

# ============================================================
# CELL 1: Install dependencies
# ============================================================
!pip install -q transformers datasets accelerate scikit-learn matplotlib seaborn pandas numpy

# ============================================================
# CELL 2: Upload Kaggle API key + download dataset
# ============================================================
from google.colab import files
files.upload()  # Select kaggle.json from your computer

!mkdir -p ~/.kaggle
!mv kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

!kaggle datasets download -d nicapotato/womens-ecommerce-clothing-reviews
!unzip -q womens-ecommerce-clothing-reviews.zip
!ls -la *.csv

# ============================================================
# CELL 3: Load & prepare data
# ============================================================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

df = pd.read_csv("Womens_Clothing_E_Commerce_Reviews.csv")
print(f"Original shape: {df.shape}")
print(f"Null Review Text: {df['Review Text'].isna().sum()}")

df = df.dropna(subset=["Review Text"])
print(f"After drop null: {df.shape}")

def rating_to_label(r):
    if r <= 2:
        return 0  # Negative
    elif r == 3:
        return 1  # Neutral
    else:
        return 2  # Positive

df["label"] = df["Rating"].apply(rating_to_label)

print("\nLabel distribution:")
print(df["label"].value_counts().sort_index())
print(f"\nLabel percentages:")
print(df["label"].value_counts(normalize=True).sort_index() * 100)

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["Review Text"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print(f"\nTrain: {len(train_texts)}, Validation: {len(val_texts)}")

# ============================================================
# CELL 4: Check GPU
# ============================================================
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ============================================================
# CELL 5: Load DistilBERT model + tokenizer
# ============================================================
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "distilbert-base-uncased"
NUM_LABELS = 3  # Negative=0, Neutral=1, Positive=2

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS
)

print(f"Model loaded: {MODEL_NAME}")
print(f"Parameters: {model.num_parameters():,}")

# ============================================================
# CELL 6: Tokenize datasets
# ============================================================
from datasets import Dataset

def tokenize(texts, labels):
    encodings = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors=None
    )
    return Dataset.from_dict({
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "label": labels
    })

train_dataset = tokenize(train_texts, train_labels)
val_dataset = tokenize(val_texts, val_labels)

print(f"Train dataset size: {len(train_dataset)}")
print(f"Val dataset size: {len(val_dataset)}")

# ============================================================
# CELL 7: Setup training arguments
# ============================================================
from transformers import TrainingArguments, Trainer

training_args = TrainingArguments(
    output_dir="./distilbert-results",
    num_train_epochs=3,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=100,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.1,
    fp16=True,
    report_to="none",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    save_total_limit=2,
)

# ============================================================
# CELL 8: Define compute metrics function
# ============================================================
from sklearn.metrics import accuracy_score, f1_score

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_macro": f1_score(labels, predictions, average="macro"),
    }

# ============================================================
# CELL 9: Train the model!
# ============================================================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

trainer.train()

# ============================================================
# CELL 10: Evaluate on validation set
# ============================================================
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

predictions = trainer.predict(val_dataset)
y_pred = np.argmax(predictions.predictions, axis=1)
y_true = predictions.label_ids

print("\n=== Classification Report ===")
print(classification_report(y_true, y_pred, target_names=["Negative", "Neutral", "Positive"]))

print(f"\nAccuracy: {accuracy_score(y_true, y_pred):.4f}")
print(f"F1 Macro: {f1_score(y_true, y_pred, average='macro'):.4f}")

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Neutral", "Positive"]
)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix - DistilBERT Sentiment")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

# ============================================================
# CELL 11: Plot training loss curve (if logged)
# ============================================================
import json

log_path = "./distilbert-results/checkpoint-*/trainer_state.json"
import glob
try:
    state_file = glob.glob("./distilbert-results/checkpoint-*/trainer_state.json")[-1]
    with open(state_file) as f:
        state = json.load(f)

    logs = state["log_history"]
    steps = [l["step"] for l in logs if "loss" in l]
    losses = [l["loss"] for l in logs if "loss" in l]

    plt.figure(figsize=(10, 5))
    plt.plot(steps, losses)
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.grid(True)
    plt.savefig("loss_curve.png", dpi=150, bbox_inches="tight")
    plt.show()
except:
    print("No loss curve data available")

# ============================================================
# CELL 12: Test inference on sample reviews
# ============================================================
from transformers import pipeline

pipe = pipeline(
    "text-classification",
    model=trainer.model,
    tokenizer=tokenizer,
    device=0 if torch.cuda.is_available() else -1
)

test_samples = [
    "I absolutely love this dress! The fit is perfect and the fabric feels amazing.",
    "The quality is terrible. It fell apart after just one wash. Very disappointed.",
    "It's okay. Nothing special but it serves its purpose. Average product.",
    "Beautiful design and comfortable material. Will buy more colors!",
    "The sizing runs small. Order one size up. Otherwise decent quality.",
    "Worst purchase ever. Don't waste your money.",
    "Pretty good for the price. Not amazing but happy with it.",
    "I get so many compliments when I wear this. Highly recommend!",
]

print("\n=== Inference Test ===")
for text in test_samples:
    result = pipe(text, truncation=True, padding=True, max_length=256)[0]
    label_map = {"LABEL_0": "Negative", "LABEL_1": "Neutral", "LABEL_2": "Positive"}
    sentiment = label_map[result["label"]]
    confidence = result["score"]
    print(f"[{sentiment} ({confidence:.2f})] {text[:60]}...")

# ============================================================
# CELL 13: Save model to Google Drive
# ============================================================
from google.colab import drive
drive.mount('/content/drive')

SAVE_PATH = "/content/drive/MyDrive/distilbert-sentiment-final"
model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
print(f"Model saved to: {SAVE_PATH}")

# ============================================================
# CELL 14: Download as zip (backup)
# ============================================================
from google.colab import files

!zip -r distilbert-sentiment.zip /content/distilbert-results/
files.download("distilbert-sentiment.zip")
print("Download complete!")
