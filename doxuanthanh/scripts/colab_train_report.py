"""
Google Colab Notebook: Train DistilGPT-2 Report Generation
===========================================================
Copy each CELL block into a separate Colab cell and run sequentially.

Prerequisite: report_pairs.json must be uploaded first.
"""

# ============================================================
# CELL 1: Install dependencies
# ============================================================
!pip install -q transformers datasets accelerate torch nltk

# ============================================================
# CELL 2: Upload report_pairs.json
# ============================================================
from google.colab import files
print("Please upload report_pairs.json")
files.upload()

!ls -la *.json

# ============================================================
# CELL 3: Check GPU
# ============================================================
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ============================================================
# CELL 4: Load and prepare data
# ============================================================
import json

with open("report_pairs.json", "r") as f:
    pairs = json.load(f)

print(f"Loaded {len(pairs)} pairs")

# Build prompt-completion format
# Format: "Stats: {stats_json} Report: {report_text}"
def format_input(pair):
    stats = pair["stats"]
    stats_str = (
        f"total_revenue ${stats['total_revenue']}, "
        f"top_product {stats['top_product']}, "
        f"trend {stats['trend']}, "
        f"avg_rating {stats['avg_rating']}, "
        f"total_orders {stats['total_orders']}, "
        f"positive_pct {stats['positive_pct']}%, "
        f"negative_pct {stats['negative_pct']}%"
    )
    return f"Stats: {stats_str}\nReport: {pair['report']}"

texts = [format_input(p) for p in pairs]

# Split train/val
from sklearn.model_selection import train_test_split
train_texts, val_texts = train_test_split(texts, test_size=0.1, random_state=42)

print(f"Train: {len(train_texts)}, Val: {len(val_texts)}")
print(f"\nSample:\n{train_texts[0]}")

# ============================================================
# CELL 5: Tokenize with GPT-2 tokenizer
# ============================================================
from transformers import AutoTokenizer

MODEL_NAME = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token  # GPT-2 doesn't have a pad token

def tokenize_fn(texts):
    return tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors=None
    )

train_encodings = tokenize_fn(train_texts)
val_encodings = tokenize_fn(val_texts)

from datasets import Dataset

train_dataset = Dataset.from_dict({
    "input_ids": train_encodings["input_ids"],
    "attention_mask": train_encodings["attention_mask"],
})
val_dataset = Dataset.from_dict({
    "input_ids": val_encodings["input_ids"],
    "attention_mask": val_encodings["attention_mask"],
})

# Set labels = input_ids for causal LM
train_dataset = train_dataset.map(lambda x: {"labels": x["input_ids"]})
val_dataset = val_dataset.map(lambda x: {"labels": x["input_ids"]})

print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

# ============================================================
# CELL 6: Load DistilGPT-2 model
# ============================================================
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.config.pad_token_id = tokenizer.eos_token_id

print(f"Model parameters: {model.num_parameters():,}")

# ============================================================
# CELL 7: Setup training arguments
# ============================================================
from transformers import TrainingArguments, Trainer

training_args = TrainingArguments(
    output_dir="./distilgpt2-report-results",
    num_train_epochs=5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=50,
    learning_rate=3e-5,
    weight_decay=0.01,
    warmup_ratio=0.1,
    fp16=True,
    report_to="none",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
)

# ============================================================
# CELL 8: Train!
# ============================================================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
)

trainer.train()

# ============================================================
# CELL 9: Evaluate – generate sample reports
# ============================================================
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

test_inputs = [
    "Stats: total_revenue $2.5M, top_product Dresses, trend up 20%, avg_rating 4.3, total_orders 5200, positive_pct 88%, negative_pct 4%\nReport:",
    "Stats: total_revenue $0.8M, top_product Jackets, trend down 8%, avg_rating 3.1, total_orders 1200, positive_pct 45%, negative_pct 32%\nReport:",
    "Stats: total_revenue $1.5M, top_product Activewear, trend up 5%, avg_rating 4.0, total_orders 3100, positive_pct 72%, negative_pct 10%\nReport:",
]

print("\n=== Generated Reports ===\n")
for input_text in test_inputs:
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=100).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Extract only the Report: part
    if "Report:" in generated:
        report = generated.split("Report:")[-1].strip()
    else:
        report = generated

    print(f"Input stats →")
    print(f"Generated: {report}")
    print("-" * 60)

# ============================================================
# CELL 10: BLEU score evaluation
# ============================================================
import nltk
nltk.download("punkt_tab", quiet=True)
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import numpy as np

smoothie = SmoothingFunction().method4

bleu_scores = []
for i, pair in enumerate(pairs[:100]):  # Evaluate on first 100
    stats = pair["stats"]
    stats_str = (
        f"total_revenue ${stats['total_revenue']}, "
        f"top_product {stats['top_product']}, "
        f"trend {stats['trend']}, "
        f"avg_rating {stats['avg_rating']}, "
        f"total_orders {stats['total_orders']}"
    )
    input_text = f"Stats: {stats_str}\nReport:"
    reference = pair["report"]

    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=100).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "Report:" in generated:
        generated_report = generated.split("Report:")[-1].strip()
    else:
        generated_report = generated

    try:
        ref_tokens = nltk.word_tokenize(reference.lower())
        gen_tokens = nltk.word_tokenize(generated_report.lower())
        bleu = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=smoothie)
        bleu_scores.append(bleu)
    except:
        pass

if bleu_scores:
    print(f"\n=== BLEU Scores (first 100 samples) ===")
    print(f"Mean BLEU: {np.mean(bleu_scores):.4f}")
    print(f"Median BLEU: {np.median(bleu_scores):.4f}")
    print(f"Min: {np.min(bleu_scores):.4f}, Max: {np.max(bleu_scores):.4f}")

# ============================================================
# CELL 11: Save model to Google Drive
# ============================================================
from google.colab import drive
drive.mount('/content/drive')

SAVE_PATH = "/content/drive/MyDrive/distilgpt2-report-final"
model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
print(f"Model saved to: {SAVE_PATH}")

# ============================================================
# CELL 12: Download as zip backup
# ============================================================
!zip -r distilgpt2-report.zip /content/distilgpt2-report-results/
files.download("distilgpt2-report.zip")
print("Download complete!")
