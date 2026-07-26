# aigen — AI-Generated Sales Analysis

A Streamlit web app that analyzes customer reviews from CSV files using fine-tuned NLP models.

## Features

- **Exploratory Data Analysis** — rating distribution, department breakdown, top products, age/recommendation stats
- **Sentiment Analysis** — classifies reviews as Positive / Neutral / Negative via fine-tuned DistilBERT
- **AI Report Generation** — produces a natural-language sales report via fine-tuned DistilGPT-2
- **Export** — download results as CSV, TXT, or PDF (ReportLab)

## Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| Sentiment Model | DistilBERT (fine-tuned, 3-class) |
| Report Model | DistilGPT-2 (fine-tuned causal LM) |
| Framework | PyTorch + Hugging Face Transformers |
| Data | pandas, numpy |
| Charts | matplotlib, seaborn |
| PDF | ReportLab |
| Training | Google Colab (T4 GPU) |

## Quick Start

```bash
# Clone & install
git clone https://github.com/DoThanhHY/aigen.git
cd aigen
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Run the app
streamlit run app/app.py
```

Open `http://localhost:8501` in your browser.

## Usage

1. Upload a CSV with at least a **`Review Text`** (text) and **`Rating`** (1–5) column.
2. Click **"Run Full Analysis"** to see EDA charts and sentiment results.
3. Click **"Generate Report"** for an AI-written sales summary.
4. Export to CSV / TXT / PDF from the Export tab.

Optional columns used in EDA: `Department Name`, `Class Name`, `Age`, `Recommended IND`.

## Pretrained Models

Download and place in the project root:

- **DistilBERT sentiment** → `./models/distilbert-sentiment/`
  https://drive.google.com/drive/folders/1Pl_Pfovsq1XpF6VHJMu5D6PZckA--jBr

- **DistilGPT-2 report** → `./models/distilgpt2-report/`
  https://drive.google.com/drive/folders/1SNvSMg3o1RV-kgLZn1sf4fgMFoSy6Icq

The app falls back to placeholder/template results if model folders are absent.

## Project Structure

```
aigen/
├── app/
│   └── app.py                         # Streamlit entry point
├── pipeline/
│   ├── data_processor.py              # CSV loading, cleaning, stats
│   ├── sentiment_pipeline.py          # DistilBERT inference
│   ├── report_generator.py            # DistilGPT-2 report generation
│   └── visualization.py               # Matplotlib/Seaborn charts
├── model/
│   ├── DistilBERT.ipynb               # Sentiment model training notebook
│   └── distillv2.ipynb                # Report model training notebook
├── scripts/
│   ├── prepare_dataset.py             # Download & split Kaggle dataset
│   ├── generate_report_pairs.py       # Create synthetic (stats→report) pairs
│   ├── colab_train_sentiment.py       # DistilBERT Colab training script
│   └── colab_train_report.py          # DistilGPT-2 Colab training script
├── requirements.txt
└── README.md
```

## Training

Both models are trained on Google Colab with a T4 GPU:

**Sentiment (DistilBERT):**
```bash
# 1. Prepare data locally
python scripts/prepare_dataset.py
# 2. Open scripts/colab_train_sentiment.py in Colab and run cells
```

**Report Generation (DistilGPT-2):**
```bash
# 1. Generate synthetic training pairs
python scripts/generate_report_pairs.py
# 2. Upload data/processed/report_pairs.json to Colab
# 3. Open scripts/colab_train_report.py in Colab and run cells
```

## Dataset

Trained on the [Womens Clothing E-Commerce Reviews](https://kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) dataset from Kaggle.

## License

MIT
