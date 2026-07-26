from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter(tags=["Sentiment"])

PROJECT_ROOT = Path(__file__).resolve().parents[5]
MODEL_CANDIDATES = [
    PROJECT_ROOT / "models" / "phobert-sentiment" / "v1",
    PROJECT_ROOT / "models" / "multilingual-sentiment" / "v1",
    PROJECT_ROOT / "models" / "english-sentiment" / "v1",
]
LOW_CONFIDENCE_THRESHOLD = 0.72

_classifier: Any | None = None
_classifier_error: str | None = None


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1)
    allow_llm_fallback: bool = True


class BatchSentimentRequest(BaseModel):
    texts: list[str] = Field(default_factory=list)
    allow_llm_fallback: bool = True


def _load_classifier() -> Any | None:
    """Lazy-load the production sentiment model.

    The upload/analysis flow never trains a model. It only loads an already registered
    local model. If no model exists in the repository, deterministic lexical fallback is
    used so the API remains available for demos and tests.
    """

    global _classifier, _classifier_error
    if _classifier is not None or _classifier_error is not None:
        return _classifier

    model_path = next(
        (candidate for candidate in MODEL_CANDIDATES if (candidate / "config.json").is_file()),
        None,
    )
    if model_path is None:
        _classifier_error = "No registered local sentiment model found"
        return None

    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(model_path), local_files_only=True)
        _classifier = pipeline("text-classification", model=model, tokenizer=tokenizer, device=-1)
        return _classifier
    except Exception as exc:  # pragma: no cover - depends on local model artifacts
        _classifier_error = f"Could not load local sentiment model: {exc}"
        return None


def _lexical_fallback(text: str) -> dict[str, Any]:
    normalized = text.lower()
    positive_terms = {
        "good",
        "great",
        "excellent",
        "fast",
        "love",
        "happy",
        "tốt",
        "hay",
        "nhanh",
        "hài lòng",
        "tuyệt",
        "đẹp",
        "ổn",
    }
    negative_terms = {
        "bad",
        "poor",
        "slow",
        "broken",
        "late",
        "hate",
        "lỗi",
        "chậm",
        "tệ",
        "kém",
        "không hài lòng",
        "hỏng",
    }
    positive_hits = sum(term in normalized for term in positive_terms)
    negative_hits = sum(term in normalized for term in negative_terms)
    if positive_hits > negative_hits:
        return {"label": "positive", "score": min(0.7 + positive_hits * 0.05, 0.9)}
    if negative_hits > positive_hits:
        return {"label": "negative", "score": min(0.7 + negative_hits * 0.05, 0.9)}
    return {"label": "neutral", "score": 0.55}


def _normalize_model_label(label: str) -> str:
    value = label.lower()
    if "neg" in value or value in {"1", "label_0"}:
        return "negative"
    if "neu" in value or value in {"2", "label_1"}:
        return "neutral"
    if "pos" in value or value in {"3", "label_2"}:
        return "positive"
    return value


def predict_one(text: str, *, allow_llm_fallback: bool = True) -> dict[str, Any]:
    classifier = _load_classifier()
    model_source = "registered_local_model"

    if classifier is None:
        raw = _lexical_fallback(text)
        model_source = "deterministic_lexical_fallback"
    else:
        raw_result = classifier(text, truncation=True)
        raw = raw_result[0] if raw_result else {"label": "neutral", "score": 0.0}

    label = _normalize_model_label(str(raw["label"]))
    confidence = float(raw["score"])
    needs_llm = bool(allow_llm_fallback and confidence < LOW_CONFIDENCE_THRESHOLD)

    return {
        "text": text,
        "prediction": label,
        "confidence": round(confidence, 4),
        "source": model_source,
        "cascade": {
            "local_first": True,
            "threshold": LOW_CONFIDENCE_THRESHOLD,
            "needs_llm_review": needs_llm,
            "llm_called": False,
            "note": (
                "Low-confidence samples are queued for the final LLM review/active-learning loop; "
                "upload analysis never retrains the model."
                if needs_llm
                else "Handled by local model/fallback without LLM."
            ),
        },
        "active_learning": {
            "candidate": needs_llm,
            "reason": "low_confidence" if needs_llm else None,
        },
    }


@router.post("/predict")
async def predict_sentiment(payload: SentimentRequest) -> dict[str, Any]:
    return predict_one(payload.text, allow_llm_fallback=payload.allow_llm_fallback)


@router.post("/batch")
async def predict_batch(payload: BatchSentimentRequest) -> dict[str, Any]:
    predictions = [
        predict_one(text, allow_llm_fallback=payload.allow_llm_fallback)
        for text in payload.texts
        if text.strip()
    ]
    low_confidence = [item for item in predictions if item["cascade"]["needs_llm_review"]]
    return {
        "items": predictions,
        "summary": {
            "total": len(predictions),
            "low_confidence": len(low_confidence),
            "local_or_fallback_processed": len(predictions),
            "llm_calls": 0,
            "estimated_llm_savings_ratio": (
                round(1 - len(low_confidence) / len(predictions), 4) if predictions else 1.0
            ),
        },
    }


@router.get("/architecture")
async def sentiment_architecture() -> dict[str, Any]:
    return {
        "design": "cascade",
        "upload_training": False,
        "local_models_checked": [str(path.relative_to(PROJECT_ROOT)) for path in MODEL_CANDIDATES],
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "llm_policy": "Only low-confidence cases are eligible for the final LLM review call.",
        "active_learning": "LLM-corrected cases should be stored and used for periodic offline fine-tuning.",
        "classifier_status": "loaded" if _classifier is not None else ("unavailable" if _classifier_error else "lazy"),
        "classifier_error": _classifier_error,
    }