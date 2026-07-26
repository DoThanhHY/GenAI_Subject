from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter(tags=["Reports"])


REFERENCE_SOURCES = [
    {
        "id": "01-week0-project-guidelines",
        "path": ".agents/skills/generative-ai/references/01-week0-project-guidelines.pdf",
        "usage": "Project framing, evaluation requirements, deterministic baseline discipline.",
    },
    {
        "id": "02-week2-learning-theory",
        "path": ".agents/skills/generative-ai/references/02-week2-learning-theory.pdf",
        "usage": "Generalization, train/validation/test split, active-learning retraining loop.",
    },
    {
        "id": "03-week4-transformer",
        "path": ".agents/skills/generative-ai/references/03-week4-transformer.pdf",
        "usage": "Transformer/PhoBERT-style sequence classification for local sentiment inference.",
    },
    {
        "id": "04-week5-vae",
        "path": ".agents/skills/generative-ai/references/04-week5-vae.pdf",
        "usage": "Latent representation mindset for anomaly/novelty exploration notes.",
    },
    {
        "id": "05-week6-autoregressive-models",
        "path": ".agents/skills/generative-ai/references/05-week6-autoregressive-models.pdf",
        "usage": "Final narrative generation with constrained autoregressive LLM call.",
    },
    {
        "id": "06-week8-diffusion",
        "path": ".agents/skills/generative-ai/references/06-week8-diffusion.pdf",
        "usage": "Generative AI comparison and rationale for not using expensive image/generative paths.",
    },
]


class ReportRequest(BaseModel):
    analytics: dict[str, Any] = Field(default_factory=dict)
    sentiment: dict[str, Any] = Field(default_factory=dict)
    call_llm: bool = False


def build_deterministic_report(analytics: dict[str, Any], sentiment: dict[str, Any]) -> str:
    kpis = analytics.get("kpis", [])
    anomalies = analytics.get("anomalies", [])
    detected = analytics.get("detected_columns", {})
    low_confidence = sentiment.get("summary", {}).get("low_confidence", 0)

    lines = [
        "# Báo cáo bán hàng và cảm xúc khách hàng",
        "",
        "## Phương pháp",
        "- Số liệu bán hàng được tính bằng pandas/numpy, không dùng LLM.",
        "- Cảm xúc dùng kiến trúc cascade: model cục bộ xử lý trước, chỉ case confidence thấp mới đủ điều kiện LLM review.",
        "- Upload CSV/XLSX chỉ chạy inference/phân tích; không train lại model.",
        "",
        "## Cột dữ liệu đã nhận diện",
    ]
    for role, column in detected.items():
        if column:
            lines.append(f"- {role}: `{column}`")

    lines.extend(["", "## KPI chính"])
    if kpis:
        for item in kpis:
            lines.append(
                f"- {item.get('label', item.get('key'))}: {item.get('value')} "
                f"({item.get('formula', 'deterministic formula')})"
            )
    else:
        lines.append("- Chưa có KPI vì thiếu cột doanh thu/số lượng/định danh phù hợp.")

    lines.extend(["", "## Anomaly và rủi ro"])
    if anomalies:
        lines.append(f"- Phát hiện {len(anomalies)} điểm bất thường bằng IQR/z-score policy.")
    else:
        lines.append("- Chưa phát hiện anomaly nổi bật hoặc thiếu cột numeric phù hợp.")

    lines.extend(
        [
            "",
            "## Cảm xúc khách hàng",
            f"- Số case confidence thấp cần review cuối: {low_confidence}.",
            "- Các case này là nguồn cho active-learning loop offline định kỳ.",
            "",
            "## References đã dùng",
        ]
    )
    for reference in REFERENCE_SOURCES:
        lines.append(f"- {reference['id']}: {reference['usage']}")

    return "\n".join(lines)


@router.post("/generate")
async def generate_report(payload: ReportRequest) -> dict[str, Any]:
    narrative = build_deterministic_report(payload.analytics, payload.sentiment)

    return {
        "status": "completed",
        "narrative": narrative,
        "references": REFERENCE_SOURCES,
        "llm_policy": {
            "provider_model": "Anthropic Claude 3 Haiku-compatible final writer",
            "prompt_caching_ready": True,
            "system_prompt_static": True,
            "allowed_calls": 1,
            "actual_calls": 0,
            "call_llm_requested": payload.call_llm,
            "note": (
                "Network LLM call is disabled by default in local execution. "
                "If enabled in production, only this final narrative step may call Haiku."
            ),
        },
    }


@router.get("/references")
async def references() -> dict[str, Any]:
    return {"count": len(REFERENCE_SOURCES), "items": REFERENCE_SOURCES}