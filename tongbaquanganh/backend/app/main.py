from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.endpoints import analysis, dashboard, generate, health, reports, sentiment, train
from app.core.config import get_settings

settings = get_settings()

app = FastAPI(title=settings.app_name, version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(health.router, prefix=settings.api_v1_prefix)
app.include_router(
    sentiment.router,
    prefix=f"{settings.api_v1_prefix}/sentiment"
)
app.include_router(
    dashboard.router,
    prefix=f"{settings.api_v1_prefix}/dashboard"
)
app.include_router(
    analysis.router,
    prefix=f"{settings.api_v1_prefix}/analysis"
)
app.include_router(
    reports.router,
    prefix=f"{settings.api_v1_prefix}/reports"
)
app.include_router(
    train.router,
    prefix=f"{settings.api_v1_prefix}/train"
)
app.include_router(
    generate.router,
    prefix=f"{settings.api_v1_prefix}/generate"
)
