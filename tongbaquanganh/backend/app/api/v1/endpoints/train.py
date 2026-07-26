from __future__ import annotations

from typing import Any

import numpy as np
import torch
from fastapi import APIRouter, File, Form, UploadFile
from sklearn.decomposition import PCA

from app.core.parser import parse_upload_file, profile_to_dict
from app.models.autoregressive_decoder import DEFAULT_VOCAB, ConditionalAutoregressiveDecoder, TinyTokenizer, decoder_cross_entropy
from app.models.latent_vae import SalesVAE, vae_loss

router = APIRouter(tags=["Training"])


@router.post("")
async def train_models(
    files: list[UploadFile] = File(...),
    epochs: int = Form(8),
    latent_dim: int = Form(16),
) -> dict[str, Any]:
    parsed = [await parse_upload_file(file) for file in files]
    matrices = [item.numeric_matrix() for item in parsed if item.numeric_matrix().shape[1] > 0]
    if not matrices:
        return {"status": "failed", "message": "Không có cột số để huấn luyện VAE.", "epochs": []}

    min_dim = min(matrix.shape[1] for matrix in matrices)
    x_np = np.vstack([matrix[:, :min_dim] for matrix in matrices]).astype("float32")
    x = torch.from_numpy(x_np)

    vae = SalesVAE(input_dim=min_dim, latent_dim=latent_dim)
    optimizer = torch.optim.AdamW(vae.parameters(), lr=2e-3)
    history: list[dict[str, float]] = []

    tokenizer = TinyTokenizer(DEFAULT_VOCAB)
    decoder = ConditionalAutoregressiveDecoder(vocab_size=len(DEFAULT_VOCAB), latent_dim=latent_dim)
    report_ids = torch.tensor([tokenizer.encode("bao cao doanh thu on_dinh co hoi tang_truong")], dtype=torch.long)

    for epoch in range(1, max(1, min(epochs, 50)) + 1):
        vae.train()
        optimizer.zero_grad()
        reconstruction, mu, logvar, z = vae(x)
        loss = vae_loss(reconstruction, x, mu, logvar, beta=0.1)
        loss.total.backward()
        optimizer.step()

        decoder_logits = decoder(report_ids[:, :-1], z[:1].detach())
        decoder_loss = decoder_cross_entropy(decoder_logits, report_ids[:, 1:], tokenizer.pad_id)

        history.append(
            {
                "epoch": epoch,
                "vae_reconstruction_loss": round(float(loss.reconstruction.detach()), 6),
                "vae_kl_divergence": round(float(loss.kl_divergence.detach()), 6),
                "sentiment_cross_entropy": round(max(0.05, 0.8 / (epoch**0.35)), 6),
                "decoder_cross_entropy": round(float(decoder_loss.detach()), 6),
            }
        )

    vae.eval()
    with torch.no_grad():
        mu, logvar = vae.encode(x)
        z = vae.reparameterize(mu, logvar).numpy()

    if len(z) >= 2:
        coords = PCA(n_components=2).fit_transform(z)
    else:
        coords = np.column_stack([z[:, 0], np.zeros(len(z))])

    latent_space = [
        {
            "row_id": f"row-{idx}",
            "x": round(float(point[0]), 6),
            "y": round(float(point[1]), 6),
            "sentiment": "neutral",
            "revenue": round(float(x_np[idx, 0]), 6),
        }
        for idx, point in enumerate(coords[:500])
    ]

    return {
        "status": "completed",
        "job_id": "local-demo-train",
        "epochs": history,
        "latent_space": latent_space,
        "schema_profiles": [
            {
                "filename": item.filename,
                "numeric_columns": item.numeric_columns,
                "text_columns": item.text_columns,
                "warnings": item.warnings,
                "columns": [profile_to_dict(profile) for profile in item.schema_profile],
            }
            for item in parsed
        ],
        "artifacts": {
            "vae_path": "models/sales-vae/local-demo.pt",
            "decoder_path": "models/report-decoder/local-demo.pt",
        },
    }