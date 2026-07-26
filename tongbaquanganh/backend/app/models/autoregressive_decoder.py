from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
DEFAULT_VOCAB = SPECIAL_TOKENS + [
    "bao",
    "cao",
    "doanh",
    "thu",
    "tang",
    "giam",
    "rui",
    "ro",
    "dong",
    "tien",
    "co",
    "hoi",
    "tang_truong",
    "loi",
    "nhuan",
    "khach",
    "hang",
    "tich_cuc",
    "tieu_cuc",
    "on_dinh",
]


@dataclass
class TinyTokenizer:
    vocab: list[str]

    def __post_init__(self) -> None:
        self.token_to_id = {token: idx for idx, token in enumerate(self.vocab)}
        self.id_to_token = {idx: token for idx, token in enumerate(self.vocab)}
        self.pad_id = self.token_to_id["<pad>"]
        self.bos_id = self.token_to_id["<bos>"]
        self.eos_id = self.token_to_id["<eos>"]
        self.unk_id = self.token_to_id["<unk>"]

    def encode(self, text: str) -> list[int]:
        tokens = text.lower().replace(".", " ").replace(",", " ").split()
        return [self.bos_id, *[self.token_to_id.get(token, self.unk_id) for token in tokens], self.eos_id]

    def decode(self, ids: list[int]) -> str:
        tokens = [self.id_to_token.get(idx, "<unk>") for idx in ids]
        return " ".join(token for token in tokens if token not in SPECIAL_TOKENS)


class ConditionalAutoregressiveDecoder(nn.Module):
    """Small causal Transformer decoder conditioned on sales latent vector z.

    During training, conditioning dropout replaces z with a null vector so the
    model learns both p(x|z) and p(x). During inference, classifier-free guidance
    is implemented in logit space:
    logits = logits_uncond + gamma * (logits_cond - logits_uncond).
    """

    def __init__(
        self,
        vocab_size: int,
        latent_dim: int = 16,
        hidden_dim: int = 96,
        num_layers: int = 2,
        num_heads: int = 4,
        max_length: int = 256,
        conditioning_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.max_length = max_length
        self.conditioning_dropout = conditioning_dropout
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.position = nn.Embedding(max_length, hidden_dim)
        self.condition = nn.Linear(latent_dim, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def causal_mask(self, length: int, device: torch.device) -> Tensor:
        return torch.triu(torch.full((length, length), float("-inf"), device=device), diagonal=1)

    def forward(self, token_ids: Tensor, z: Tensor | None = None, force_unconditional: bool = False) -> Tensor:
        batch, length = token_ids.shape
        positions = torch.arange(length, device=token_ids.device).unsqueeze(0).expand(batch, length)
        hidden = self.embedding(token_ids) + self.position(positions)

        if z is not None and not force_unconditional:
            if self.training and random.random() < self.conditioning_dropout:
                z = torch.zeros_like(z)
            hidden = hidden + self.condition(z).unsqueeze(1)

        hidden = self.decoder(hidden, mask=self.causal_mask(length, token_ids.device))
        return self.output(hidden)

    def guided_next_logits(self, token_ids: Tensor, z: Tensor, guidance_scale: float) -> Tensor:
        conditional = self.forward(token_ids, z=z, force_unconditional=False)[:, -1, :]
        unconditional = self.forward(token_ids, z=torch.zeros_like(z), force_unconditional=True)[:, -1, :]
        return unconditional + guidance_scale * (conditional - unconditional)

    @torch.no_grad()
    def generate(
        self,
        z: Tensor,
        tokenizer: TinyTokenizer,
        guidance_scale: float = 1.0,
        max_new_tokens: int = 80,
    ) -> list[int]:
        self.eval()
        token_ids = torch.tensor([[tokenizer.bos_id]], dtype=torch.long, device=z.device)
        for _ in range(max_new_tokens):
            logits = self.guided_next_logits(token_ids, z, guidance_scale)
            next_id = int(torch.argmax(logits, dim=-1).item())
            token_ids = torch.cat(
                [token_ids, torch.tensor([[next_id]], dtype=torch.long, device=z.device)], dim=1
            )
            if next_id == tokenizer.eos_id or token_ids.shape[1] >= self.max_length:
                break
        return token_ids.squeeze(0).tolist()


def decoder_cross_entropy(logits: Tensor, targets: Tensor, pad_id: int = 0) -> Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=pad_id)