from __future__ import annotations

import torch
from torch import Tensor, nn
from transformers import AutoModel


class FrozenEncoderSentimentClassifier(nn.Module):
    """Transformer encoder-only sentiment classifier with optional frozen encoder.

    Self-attention, residual connections, LayerNorm and scaled dot-product
    attention are inherited from the pretrained BERT/DistilBERT encoder. Freezing
    the encoder turns it into a contextual feature extractor and trains only a
    lightweight linear head for efficient offline fine-tuning.
    """

    def __init__(
        self,
        base_model_name: str = "distilbert-base-uncased",
        num_labels: int = 3,
        freeze_encoder: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model_name)
        hidden_size = int(getattr(self.encoder.config, "hidden_size"))
        if freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        else:
            pooled = outputs.last_hidden_state[:, 0]
        return self.classifier(self.dropout(pooled))

    @torch.no_grad()
    def predict_proba(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        return torch.softmax(self.forward(input_ids, attention_mask), dim=-1)