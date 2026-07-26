from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def normalized_hash(text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TranslationConfig:
    model_name: str
    source_language: str = "por_Latn"
    target_language: str = "eng_Latn"
    batch_size: int = 16
    max_source_length: int = 256
    max_target_length: int = 256
    device: str = "auto"


class NLLBTranslator:
    def __init__(self, config: TranslationConfig) -> None:
        self.config = config
        self.device = self._resolve_device(config.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name,
            src_lang=config.source_language,
        )
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            config.model_name,
            dtype=dtype,
        ).to(self.device)
        self.model.eval()

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device != "auto":
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @torch.inference_mode()
    def translate_batch(self, texts: list[str]) -> list[str]:
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_source_length,
        ).to(self.device)
        generated = self.model.generate(
            **encoded,
            forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(
                self.config.target_language
            ),
            max_length=self.config.max_target_length,
        )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)

    def translate(self, texts: Iterable[str]) -> list[str]:
        values = list(texts)
        translated: list[str] = []
        for start in range(0, len(values), self.config.batch_size):
            translated.extend(self.translate_batch(values[start : start + self.config.batch_size]))
        return translated


def translate_dataframe(
    dataframe: pd.DataFrame,
    *,
    translator: NLLBTranslator,
    cache_path: str | Path,
    source_column: str = "text_pt",
    output_column: str = "text_en",
) -> pd.DataFrame:
    if source_column not in dataframe.columns:
        raise ValueError(f"Missing source text column: {source_column}")

    cache_file = Path(cache_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if cache_file.exists():
        cache = pd.read_parquet(cache_file)
    else:
        cache = pd.DataFrame(columns=["text_pt_hash", source_column, output_column])

    unique = dataframe[["text_pt_hash", source_column]].drop_duplicates("text_pt_hash")
    missing = unique.loc[~unique["text_pt_hash"].isin(cache["text_pt_hash"])].copy()

    if not missing.empty:
        missing[output_column] = translator.translate(missing[source_column].tolist())
        cache = pd.concat([cache, missing], ignore_index=True).drop_duplicates(
            "text_pt_hash", keep="last"
        )
        cache.to_parquet(cache_file, index=False)

    result = dataframe.drop(columns=[output_column], errors="ignore").merge(
        cache[["text_pt_hash", output_column]],
        on="text_pt_hash",
        how="left",
        validate="many_to_one",
    )
    if result[output_column].isna().any():
        raise RuntimeError("Translation cache does not cover every source text")

    result["text_en_hash"] = result[output_column].map(normalized_hash)
    # Translations can collapse different Portuguese strings into the same English text.
    result["duplicate_group_id"] = result["text_en_hash"]
    return result
