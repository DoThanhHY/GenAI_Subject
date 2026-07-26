from pathlib import Path
import pandas as pd
import typer
import yaml
from tqdm import tqdm

from app.ml.training.datasets.olist.translate import (
    NLLBTranslator,
    TranslationConfig,
    translate_dataframe,
)

app = typer.Typer(no_args_is_help=True)


def translate_dataframe_with_progress(
    frame: pd.DataFrame,
    translator: NLLBTranslator,
    cache_path: str,
    source_column: str,
    output_column: str,
    batch_size: int,
):
    """
    Wrapper cho translate_dataframe có hiển thị progress từng batch
    """
    # Giả sử translate_dataframe trả về dataframe đầy đủ sau khi dịch
    # Lấy số lượng dòng để tính số batch
    total_rows = len(frame)
    n_batches = (total_rows + batch_size - 1) // batch_size

    translated_batches = []

    print(f"Translating {total_rows:,} rows in {n_batches:,} batches...")

    for i in tqdm(range(n_batches), desc="Translating batches", unit="batch"):
        start_idx = i * batch_size
        end_idx = min(start_idx + batch_size, total_rows)
        batch_df = frame.iloc[start_idx:end_idx]

        translated_df = translate_dataframe(
            batch_df,
            translator=translator,
            cache_path=cache_path,
            source_column=source_column,
            output_column=output_column,
        )
        translated_batches.append(translated_df)

    result = pd.concat(translated_batches, ignore_index=True)
    return result


@app.command()
def main(config: Path = typer.Option(..., exists=True, readable=True)) -> None:
    # Load YAML config
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))

    dataset = settings["dataset"]
    translation = settings["translation"]

    # Đọc cleaned dataset parquet
    frame = pd.read_parquet(dataset["cleaned_file"])

    # Khởi tạo translator
    translator = NLLBTranslator(
        TranslationConfig(
            model_name=translation["model_name"],
            source_language=translation["source_language"],
            target_language=translation["target_language"],
            batch_size=translation["batch_size"],
            max_source_length=translation["max_source_length"],
            max_target_length=translation["max_target_length"],
            device=translation["device"],
        )
    )

    # Dịch với progress
    result = translate_dataframe_with_progress(
        frame,
        translator=translator,
        cache_path=translation["cache_file"],
        source_column=dataset["source_text_column"],
        output_column=dataset["training_text_column"],
        batch_size=translation["batch_size"],
    )

    # Tạo thư mục nếu chưa tồn tại
    destination = Path(dataset["translated_file"])
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Lưu kết quả
    result.to_parquet(destination, index=False)

    typer.echo(f"Translated {len(result):,} rows -> {destination}")


if __name__ == "__main__":
    app()