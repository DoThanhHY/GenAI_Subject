from pathlib import Path

import pandas as pd
import typer
import yaml

from app.ml.training.datasets.olist.split import save_splits

app = typer.Typer(no_args_is_help=True)


@app.command()
def main(config: Path = typer.Option(..., exists=True, readable=True)) -> None:
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    dataset = settings["dataset"]
    split = settings["split"]
    frame = pd.read_parquet(dataset["translated_file"])
    save_splits(frame, dataset["processed_dir"], seed=split["random_seed"])
    typer.echo(f"Saved splits -> {dataset['processed_dir']}")


if __name__ == "__main__":
    app()
