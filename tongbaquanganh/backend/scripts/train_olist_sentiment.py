from pathlib import Path

import typer

from app.ml.training.train import run_training

app = typer.Typer(no_args_is_help=True)


@app.command()
def main(config: Path = typer.Option(..., exists=True, readable=True)) -> None:
    run_training(config)


if __name__ == "__main__":
    app()
