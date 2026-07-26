from pathlib import Path

import typer

from app.ml.training.datasets.olist.prepare import save_prepared_reviews

app = typer.Typer(no_args_is_help=True)


@app.command()
def main(
    input: Path = typer.Option(..., exists=True, readable=True),
    output: Path = typer.Option(...),
) -> None:
    frame = save_prepared_reviews(input, output)
    typer.echo(f"Prepared {len(frame):,} reviews -> {output}")


if __name__ == "__main__":
    app()
