from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def _first_fold(
    dataframe: pd.DataFrame,
    *,
    n_splits: int,
    label_column: str,
    group_column: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_indices, holdout_indices = next(
        splitter.split(
            dataframe,
            y=dataframe[label_column],
            groups=dataframe[group_column],
        )
    )
    return dataframe.iloc[train_indices].copy(), dataframe.iloc[holdout_indices].copy()


def create_splits(
    dataframe: pd.DataFrame,
    *,
    label_column: str = "label",
    group_column: str = "duplicate_group_id",
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    required = {label_column, group_column}
    missing = required.difference(dataframe.columns)
    if missing:
        raise ValueError(f"Missing split columns: {sorted(missing)}")

    train_validation, test = _first_fold(
        dataframe,
        n_splits=10,
        label_column=label_column,
        group_column=group_column,
        seed=seed,
    )
    train, validation = _first_fold(
        train_validation,
        n_splits=9,
        label_column=label_column,
        group_column=group_column,
        seed=seed + 1,
    )

    train_groups = set(train[group_column])
    validation_groups = set(validation[group_column])
    test_groups = set(test[group_column])
    if train_groups & validation_groups or train_groups & test_groups or validation_groups & test_groups:
        raise RuntimeError("Duplicate groups leaked across train/validation/test")

    return {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def save_splits(dataframe: pd.DataFrame, output_dir: str | Path, seed: int = 42) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    splits = create_splits(dataframe, seed=seed)
    dataframe.to_parquet(destination / "dataset.parquet", index=False)
    for name, split in splits.items():
        split.to_parquet(destination / f"{name}.parquet", index=False)
