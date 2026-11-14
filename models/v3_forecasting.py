
from pathlib import Path

import pandas as pd

from models.train_model import (
    FEATURE_COLUMNS,
    build_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

HORIZONS = {
    "1d": 1,
    "5d": 5,
    "20d": 20,
}

TEST_SIZE = 60

TEST_WINDOWS = [
    (131, 191),
    (191, 251),
    (251, 311),
    (311, 371),
    (371, 431),
]


def build_v3_dataset(
    file_path: Path,
    horizon: int,
) -> pd.DataFrame:
    if horizon not in HORIZONS.values():
        raise ValueError(
            f"Unsupported horizon: {horizon}"
        )

    data = build_features(file_path).copy()

    data["target_return"] = (
        data["close"].shift(-horizon)
        / data["close"]
        - 1
    )

    model_data = (
        data[FEATURE_COLUMNS + ["target_return"]]
        .dropna()
        .copy()
    )

    return model_data


def get_horizon_dataset(
    ticker: str,
    horizon_name: str,
) -> pd.DataFrame:
    ticker = ticker.upper()

    if horizon_name not in HORIZONS:
        raise ValueError(
            f"Unsupported horizon: {horizon_name}"
        )

    file_path = DATA_DIR / f"{ticker}_daily.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {file_path}"
        )

    return build_v3_dataset(
        file_path=file_path,
        horizon=HORIZONS[horizon_name],
    )


def get_v3_folds(
    horizon_name: str,
) -> list[tuple[int, int, int]]:
    if horizon_name not in HORIZONS:
        raise ValueError(
            f"Unsupported horizon: {horizon_name}"
        )

    horizon = HORIZONS[horizon_name]

    folds = []

    for test_start, test_end in TEST_WINDOWS:
        train_end = test_start - horizon

        folds.append(
            (train_end, test_start, test_end)
        )

    return folds


def validate_v3_dataset(
    ticker: str,
    horizon_name: str,
) -> dict:
    data = get_horizon_dataset(
        ticker=ticker,
        horizon_name=horizon_name,
    )

    folds = get_v3_folds(horizon_name)

    valid_folds = [
        fold
        for fold in folds
        if fold[2] <= len(data)
    ]

    return {
        "ticker": ticker.upper(),
        "horizon": horizon_name,
        "horizon_days": HORIZONS[horizon_name],
        "usable_rows": len(data),
        "features": len(FEATURE_COLUMNS),
        "folds": len(valid_folds),
        "test_rows_per_fold": TEST_SIZE,
        "purge_gap": HORIZONS[horizon_name],
        "total_test_rows": len(valid_folds) * TEST_SIZE,
    }


if __name__ == "__main__":
    for horizon_name in HORIZONS:
        print(
            validate_v3_dataset(
                ticker="AAPL",
                horizon_name=horizon_name,
            )
        )
