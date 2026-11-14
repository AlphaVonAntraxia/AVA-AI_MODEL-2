from pathlib import Path

import pandas as pd

from models.train_model import (
    FEATURE_COLUMNS as V2_FEATURE_COLUMNS,
    build_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"


V3_ADDITIONAL_FEATURES = [
    "return_10d",
    "return_20d",
    "return_30d",
    "return_40d",
    "volume_vs_MA50",
    "MA20_vs_MA50",
    "normalized_MACD",
    "volatility_ratio",
]


V3_FEATURE_COLUMNS = (
    V2_FEATURE_COLUMNS + V3_ADDITIONAL_FEATURES
)


def build_v3_features(file_path: Path) -> pd.DataFrame:
    data = build_features(file_path).copy()

    # Cumulative historical momentum
    data["return_10d"] = (
        data["close"] / data["close"].shift(10) - 1
    )

    data["return_20d"] = (
        data["close"] / data["close"].shift(20) - 1
    )

    data["return_30d"] = (
        data["close"] / data["close"].shift(30) - 1
    )

    data["return_40d"] = (
        data["close"] / data["close"].shift(40) - 1
    )

    # Relative trading volume
    volume_ma50 = data["volume"].rolling(50).mean()

    data["volume_vs_MA50"] = (
        data["volume"] / volume_ma50 - 1
    )

    # Medium-term trend alignment
    data["MA20_vs_MA50"] = (
        data["MA20"] / data["MA50"] - 1
    )

    # MACD normalized by current price
    data["normalized_MACD"] = (
        data["MACD"] / data["close"]
    )

    # Short-term volatility relative to 20-day volatility
    data["volatility_ratio"] = (
        data["volatility_5"] / data["volatility_20"]
    )

    return data


def build_v3_expanded_dataset(
    ticker: str,
    horizon: int,
) -> pd.DataFrame:
    ticker = ticker.upper()

    file_path = DATA_DIR / f"{ticker}_daily.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {file_path}"
        )

    if horizon not in (1, 5, 20):
        raise ValueError(
            f"Unsupported horizon: {horizon}"
        )

    data = build_v3_features(file_path)

    data["target_return"] = (
        data["close"].shift(-horizon)
        / data["close"]
        - 1
    )

    model_data = (
        data[V3_FEATURE_COLUMNS + ["target_return"]]
        .dropna()
        .copy()
    )

    return model_data