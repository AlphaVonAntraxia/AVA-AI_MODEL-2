
from pathlib import Path
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from models.v3_forecasting import (
    HORIZONS,
    get_horizon_dataset,
    get_v3_folds,
)
from models.train_model import FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models" / "v3"
METRICS_PATH = PROJECT_ROOT / "data" / "v3_model_training_metrics.csv"
SKIPPED_PATH = PROJECT_ROOT / "data" / "v3_model_training_skipped.csv"

RANDOM_STATE = 42


def create_model():
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def train_v3_ticker(
    ticker: str,
    horizon_name: str,
) -> dict:

    ticker = ticker.upper()

    if horizon_name not in HORIZONS:
        raise ValueError(
            f"Unsupported horizon: {horizon_name}"
        )

    data = get_horizon_dataset(
        ticker=ticker,
        horizon_name=horizon_name,
    )

    X = data[FEATURE_COLUMNS]
    y = data["target_return"]

    fold_predictions = []
    fold_actuals = []

    for train_end, test_start, test_end in get_v3_folds(
        horizon_name
    ):
        if test_end > len(data):
            raise ValueError(
                f"{ticker} {horizon_name}: "
                "fold exceeds available dataset."
            )

        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]

        X_test = X.iloc[test_start:test_end]
        y_test = y.iloc[test_start:test_end]

        model = create_model()
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        fold_predictions.extend(predictions)
        fold_actuals.extend(y_test.tolist())

    predictions = pd.Series(fold_predictions)
    actuals = pd.Series(fold_actuals)

    naive_predictions = pd.Series(
        [0.0] * len(actuals)
    )

    metrics = {
        "ticker": ticker,
        "horizon": horizon_name,
        "horizon_days": HORIZONS[horizon_name],
        "model_MAE": mean_absolute_error(
            actuals,
            predictions,
        ),
        "model_RMSE": mean_squared_error(
            actuals,
            predictions,
        ) ** 0.5,
        "naive_MAE": mean_absolute_error(
            actuals,
            naive_predictions,
        ),
        "naive_RMSE": mean_squared_error(
            actuals,
            naive_predictions,
        ) ** 0.5,
        "directional_accuracy": (
            (predictions.apply(lambda x: 1 if x > 0 else -1)
             == actuals.apply(lambda x: 1 if x > 0 else -1))
            .mean()
        ),
        "folds": len(get_v3_folds(horizon_name)),
        "training_rows": len(data),
    }

    final_model = create_model()
    final_model.fit(X, y)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = (
        MODEL_DIR
        / f"{ticker}_{horizon_name}_random_forest.joblib"
    )

    joblib.dump(
        {
            "model": final_model,
            "ticker": ticker,
            "horizon": horizon_name,
            "horizon_days": HORIZONS[horizon_name],
            "feature_columns": FEATURE_COLUMNS,
            "model_version": "v3",
            "trained_at": datetime.now(timezone.utc).isoformat(),
        },
        model_path,
    )

    metrics["model_file"] = model_path.name

    return metrics


if __name__ == "__main__":
    results = []

    for horizon_name in HORIZONS:
        print(f"\nTraining AAPL — {horizon_name}")

        result = train_v3_ticker(
            ticker="AAPL",
            horizon_name=horizon_name,
        )

        results.append(result)
        print(result)

    pd.DataFrame(results).to_csv(
        PROJECT_ROOT / "data" / "v3_aapl_training_test.csv",
        index=False,
    )

    print("\nAAPL V3 training test completed.")
