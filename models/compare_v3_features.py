
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from models.train_model import FEATURE_COLUMNS
from models.v3_forecasting import HORIZONS, get_v3_folds, get_horizon_dataset
from models.v3_features import (
    V3_FEATURE_COLUMNS,
    build_v3_expanded_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "data"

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


def evaluate_feature_set(X, y, horizon_name, feature_set_name):
    fold_predictions = []
    fold_actuals = []
    fold_results = []

    for fold_number, (train_end, test_start, test_end) in enumerate(
        get_v3_folds(horizon_name),
        start=1,
    ):
        if test_end > len(X):
            raise ValueError(
                f"{horizon_name}: fold {fold_number} exceeds dataset."
            )

        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]

        X_test = X.iloc[test_start:test_end]
        y_test = y.iloc[test_start:test_end]

        model = create_model()
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        fold_mae = mean_absolute_error(y_test, predictions)
        fold_rmse = mean_squared_error(y_test, predictions) ** 0.5

        directional_accuracy = (
            (pd.Series(predictions).apply(lambda value: 1 if value > 0 else -1)
             == y_test.reset_index(drop=True).apply(
                 lambda value: 1 if value > 0 else -1
             )).mean()
        )

        fold_results.append({
            "feature_set": feature_set_name,
            "horizon": horizon_name,
            "fold": fold_number,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "MAE": fold_mae,
            "RMSE": fold_rmse,
            "directional_accuracy": directional_accuracy,
        })

        fold_predictions.extend(predictions)
        fold_actuals.extend(y_test.tolist())

    actuals = pd.Series(fold_actuals)
    predictions = pd.Series(fold_predictions)
    naive_predictions = pd.Series([0.0] * len(actuals))

    summary = {
        "feature_set": feature_set_name,
        "horizon": horizon_name,
        "feature_count": X.shape[1],
        "total_test_rows": len(actuals),
        "MAE": mean_absolute_error(actuals, predictions),
        "RMSE": mean_squared_error(actuals, predictions) ** 0.5,
        "naive_MAE": mean_absolute_error(actuals, naive_predictions),
        "naive_RMSE": mean_squared_error(actuals, naive_predictions) ** 0.5,
        "directional_accuracy": (
            (predictions.apply(lambda value: 1 if value > 0 else -1)
             == actuals.apply(lambda value: 1 if value > 0 else -1)).mean()
        ),
    }

    return summary, fold_results


def main():
    all_summaries = []
    all_fold_results = []

    for horizon_name, horizon_days in HORIZONS.items():
        print(f"\n=== AAPL {horizon_name} comparison ===")

        baseline_data = get_horizon_dataset("AAPL", horizon_name)
        expanded_data = build_v3_expanded_dataset("AAPL", horizon_days)

        if not baseline_data.index.equals(expanded_data.index):
            raise ValueError(
                f"{horizon_name}: baseline and expanded dates do not match."
            )

        baseline_summary, baseline_folds = evaluate_feature_set(
            baseline_data[FEATURE_COLUMNS],
            baseline_data["target_return"],
            horizon_name,
            "baseline_24",
        )

        expanded_summary, expanded_folds = evaluate_feature_set(
            expanded_data[V3_FEATURE_COLUMNS],
            expanded_data["target_return"],
            horizon_name,
            "expanded_32",
        )

        all_summaries.extend([
            baseline_summary,
            expanded_summary,
        ])

        all_fold_results.extend(
            baseline_folds + expanded_folds
        )

        print("\nAggregate results:")
        print(pd.DataFrame([
            baseline_summary,
            expanded_summary,
        ]).to_string(index=False))

    summary_path = RESULTS_DIR / "v3_feature_comparison_summary.csv"
    folds_path = RESULTS_DIR / "v3_feature_comparison_folds.csv"

    pd.DataFrame(all_summaries).to_csv(summary_path, index=False)
    pd.DataFrame(all_fold_results).to_csv(folds_path, index=False)

    print("\n=== Comparison completed ===")
    print(f"Summary: {summary_path}")
    print(f"Fold results: {folds_path}")


if __name__ == "__main__":
    main()
