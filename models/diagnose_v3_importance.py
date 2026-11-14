
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from models.train_model import FEATURE_COLUMNS
from models.v3_forecasting import HORIZONS, get_v3_folds
from models.v3_features import (
    V3_ADDITIONAL_FEATURES,
    V3_FEATURE_COLUMNS,
    build_v3_expanded_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "v3_feature_importance.csv"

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


def diagnose_horizon(horizon_name, horizon_days):
    data = build_v3_expanded_dataset(
        ticker="AAPL",
        horizon=horizon_days,
    )

    X = data[V3_FEATURE_COLUMNS]
    y = data["target_return"]

    # Use the final walk-forward fold's training data only.
    train_end, test_start, test_end = get_v3_folds(
        horizon_name
    )[-1]

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    model = create_model()
    model.fit(X_train, y_train)

    results = pd.DataFrame({
        "feature": V3_FEATURE_COLUMNS,
        "importance": model.feature_importances_,
    })

    results["feature_group"] = results["feature"].apply(
        lambda feature: (
            "V3_additional"
            if feature in V3_ADDITIONAL_FEATURES
            else "V2_original"
        )
    )

    results["horizon"] = horizon_name
    results["train_rows"] = len(X_train)
    results["fold"] = 5

    return results.sort_values(
        "importance",
        ascending=False,
    )


def main():
    all_results = []

    for horizon_name, horizon_days in HORIZONS.items():
        print(f"\n=== {horizon_name} feature importance ===")

        results = diagnose_horizon(
            horizon_name,
            horizon_days,
        )

        all_results.append(results)

        print(
            results[
                ["feature", "feature_group", "importance"]
            ].to_string(
                index=False,
                formatters={
                    "importance": lambda value: f"{value:.6f}"
                },
            )
        )

        group_totals = (
            results.groupby("feature_group")["importance"]
            .sum()
        )

        print("\nImportance by feature group:")
        print(group_totals.to_string())

    combined = pd.concat(
        all_results,
        ignore_index=True,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\n=== Diagnostic completed ===")
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
