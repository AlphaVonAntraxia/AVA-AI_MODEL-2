AVA-AI — Alpha Von Antaraxia

Experimental Stock Forecasting and Machine Learning System

AVA-AI (Alpha Von Antaraxia AI) is an experimental machine-learning project focused on financial time-series analysis and stock return forecasting.

The project explores how machine-learning models can identify patterns in historical market data, generate return predictions across different time horizons, and evaluate their predictive performance through structured, leakage-conscious testing.

Built as an independent research and engineering project, AVA-AI combines data processing, feature engineering, Random Forest regression, model evaluation, prediction infrastructure, and an interactive application interface.

The goal is not to claim that stock markets can be predicted reliably, but to investigate how well machine-learning models can learn and generalize from historical financial data.

---

Project Overview

AVA-AI currently has two major development stages:

Component| Description| Status
V2| Multi-stock forecasting foundation| Implemented
V2 Model Registry| Model availability and metadata| Implemented
V2 Evaluation| Leakage-conscious walk-forward evaluation| Implemented
Prediction Freshness| Prediction metadata and freshness tracking| Implemented
FastAPI Backend| Prediction-serving infrastructure| Implemented
Frontend| Interactive prediction interface| Implemented
V3| Multi-horizon forecasting experiments| Experimental
V3 Feature Research| Expanded feature engineering and comparisons| Experimental

---

V2 — Multi-Stock Forecasting Foundation

The V2 system established the core forecasting infrastructure.

Dataset

- Historical data covering 503 S&P 500 stock symbols.
- 499 trained V2 models.
- Four symbols had insufficient historical data for model training.
- Historical price and volume information used for feature engineering.

Machine Learning Model

V2 uses Random Forest Regression to estimate next-day stock returns.

The target variable is:

[
R_{t+1}=\frac{Close_{t+1}}{Close_t}-1
]

The model uses 24 engineered features derived from historical price, volume, momentum, moving averages, and volatility information.

Feature Engineering

The original 24 features include:

- Moving averages: MA5, MA20, MA50.
- Price-to-moving-average relationships.
- Historical return lags.
- Rolling return statistics.
- Volatility measurements.
- Volume changes and relative volume.
- RSI (14).
- MACD, MACD signal, and MACD histogram.

Evaluation

The project incorporates five-fold walk-forward evaluation rather than relying exclusively on training-set performance.

Evaluation metrics include:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Fold-level performance.
- Comparison against a naive zero-return baseline.

---

V3 — Multi-Horizon Forecasting

V3 expands the forecasting architecture to investigate predictions across three different time horizons.

Horizon| Forecast target
1-day| Next trading-day return
5-day| Five-trading-day return
20-day| Twenty-trading-day return

The target for a horizon (h) is:

[
R_{t+h}=\frac{Close_{t+h}}{Close_t}-1
]

V3 uses the original V2 features as its baseline and introduces an expanded feature set for experimentation.

Expanded Feature Engineering

Eight additional features were introduced:

1. 10-day return.
2. 20-day return.
3. 30-day return.
4. 40-day return.
5. Volume relative to MA50.
6. MA20 relative to MA50.
7. Normalized MACD.
8. Volatility ratio.

This produces an experimental 32-feature configuration.

Walk-Forward Evaluation

V3 uses five chronological test windows, each containing 60 observations.

Horizon-specific training gaps are applied to reduce target leakage between training and testing periods.

The initial multi-horizon implementation and feature experiments use AAPL as the research dataset.

Initial Baseline Results

Horizon| Model MAE| Naive MAE
1-day| 0.01247| 0.01106
5-day| 0.03740| 0.02976
20-day| 0.08745| 0.06262

These are initial experimental results, not evidence of a profitable forecasting strategy.

The baseline model currently does not outperform the zero-return benchmark on MAE across these three horizons.

Feature Comparison

The 24-feature baseline was compared with the expanded 32-feature model using identical chronological test folds.

The experiment found:

- No consistent improvement in prediction error from the expanded feature set.
- A small improvement in aggregate directional accuracy for the 1-day horizon.
- Slightly worse aggregate error for the 5-day horizon.
- Worse aggregate error and directional accuracy for the 20-day horizon.

Consequently, the expanded feature set has not been promoted as a replacement for the original baseline.

Feature Importance Research

A separate diagnostic was implemented to inspect Random Forest feature importance using training data from the final walk-forward fold.

The experiment indicated that the original V2 features account for most of the model's impurity-based importance across all three horizons.

Feature importance is treated as a diagnostic rather than proof of out-of-sample predictive value.

---

Technology Stack

Technology| Purpose
Python| Core development
Pandas| Data processing
NumPy| Numerical computation
Scikit-learn| Machine learning
Random Forest Regressor| Return forecasting
Joblib| Model serialization
FastAPI| Backend API
Git and GitHub| Version control

---

Research and Engineering Principles

AVA-AI follows several important development principles:

- Chronological evaluation: Testing respects the temporal structure of financial data.
- Leakage awareness: Future target information must not enter model training features.
- Baseline comparison: New models are compared against simple reference approaches.
- Reproducibility: Fixed random seeds and documented evaluation procedures are used.
- Model separation: Experimental V3 models are kept separate from the established V2 model artifacts.
- Evidence-based development: New features are not automatically considered improvements.

---

Current Limitations

AVA-AI remains an experimental forecasting system.

Known limitations include:

- Initial V3 forecasting results do not outperform the naive zero-return baseline.
- V3 multi-horizon research has so far focused on AAPL.
- The expanded feature set has not demonstrated consistent improvements.
- Financial markets are affected by events and variables not represented in the current feature set.
- Historical evaluation does not guarantee future forecasting performance.
- No live-trading profitability has been established.

The system should not be interpreted as a financial advisory service or a proven trading strategy.

---

Future Development Roadmap

Planned research and engineering directions include:

1. Out-of-sample permutation feature importance.
2. Further investigation of feature relevance and redundancy.
3. Improved multi-horizon forecasting performance.
4. Testing across additional stocks and asset classes.
5. Alternative machine-learning architectures.
6. Improved model evaluation and robustness testing.
7. Expansion of the asset universe beyond individual equities.
8. Further development of the prediction interface and backend infrastructure.

These are research directions, not completed capabilities.

---

Project Philosophy

AVA-AI is built around an iterative engineering approach:

Build → Evaluate → Investigate → Improve → Validate

A more complex model is not necessarily a better model. Every proposed improvement must demonstrate measurable value through appropriate testing.

The long-term objective is to develop a more robust, scalable, and scientifically evaluated financial time-series forecasting system.

---

Project: AVA-AI — Alpha Von Antaraxia
Repository: "AVA-AI_MODEL-2" (https://github.com/AlphaVonAntraxia/AVA-AI_MODEL-2)
Development: Independent machine-learning research project
