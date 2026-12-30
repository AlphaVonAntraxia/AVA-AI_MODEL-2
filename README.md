# AVA-AI | Model 2

### Experimental Machine Learning Platform for Financial Time-Series Forecasting

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)

![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)

![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)

![Status](https://img.shields.io/badge/Status-Active%20Research-blue)

![Models](https://img.shields.io/badge/V2-499%20Trained%20Models-blue)

**Developer:** Aryan Shyamu Sahani

AVA (Alpha Von Antaraxia) is an independently developed experimental machine learning project investigating the application of statistical learning, feature engineering and chronological validation to financial time-series forecasting.

The project combines data acquisition, machine learning, quantitative evaluation, backend engineering and frontend development into an integrated forecasting platform.

Rather than assuming that increasingly complex models necessarily produce better predictions, AVA-AI investigates whether engineered features and machine learning algorithms provide measurable improvements over simple forecasting baselines.

---

## 1. Project at a Glance

| Component | Implementation |
|---|---|
| Historical data universe | 503 stock symbols |
| V2 trained models | 499 |
| Primary algorithm | Random Forest Regression |
| V2 input features | 24 |
| V3 experimental features | 24 vs. 32 |
| V2 forecasting horizon | Next trading day |
| V3 experimental horizons | 1, 5 and 20 trading days |
| Evaluation methodology | Walk-forward validation |
| Evaluation metrics | MAE, RMSE and directional accuracy |
| Market data provider | Twelve Data |
| Backend | FastAPI |
| Frontend | HTML, CSS and JavaScript |
| Application status | Functional local prototype |

---

## 2. Development History

| Period | Milestone |
|---|---|
| Septemberâ€“December 2025 | Development of the original AVA-AI Model 1 |
| April 2026 | Local development of Model 2 began |
| September 2026 | Model 2 uploaded to GitHub |
| 2026 â€” V2 | Expanded historical data coverage, feature engineering, model training and evaluation |
| 2026 â€” V3 | Experimental multi-horizon forecasting and feature-set comparison |
| December 2026 | Research visualization, application verification and technical documentation |

The project remains under active development.

---

## 3. System Architecture

![AVA-AI System Architecture](docs/graphs/system_architecture.png)

*Conceptual architecture showing the V2 application pipeline and the separate V3 experimental research pipeline.*

The system is organized into several interconnected components:

- Market data acquisition and preprocessing.

- Financial time-series feature engineering.

- Stock-specific model training and storage.

- Chronological model evaluation.

- Prediction availability and data freshness monitoring.

- REST API and interactive frontend.

- Experimental multi-horizon forecasting.

V2 powers the current application. V3 remains a separate research pipeline and is not yet integrated into the application frontend.

---

## 4. Application Demonstration

### Recent-data inference

![AVA-AI Dashboard](docs/screenshots/dashboard_current.png)

The dashboard supports stock selection, model inference, backend connectivity monitoring, model metadata and historical data freshness reporting.

### Stale-data detection

![AVA-AI Stale Data Detection](docs/screenshots/dashboard_stale.png)

The application identifies outdated historical data and displays a warning to the user.

These screenshots demonstrate functional local inference and freshness reporting. They do not establish predictive accuracy or trading profitability.

---

## 5. V2 â€” Baseline Forecasting System

V2 implements stock-specific Random Forest regression models for next-trading-day return forecasting.

### Dataset

The historical data universe contains 503 stock symbols, with 499 successfully trained models. Four symbols were excluded from model training because of insufficient historical data.

Historical observations include:

- Open price

- High price

- Low price

- Close price

- Trading volume

### Forecasting Target

The model predicts the relative change in closing price between the current observation and the next trading day.

```text

Return(t+1) = Close(t+1) / Close(t) - 1

```

Predicting returns instead of absolute prices provides a more comparable target across securities with different price levels.

### Feature Engineering

V2 uses 24 engineered features derived from historical market observations.

Feature categories include:

| Category | Examples |
|---|---|
| Trend | Moving averages and price-to-average relationships |
| Momentum | Historical return lags and RSI |
| Volatility | Rolling return statistics |
| Volume | Volume changes and relative volume |
| Technical indicators | MACD, signal line and histogram |

### Model Evaluation

Models are evaluated using chronological walk-forward validation rather than randomized train-test splitting.

Evaluation includes:

- Mean Absolute Error (MAE)

- Root Mean Squared Error (RMSE)

- Comparison against a zero-return naive baseline

The evaluation pipeline is designed to investigate whether the trained models improve upon simple forecasting assumptions.

The original V2 research snapshot is associated with commit `74005ba`.

---

## 6. V3 â€” Experimental Multi-Horizon Forecasting

V3 extends the research pipeline to investigate two questions:

1. How does forecasting performance change across different prediction horizons?

2. Does increasing the number of engineered features improve out-of-sample performance?

### Experimental Configuration

| Parameter | Configuration |
|---|---|
| Experimental security | Apple (AAPL) |
| Algorithm | Random Forest Regression |
| Forecasting horizons | 1, 5 and 20 trading days |
| Baseline feature set | 24 features |
| Expanded feature set | 32 features |
| Chronological folds | 5 |
| Test observations per fold | 60 |
| Total test observations per configuration | 300 |
| Naive baseline | Zero predicted return |

The forecasting target is generalized to:

```text

Return(t+h) = Close(t+h) / Close(t) - 1

```

Where `h` represents the forecasting horizon.

The expanded feature set incorporates additional historical returns, moving-average relationships, volume indicators and normalized technical indicators.

---

## 7. Walk-Forward Validation

![Walk Forward Validation](docs/graphs/v3_walk_forward_validation.png)

Walk-forward validation preserves the temporal ordering of financial observations.

The training window expands across successive folds, while evaluation takes place on subsequent observations.

The diagram illustrates the one-day experimental configuration. Longer forecasting horizons require appropriate separation between training and testing observations to reduce the risk of target leakage.

This methodology is intended to provide a more realistic assessment than randomly mixing historical observations.

---

## 8. Experimental Results

### Mean Absolute Error

![V3 MAE Comparison](docs/graphs/v3_mae_comparison.png)

Lower MAE indicates smaller average absolute forecasting error.

| Horizon | Baseline 24 | Expanded 32 | Naive |
|---|---:|---:|---:|
| 1 day | 1.2471% | 1.2502% | 1.1057% |
| 5 days | 3.7397% | 3.7981% | 2.9761% |
| 20 days | 8.7448% | 8.8829% | 6.2624% |

### Root Mean Squared Error

| Horizon | Baseline 24 | Expanded 32 | Naive |
|---|---:|---:|---:|
| 1 day | 1.7051% | 1.7047% | 1.5634% |
| 5 days | 4.6822% | 4.7395% | 3.8260% |
| 20 days | 10.3354% | 10.4307% | 7.3970% |

Error values are expressed in percentage points of return.

### Directional Accuracy

![Directional Accuracy](docs/graphs/v3_directional_accuracy.png)

| Horizon | Baseline 24 | Expanded 32 |
|---|---:|---:|
| 1 day | 47.00% | 49.67% |
| 5 days | 42.67% | 43.33% |
| 20 days | 41.00% | 31.33% |

The 50% line in the visualization is a reference level, not an independently evaluated directional forecasting baseline.

---

## 9. Feature Importance Analysis

![V3 Feature Importance](docs/graphs/v3_feature_importance.png)

Feature importance analysis investigates which engineered variables contribute most strongly to the fitted Random Forest model.

The visualization represents the expanded 32-feature, one-day forecasting configuration for the fifth fold.

Impurity-based feature importance is used as a diagnostic tool. It does not establish causal relationships or demonstrate out-of-sample predictive value.

---

## 10. Performance Across Validation Folds

![Fold Performance](docs/graphs/v3_fold_performance.png)

The fold-level analysis examines changes in forecasting error across chronological evaluation windows.

Performance varies across folds, illustrating the difficulty of maintaining consistent forecasting accuracy across changing market conditions.

Each horizon uses its own vertical scale in the visualization.

---

## 11. Research Findings

The V3 experiments produced several important observations:

- Increasing the feature count from 24 to 32 did not consistently improve forecasting performance.

- The 24-feature configuration achieved lower MAE across all three forecasting horizons.

- The expanded feature set produced modest directional accuracy improvements at the one-day and five-day horizons.

- Directional accuracy deteriorated substantially for the expanded feature set at the 20-day horizon.

- Both Random Forest configurations recorded higher MAE and RMSE than the zero-return naive baseline across all evaluated horizons.

Consequently, the expanded feature configuration was not promoted as a replacement for the baseline model.

These findings highlight the importance of baseline comparisons, experimental validation and critical evaluation rather than relying on model complexity alone.

---

## 12. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and research pipeline |
| Pandas | Time-series processing |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and evaluation |
| Joblib | Model serialization |
| FastAPI | REST API |
| Uvicorn | ASGI application server |
| Twelve Data | Historical market data acquisition |
| Matplotlib | Research visualization |
| HTML, CSS, JavaScript | Application frontend |
| Git and GitHub | Version control |

---

## 13. Repository Structure

```text

AVA-AI_MODEL-2/

|

|-- backend/

|   |-- main.py

|   |-- prediction_service.py

|   |-- data/

|       |-- market_data.py

|       |-- download_universe.py

|       |-- universe/

|

|-- models/

|   |-- train_model.py

|   |-- predict.py

|   |-- evaluate_models.py

|   |-- registry.py

|   |-- availability.py

|   |-- train_v3.py

|   |-- v3_features.py

|   |-- v3_forecasting.py

|   |-- compare_v3_features.py

|   |-- diagnose_v3_importance.py

|   |-- diagnose_v3_permutation.py

|

|-- data/

|-- notebooks/

|-- tests/

|

|-- frontend/

|   |-- index.html

|

|-- docs/

|   |-- graphs/

|   |-- screenshots/

|   |-- BASE_MODEL.md

|

|-- requirements.txt

|-- README.md

```

Research visualization scripts are also available at the repository root.

---

## 14. Running the Application Locally

### Clone the repository

```bash

git clone https://github.com/AlphaVonAntraxia/AVA-AI_MODEL-2.git

cd AVA-AI_MODEL-2

```

### Create a virtual environment

Windows PowerShell:

```powershell

python -m venv .venv

.\.venv\\Scripts\\Activate.ps1

```

### Install dependencies

```bash

python -m pip install -r requirements.txt

```

Python 3.14.11 was used for the December 2026 local application verification.

### Configure market data access

Create a local `.env` file if downloading new market data:

```text

TWELVE_DATA_API_KEY=your_api_key_here

```

Never commit API credentials to version control.

### Start the backend

```bash

python -m uvicorn backend.main:app --reload

```

Backend:

```text

http://127.0.0.1:8000

```

Interactive API documentation:

```text

http://127.0.0.1:8000/docs

```

### Start the frontend

In a separate terminal:

```bash

python -m http.server 5500 --bind 127.0.0.1 --directory frontend

```

Open:

```text

http://127.0.0.1:5500

```

Inference requires the corresponding historical data and trained model artifacts to be available locally.

### Optional: Research visualizations

Install Matplotlib:

```bash

python -m pip install matplotlib

```

The visualization scripts can be executed using Python when their corresponding evaluation datasets are available.

---

## 15. API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API status |
| GET | `/stocks` | Stock universe |
| GET | `/stocks/search?q=AAPL` | Stock search |
| GET | `/predict/AAPL` | Generate a prediction |
| GET | `/stocks/AAPL/availability` | Prediction availability |
| GET | `/stocks/AAPL/data-status` | Historical data status |
| GET | `/stocks/coverage` | Dataset coverage |

Prediction responses include the ticker, predicted return, model version, prediction horizon and data freshness information.

---

## 16. Research Limitations

AVA-AI is an experimental research and educational system.

Current limitations include:

- Financial markets are noisy and non-stationary.

- Historical relationships may not persist in future market conditions.

- V3 feature-comparison results currently cover only AAPL.

- Random Forest models have not demonstrated consistent superiority over the naive baseline.

- Transaction costs, slippage and execution constraints are not incorporated into the reported forecasting experiments.

- Data freshness does not guarantee that the latest daily candle is complete.

- Updating historical data can change experimental reproducibility unless original dataset snapshots are preserved.

- The system does not establish profitable trading performance.

---

## 17. Future Research and Development

Potential directions include:

- Expanding V3 evaluation across additional securities.

- Comparing alternative statistical and machine learning algorithms.

- Investigating market-regime-dependent forecasting.

- Improving feature selection and permutation-based diagnostics.

- Developing uncertainty estimates and prediction intervals.

- Separating immutable research datasets from refreshed inference datasets.

- Improving automated testing and reproducibility.

- Integrating validated multi-horizon models into the application.

Future models will be evaluated against appropriate baselines before being promoted into the application.

---

## 18. Developer

**Aryan Shyamu Sahani**

Independent student developer exploring machine learning, artificial intelligence, computational systems and software engineering.

GitHub: [AlphaVonAntraxia](https://github.com/AlphaVonAntraxia)

---

## Disclaimer

AVA-AI is developed for educational and experimental research purposes. Its predictions are inherently uncertain and should not be interpreted as investment recommendations, guaranteed future returns or financial advice.
