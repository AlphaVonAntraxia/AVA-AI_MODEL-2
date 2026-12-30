AVA-AI_MODEL-2

Machine Learning | Financial Time-Series Forecasting | Quantitative Research

AVA-AI_MODEL-2 is a machine-learning research project focused on financial time-series analysis and stock-price forecasting.

The project explores how historical market data, feature engineering and machine-learning models can be used to investigate patterns in financial markets and generate forecasts across multiple time horizons.

It builds upon the earlier AVA-AI_MODEL-1 project, with an emphasis on improving the forecasting pipeline, experimentation and evaluation methodology.

«This is an educational and research project. Financial markets are inherently uncertain, and model predictions are not guaranteed future prices or financial advice.»

---

1. Project Timeline

Version| Development
AVA-AI_MODEL-1| September–December 2025
AVA-AI_MODEL-2| Development began around April 2026
GitHub publication| September 2026

---

2. Project Objectives

The main objectives are:

- Retrieve historical stock-market data.
- Clean and process financial time-series datasets.
- Engineer features from historical market information.
- Develop machine-learning forecasting models.
- Evaluate models using historical testing.
- Visualize historical data and model predictions.
- Investigate forecasting performance across different horizons.
- Build an expandable architecture supporting multiple stocks.

---

3. Research Scope

The initial research focuses on publicly traded companies, including:

Company| Ticker
Apple| AAPL
Microsoft| MSFT
Alphabet| GOOGL
Amazon| AMZN
NVIDIA| NVDA
Tesla| TSLA

The architecture is intended to support additional companies and potentially other markets in future development.

---

4. Planned Technical Features

A. Market Data

- Historical stock prices
- Open, high, low and close values
- Trading volume
- Multiple stock support

B. Technical Indicators

Potential indicators include:

- Simple Moving Average (SMA)
- Exponential Moving Average (EMA)
- Relative Strength Index (RSI)
- Moving Average Convergence Divergence (MACD)
- Volatility
- Momentum indicators

C. Forecasting

The intended forecasting horizons include:

- Short-term forecasting
- 7-day forecasting
- 30-day forecasting

Where appropriate, prediction ranges may be explored rather than presenting a single estimated price as certain.

D. Visualization

The planned dashboard aims to support:

- Stock selection
- Historical price visualization
- Technical indicator analysis
- Forecast visualization
- Predicted-versus-actual comparisons
- Model evaluation metrics

These are development objectives, not a claim that every feature is currently implemented.

---

5. System Architecture

The intended architecture consists of several interconnected components:

           Frontend
          React Web App
                |
                v
             Backend
            FastAPI
                |
       +--------+--------+
       |        |        |
       v        v        v
    Market   Feature  Database
     Data     Engine
       |        |
       +--------+
                |
                v
       Machine Learning
            Models
                |
                v
       Forecast Generation
                |
                v
        Evaluation & Analysis
                |
                v
          Visualization

The architecture is designed to separate data acquisition, feature engineering, model development, forecasting and visualization.

---

6. Machine Learning Methodology

The general research pipeline follows:

Historical Market Data
          |
          v
     Data Cleaning
          |
          v
   Feature Engineering
          |
          v
 Train / Validation / Test
          |
          v
     Model Training
          |
          v
 Historical Backtesting
          |
          v
 Performance Evaluation
          |
          v
  Forecast Generation
          |
          v
     Visualization

Time-Series Evaluation

A key consideration is avoiding data leakage.

Financial observations are time-dependent. Therefore, model evaluation should respect chronological order rather than randomly mixing past and future observations.

The objective is to evaluate models on observations occurring after their training period, providing a more meaningful assessment of forecasting performance.

---

7. Repository Structure

The repository is organized into the following development areas:

AVA-AI_MODEL-2/
|
|-- backend/
|-- frontend/
|-- models/
|-- data/
|-- notebooks/
|-- README.md

Each directory represents a separate part of the project's development structure. Refer to the actual source files for the current implementation details.

---

8. Limitations

Stock-price forecasting presents several fundamental challenges:

- Historical patterns may not persist.
- Financial markets are affected by unpredictable events.
- Models can overfit historical observations.
- Forecast accuracy can vary across companies and time periods.
- Backtesting results do not guarantee future performance.

The project is intended to explore these challenges through experimentation rather than claim reliable market prediction.

---

9. Future Development

Potential future improvements include:

- Expanding the supported stock universe.
- Experimenting with additional machine-learning models.
- Improving feature engineering.
- Comparing forecasting approaches across different time horizons.
- Strengthening chronological backtesting.
- Improving model evaluation and visualization.
- Developing a more comprehensive interactive dashboard.

---

10. Project Purpose

AVA-AI_MODEL-2 is part of my broader exploration of machine learning, data science and intelligent systems.

Through this project, I aim to develop practical experience in:

- Python-based machine learning
- Financial time-series processing
- Feature engineering
- Model experimentation
- Quantitative evaluation
- Software architecture

The long-term goal is to build a transparent experimental platform for studying machine-learning approaches to financial forecasting.

---

Developed as an independent educational and research project.
