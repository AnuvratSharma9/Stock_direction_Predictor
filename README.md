# 📈 Stock Direction Predictor

A machine learning-powered stock market prediction system that classifies whether a stock will move **UP 📈** or **DOWN 📉** on the next trading day using historical OHLCV market data.

Built with:

- Python
- Scikit-learn
- XGBoost
- Streamlit
- Yahoo Finance API
- Plotly

---


## 🚀 Overview

This project uses **10 years of historical stock market data (2015–2025)** to train machine learning models that predict next-day stock direction.

The system processes OHLCV data:

- Open
- High
- Low
- Close
- Adjusted Close
- Volume

and outputs:

- Predicted Direction (UP/DOWN)
- Confidence Score
- Interactive Candlestick Charts

---

## 🎯 Problem Statement

Every trading day, investors ask:

> “Will this stock go up or down tomorrow?”

Manual market analysis is:

- Slow
- Subjective
- Emotionally biased
- Difficult to scale across many stocks

This project introduces a data-driven ML pipeline that automates directional prediction using historical price patterns.

---

## ✨ Features

- 📊 Next-day stock direction prediction
- 🤖 Multiple ML models comparison
- 📈 Interactive candlestick charts
- ⚡ Real-time prediction dashboard using Streamlit
- 📉 Confidence score generation
- 🧠 Reusable sklearn pipelines
- 💾 Serialized trained models using Joblib

---

## 🧠 Machine Learning Models

The project compares multiple classification models:

| Model | Type |
|---|---|
| Logistic Regression | Linear Baseline |
| Gradient Boosting | Boosting Ensemble |
| XGBoost | Advanced Boosting |

---

## 🏆 Best Performing Model

| Model | F1 Score |
|---|---|
| Gradient Boosting | **0.64** |
| XGBoost | 0.62 |
| Logistic Regression | 0.60 |

Gradient Boosting achieved the highest F1 score due to its ability to sequentially correct prediction errors on noisy financial data.

---

## 📂 Dataset

### Source
Yahoo Finance API

### Data Range
2015 – 2025

### Features

| Feature | Description |
|---|---|
| Ticker | Company symbol |
| Open | Opening price |
| High | Highest intraday price |
| Low | Lowest intraday price |
| Close | Closing price |
| Adj Close | Adjusted closing price |
| Volume | Shares traded |
| Day / Month / Year | Temporal features |

---

## ⚙️ ML Pipeline

The complete ML workflow includes:

1. Data Cleaning
2. Null Value Removal
3. Feature Encoding
4. Numerical Scaling
5. Target Engineering
6. Train-Test Split
7. Model Training
8. Model Evaluation
9. Model Serialization

---

## 📊 Evaluation Metric

### F1 Score

F1 = 2 × (Precision × Recall) / (Precision + Recall)

Why F1?

- Balances Precision and Recall
- Handles imbalanced financial datasets effectively
- Penalizes both false positives and false negatives

---

## 🖥️ Streamlit Dashboard

The project includes an interactive dashboard where users can:

- Select stock tickers
- Input OHLCV values
- Choose ML models
- Predict next-day movement
- Visualize candlestick charts

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| ML Libraries | Scikit-learn, XGBoost |
| Frontend | Streamlit |
| Visualization | Plotly |
| Data Source | Yahoo Finance |
| Model Storage | Joblib |

---
stock-direction-predictor/
│
|
├── logistic_regression_pipeline.pkl
│── gradient_boosting_pipeline.pkl
│── xgboost_pipeline.pkl
│
├── data.csv
├── app.py
├── requirements.txt
└── README.md

Live: https://stockdirectionpredictor-anuvrat.streamlit.app/


