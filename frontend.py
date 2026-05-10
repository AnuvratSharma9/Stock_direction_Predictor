import streamlit as st
import pandas as pd
import joblib
import yfinance as yf
import plotly.graph_objects as go
from datetime import datetime, timedelta

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Stock Direction Predictor",
    page_icon="📈",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background-color: #050b18;
    color: white;
}
[data-testid="stSidebar"] {
    background-color: #0d1628;
}
div[data-testid="metric-container"] {
    background: #111827;
    border-radius: 14px;
    padding: 18px;
    border: 1px solid #1f2937;
}
h1,h2,h3 {
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
df_data = pd.read_csv("data.csv")

ticker_list = sorted(df_data["Ticker"].dropna().unique())

# ---------------- LOAD MODELS ----------------
models = {
    "logistic": joblib.load("models/logistic_regression_pipeline.pkl"),
    "randomforest": joblib.load("models/random_forest_pipeline.pkl"),
    "gradientboost": joblib.load("models/gradient_boosting_pipeline.pkl"),
    "xgboost": joblib.load("models/xgboost_pipeline.pkl")
}

# ---------------- HELPER FUNCTION ----------------
def get_next_trading_day():
    next_day = datetime.now() + timedelta(days=1)

    while next_day.weekday() >= 5:
        next_day += timedelta(days=1)

    return next_day.strftime("%d %B %Y")

# ---------------- SIDEBAR ----------------
st.sidebar.title("Controls")

ticker = st.sidebar.selectbox("Select Ticker", ticker_list)

row = df_data[df_data["Ticker"] == ticker].iloc[-1]

open_price = st.sidebar.number_input("Open", value=float(row["Open"]))
high = st.sidebar.number_input("High", value=float(row["High"]))
low = st.sidebar.number_input("Low", value=float(row["Low"]))
close = st.sidebar.number_input("Close", value=float(row["Close"]))
adj_close = st.sidebar.number_input("Adj Close", value=float(row["Adj Close"]))
volume = st.sidebar.number_input("Volume", value=float(row["Volume"]))

model_name = st.sidebar.selectbox(
    "Select Model",
    ["logistic", "randomforest", "gradientboost", "xgboost"]
)

predict_btn = st.sidebar.button("🚀 Predict")

# ---------------- TITLE ----------------
st.title("📈 Stock Direction Predictor")
st.caption("Predict next trading day movement using Machine Learning")

# ---------------- CURRENT VALUES ----------------
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Open", round(open_price, 2))

with col2:
    st.metric("High", round(high, 2))

with col3:
    st.metric("Low", round(low, 2))

with col4:
    st.metric("Volume", f"{int(volume):,}")

# ---------------- PREDICTION ----------------
if predict_btn:

    model = models[model_name]

    today = datetime.now()

    day = row["Day"]
    month = row["Month"]
    year = row["Year"]

    input_df = pd.DataFrame([{
        "Ticker": ticker,
        "Open": open_price,
        "High": high,
        "Low": low,
        "Close": close,
        "Adj Close": adj_close,
        "Volume": volume,
        "Day": day,
        "Month": month,
        "Year": year
    }])

    try:
        pred = model.predict(input_df)[0]

        try:
            confidence = model.predict_proba(input_df)[0][1]
        except:
            confidence = 0.0

        result = "UP" if pred == 1 else "DOWN"

        st.subheader("📊 Prediction Results")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric(
                "Direction",
                "🔼 UP" if result == "UP" else "🔻 DOWN"
            )

        with c2:
            st.metric(
                "Confidence",
                f"{confidence*100:.1f}%"
            )

        with c3:
            st.metric(
                "Prediction Date",
                get_next_trading_day()
            )

        with c4:
            st.metric(
                "Model Used",
                model_name
            )

    except Exception as e:
        st.error(str(e))

# ---------------- CHART ----------------
st.subheader(f"{ticker} Candlestick Chart")

try:
    chart_ticker = str(ticker).strip().upper()

    df_chart = yf.download(
        chart_ticker,
        period="3mo",
        interval="1d",
        auto_adjust=False
    )

    if not df_chart.empty:

        # Flatten columns if multi-index
        df_chart.columns = [
            col[0] if isinstance(col, tuple) else col
            for col in df_chart.columns
        ]

        fig = go.Figure()

        fig.add_trace(go.Candlestick(
            x=df_chart.index,
            open=df_chart["Open"].astype(float),
            high=df_chart["High"].astype(float),
            low=df_chart["Low"].astype(float),
            close=df_chart["Close"].astype(float),
            increasing_line_color="green",
            decreasing_line_color="red",
            name="Price"
        ))

        fig.update_layout(
            template="plotly_dark",
            height=650,
            xaxis_rangeslider_visible=False,
            title=f"{ticker} Candlestick Chart",
            margin=dict(l=20, r=20, t=50, b=20)
        )

        st.plotly_chart(fig, width="stretch")

    else:
        st.warning("No chart data found.")

except Exception as e:
    st.error(str(e))