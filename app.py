import os
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.statespace.sarimax import SARIMAXResults

from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import load_model as keras_load_model

st.set_page_config(layout="wide")
st.title("🌊 Water-Quality Forecasting")

# ------------------------------------------------------------------------------
# Sidebar: Upload + Model choice
# ------------------------------------------------------------------------------
uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV (Ankobra format)", type="csv"
)
model_choice = st.sidebar.selectbox(
    "Select tuned model:",
    ["SARIMAX","LSTM","Random Forest","XGBoost"]
)

# map model names → pickle paths & loader
MODEL_INFO = {
    "SARIMAX": {
        "path": "sarimax_tuned_model.pkl",
        "loader": lambda p: pickle.load(open(p,"rb"))
    },
    "LSTM": {
        "path": "LSTM_tuned_model.h5",
        "loader": lambda p: keras_load_model(p)
    },
    "Random Forest": {
        "path": "rf_tuned_model.pkl", 
        "loader": lambda p: pickle.load(open(p,"rb"))
    },
    "XGBoost": {
        "path": "xgb_tuned_model.pkl",
        "loader": lambda p: pickle.load(open(p,"rb"))
    }
}

# ensure model file exists
model_path = MODEL_INFO[model_choice]["path"]
if not os.path.exists(model_path):
    st.sidebar.error(f"❌ {model_choice} pickle not found at `{model_path}`")
    st.stop()

# load model
try:
    model = MODEL_INFO[model_choice]["loader"](model_path)
except Exception as e:
    st.sidebar.error(f"❌ Error loading {model_choice}: {e}")
    st.stop()

# ------------------------------------------------------------------------------
# Main App
# ------------------------------------------------------------------------------
if not uploaded_file:
    st.info("Please upload a CSV to continue.")
    st.stop()

# 1) Load & trim to our three indices
df = pd.read_csv(uploaded_file, parse_dates=["Month_Start"], index_col="Month_Start")
df = df[["Turbidity_Index","SSC","Mining_Pollution_Index"]]

# 2) EDA
st.header("1. Exploratory Data Analysis")

## 2a) missing-value heatmap
st.subheader("Missing Values")
fig_miss = px.imshow(
    df.isna().T.astype(int),
    labels=dict(x="Date", y="Variable", color="Missing"),
    color_continuous_scale=["white","darkred"],
    aspect="auto"
)
st.plotly_chart(fig_miss, use_container_width=True)

## drop all missing now
df = df.dropna()

## 2b) distributions
st.subheader("Distributions")
for col in df.columns:
    fig = px.histogram(df, x=col, nbins=30, title=f"{col} Distribution")
    st.plotly_chart(fig, use_container_width=True)

## 2c) time-series
st.subheader("Time Series Over Time")
fig = px.line(df, y=df.columns, title="Monthly Indices")
st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------------------
# 3) Forecast Last 6 Months
# ------------------------------------------------------------------------------
st.header("2. Forecast: Last 6 Months")

# 3a) let user pick target & exogenous
target = st.selectbox("Select target (Yₜ):", df.columns, index=0)
exogs = [c for c in df.columns if c!=target]
exog = st.selectbox("Select exogenous (Xₜ):", exogs)

# split original into train/test
n = len(df)
train_df = df.iloc[:-6]
test_df  = df.iloc[-6:]

# 3b) model-specific forecast
if model_choice=="SARIMAX":
    # straightforward
    fc = model.get_forecast(steps=6, exog=test_df[[exog]]).predicted_mean
    fc.index = test_df.index

else:
    # we build 12-lag features, then predict on last 6
    def make_lags(s, lags=12):
        tmp = pd.DataFrame({target: s})
        for i in range(1, lags+1):
            tmp[f"lag_{i}"] = tmp[target].shift(i)
        return tmp.dropna()

    lagged = make_lags(df[target], lags=12)
    # last 6 rows
    test_lag = lagged.iloc[-6:]
    Xtest_lag = test_lag.drop(columns=[target])
    # LSTM expects shape (n,12,1)
    if model_choice=="LSTM":
        Xinp = Xtest_lag.values.reshape(-1,12,1)
        preds = model.predict(Xinp).flatten()
    else:
        preds = model.predict(Xtest_lag)
    fc = pd.Series(preds, index=test_lag.index)

# 3c) error metrics on test_df[target] vs fc
actual = test_df[target] if model_choice=="SARIMAX" else df[target].loc[fc.index]
mae  = mean_absolute_error(actual, fc)
rmse = np.sqrt(mean_squared_error(actual, fc))

# 4) Metrics bar chart
st.subheader("Error Metrics")
fig_m = go.Figure([
    go.Bar(name="MAE",  x=[target], y=[mae]),
    go.Bar(name="RMSE", x=[target], y=[rmse])
])
fig_m.update_layout(barmode="group", yaxis_title="Error")
st.plotly_chart(fig_m, use_container_width=True)

# 5) Actual vs Forecast plot
st.subheader("Actual vs Forecasted")
fig_af = go.Figure()
fig_af.add_trace(go.Scatter(
    x=actual.index, y=actual,
    mode="lines+markers", name="Actual"
))
fig_af.add_trace(go.Scatter(
    x=fc.index, y=fc,
    mode="lines+markers", name="Forecast"
))
fig_af.update_layout(xaxis_title="Date", yaxis_title=target)
st.plotly_chart(fig_af, use_container_width=True)
