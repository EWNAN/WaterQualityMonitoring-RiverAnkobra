"""Chronological, one-month-ahead evaluation for the Ankobra dashboard."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TF_NUM_INTRAOP_THREADS",
            "TF_NUM_INTEROP_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import io
import json
import threading
import warnings
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "Ankobra_Monthly_Pollution_2015_2025_With_Nulls.csv"
SNAPSHOT = ROOT / "ankobra_results.json"
Y = "Turbidity_Index"
X = "Mining_Pollution_Index"
N = 6
LAGS = 12
MODELS = ("SARIMAX", "LSTM", "Random Forest", "XGBoost")
LOCK = threading.Lock()


def read_data(raw):
    if len(raw) > 3 * 1024**2:
        raise ValueError("Choose a CSV smaller than 3 MB.")
    try:
        df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig", nrows=601)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as exc:
        raise ValueError("Use a UTF-8 CSV with a header and one row per month.") from exc
    df.columns = df.columns.str.strip()
    if df.columns.duplicated().any():
        raise ValueError("Remove duplicate column labels.")
    cols = ["Month_Start", Y, X]
    missing = [c for c in cols if c not in df]
    if missing:
        raise ValueError("Missing columns — " + ", ".join(missing))
    if not 1 <= len(df) <= 600:
        raise ValueError("Use between 1 and 600 monthly rows.")
    dates = pd.to_datetime(df.Month_Start, format="%Y-%m-%d", errors="coerce")
    if dates.isna().any() or not dates.dt.is_month_start.all():
        raise ValueError("Month_Start must be the first day of each month, e.g. 2024-09-01.")
    if dates.duplicated().any():
        raise ValueError("Use a single row for each month. Duplicate months found.")
    if dates.max().to_period("M").ordinal - dates.min().to_period("M").ordinal >= 600:
        raise ValueError("Use a series spanning at most 600 months.")
    data = df[[Y, X] + (["SSC"] if "SSC" in df else [])].copy()
    for c in data:
        values = pd.to_numeric(data[c], errors="coerce")
        if (values.isna() & data[c].notna()).any() or np.isinf(values).any():
            raise ValueError(f"Use only numbers or empty cells in {c}.")
        data[c] = values.astype(float)
    data.index = dates
    return data.sort_index().asfreq("MS")


def validate(data):
    train, test = data.iloc[:-N], data.iloc[-N:]
    if len(train) < 42 or train[Y].count() < 36 or train[X].count() < 24:
        raise ValueError("Before the last six months, provide at least 42 months of history "
                         "with 36 turbidity and 24 mining index observations.")
    if test[Y].isna().any():
        raise ValueError("The final six calendar months need observed turbidity values. "
                         "Check for gaps or remove incomplete trailing months.")
    if train[Y].nunique() < 2:
        raise ValueError("Training turbidity values must vary.")
    if train[X].ffill().shift().notna().sum() < 30:
        raise ValueError("The mining index must start at least 30 months before the test period.")


def windows(data):
    # Predict each month using only older observations. Never fill training labels.
    s = data[Y]
    lags = pd.concat([s.ffill().shift(i) for i in range(1, LAGS + 1)], axis=1)
    lags.columns = [f"lag_{i}" for i in range(1, LAGS + 1)]
    keep = lags.notna().all(axis=1) & s.notna() & (s.index < s.index[-N])
    if keep.sum() < 20:
        raise ValueError("Provide at least 20 training examples after the 12-month lookback.")
    return lags.loc[keep], s.loc[keep], lags.iloc[-N:]


def recurrent(train_x, train_y, test_x, history):
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    scaler = MinMaxScaler().fit(history.dropna().to_numpy().reshape(-1, 1))

    def sequences(x):
        # Trees use lag 1 first. LSTM needs the oldest reading first.
        a = x.to_numpy()[:, ::-1]
        return scaler.transform(a.reshape(-1, 1)).reshape(-1, LAGS, 1).astype("float32")

    xx = sequences(train_x)
    yy = scaler.transform(train_y.to_numpy().reshape(-1, 1)).astype("float32")
    model = tf.keras.Sequential([tf.keras.Input((LAGS, 1)), tf.keras.layers.LSTM(200),
                                 tf.keras.layers.Dropout(0.1), tf.keras.layers.Dense(1)])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mae")
    rng = np.random.default_rng(42)
    for _ in range(100):
        order = rng.permutation(len(xx))
        for start in range(0, len(order), 64):
            ids = order[start:start+64]
            model.train_on_batch(xx[ids], yy[ids])
    pred = model(sequences(test_x), training=False).numpy()
    return scaler.inverse_transform(pred).ravel()


def sarimax(data):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    # No contemporaneous satellite features. The Kalman filter handles missing y.
    x = data[[X]].ffill().shift(1).dropna()
    y = data.loc[x.index, Y]
    def fit_predict(order, end, length):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fit = SARIMAX(y.iloc[:end], exog=x.iloc[:end], order=order,
                          seasonal_order=(0, 0, 0, 12)).fit(disp=False, maxiter=300)
        if not fit.mle_retvals["converged"]:
            raise ValueError("Model did not converge.")
        # Predicted information set uses y strictly before the predicted month.
        period = y.iloc[end:end+length]
        updated = fit.append(period, exog=x.iloc[end:end+length], refit=False)
        pred = updated.get_prediction(start=period.index[0], end=period.index[-1],
                                      information_set="predicted").predicted_mean
        if not pred.index.equals(period.index) or not np.isfinite(pred).all():
            raise ValueError("Forecast is missing a date or numeric result.")
        return pred
    stop = len(y) - N
    split = stop - 12
    valid = y.iloc[split:stop]
    if valid.count() < 4 or y.iloc[:split].count() < 16:
        raise ValueError("Insufficient training coverage for SARIMAX validation.")
    candidates = []
    for order in ((3, 3, 3), (2, 1, 2), (1, 0, 1)):
        try:
            pred = fit_predict(order, split, 12)
            candidates.append((float((valid-pred).abs().mean()), order))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue
    for _, order in sorted(candidates):
        try:
            return fit_predict(order, stop, N).to_numpy(), order
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue
    raise ValueError("SARIMAX did not converge. Check the training history and missing values.")


def calculate(data, name):
    validate(data)
    train_x, train_y, test_x = windows(data)
    with LOCK:
        if name == "SARIMAX":
            result, order = sarimax(data)
            note = f"Order {order} · previous available mining index"
        elif name == "LSTM":
            result = recurrent(train_x, train_y, test_x, data[Y].iloc[:-N])
            note = "200 units · 12 monthly inputs · training-only scaling"
        elif name in MODELS:
            if name == "Random Forest":
                from sklearn.ensemble import RandomForestRegressor
                estimator = RandomForestRegressor(n_estimators=100, max_depth=15,
                    min_samples_split=5, min_samples_leaf=2, max_features="sqrt",
                    random_state=42, n_jobs=1)
                note = "100 trees · 12 monthly inputs"
            else:
                from xgboost import XGBRegressor
                estimator = XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.01,
                    subsample=0.8, gamma=0, colsample_bytree=0.5, random_state=42, n_jobs=1)
                note = "150 trees · 12 monthly inputs"
            result = estimator.fit(train_x, train_y).predict(test_x)
        else:
            raise ValueError("Choose one of the four supported models.")
    if len(result) != N or not np.isfinite(result).all():
        raise ValueError("Invalid predictions. Check the input ranges.")
    return {"forecast": result.tolist(), "details": note}


def scores(actual, predicted):
    err = np.asarray(actual) - np.asarray(predicted)
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err**2)))


def fingerprint(raw):
    code = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    return sha256(code + raw.replace(b"\r\n", b"\n")).hexdigest()


def saved(raw):
    if SNAPSHOT.exists():
        obj = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        if obj["fingerprint"] == fingerprint(raw):
            return obj["models"]
    return {}


if __name__ == "__main__":
    raw = SAMPLE.read_bytes()
    data = read_data(raw)
    results = {}
    for name in MODELS:
        results[name] = calculate(data, name)
        print(name, results[name], scores(data[Y].tail(N), results[name]["forecast"]), flush=True)
    SNAPSHOT.write_text(json.dumps({"fingerprint": fingerprint(raw), "models": results},
                                   indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
