from __future__ import annotations
from pathlib import Path
import io
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE = Path(__file__).resolve().parent
DEMO = BASE / "data" / "demo_hourly_energy.csv"
ACTIVE = BASE / "instance" / "active_energy.csv"

def load_active_data():
    path = ACTIVE if ACTIVE.exists() else DEMO
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return validate_hourly(df)

def validate_hourly(df):
    if not {"timestamp", "energy_kwh"}.issubset(df.columns):
        raise ValueError("Dataset must contain timestamp and energy_kwh columns.")
    out = df[["timestamp", "energy_kwh"]].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out["energy_kwh"] = pd.to_numeric(out["energy_kwh"], errors="coerce")
    out = out.dropna().sort_values("timestamp").drop_duplicates("timestamp")
    if (out.energy_kwh < 0).any():
        raise ValueError("Energy values cannot be negative.")
    if len(out) < 48:
        raise ValueError("At least 48 valid hourly records are required.")
    # Resample to a regular hourly series; missing slots remain missing until interpolation.
    out = out.set_index("timestamp").resample("h").mean()
    out["energy_kwh"] = out.energy_kwh.interpolate(limit=2, limit_area="inside")
    out = out.dropna().reset_index()
    if len(out) < 48:
        raise ValueError("Not enough continuous hourly records after validation.")
    return out

def activate_upload(content, filename):
    suffix = Path(filename).suffix.lower()
    if suffix == ".xlsx":
        raw = pd.read_excel(io.BytesIO(content))
    else:
        raw = pd.read_csv(io.BytesIO(content), sep=None, engine="python")
    lower = {str(c).strip().lower(): c for c in raw.columns}
    if {"timestamp", "energy_kwh"}.issubset(lower):
        df = raw.rename(columns={lower["timestamp"]: "timestamp", lower["energy_kwh"]: "energy_kwh"})
    elif {"date", "time", "global_active_power"}.issubset(lower):
        dt = pd.to_datetime(raw[lower["date"]].astype(str) + " " + raw[lower["time"]].astype(str),
                            dayfirst=True, errors="coerce")
        power = pd.to_numeric(raw[lower["global_active_power"]], errors="coerce")
        minute = pd.DataFrame({"timestamp": dt, "kw": power}).dropna()
        # UCI Global_active_power is kW; hourly kWh equals average kW over the hour.
        df = minute.set_index("timestamp").resample("h").agg(
            energy_kwh=("kw", "mean"), valid_minutes=("kw", "count")).reset_index()
        df = df[df.valid_minutes >= 45][["timestamp", "energy_kwh"]]
    else:
        raise ValueError("Expected columns timestamp, energy_kwh OR UCI Date, Time, Global_active_power.")
    df = validate_hourly(df)
    ACTIVE.parent.mkdir(exist_ok=True)
    df.to_csv(ACTIVE, index=False)
    return df, filename

def _features(df):
    s = df.energy_kwh.astype(float)
    x = pd.DataFrame(index=df.index)
    for lag in (1, 2, 3, 24, 48, 168):
        x[f"lag_{lag}"] = s.shift(lag)
    past = s.shift(1)
    for w in (6, 24, 168):
        x[f"mean_{w}"] = past.rolling(w, min_periods=max(3, min(w, 6))).mean()
    ts = df.timestamp
    x["hour"] = ts.dt.hour
    x["weekday"] = ts.dt.dayofweek
    x["month"] = ts.dt.month
    x["hour_sin"] = np.sin(2*np.pi*x.hour/24)
    x["hour_cos"] = np.cos(2*np.pi*x.hour/24)
    x["weekday_sin"] = np.sin(2*np.pi*x.weekday/7)
    x["weekday_cos"] = np.cos(2*np.pi*x.weekday/7)
    return x.replace([np.inf, -np.inf], np.nan)

def make_forecast(df, horizon=24):
    horizon = int(horizon)
    x = _features(df)
    valid = x.notna().all(axis=1) & df.energy_kwh.notna()
    # For shorter datasets use available lag features, with a 24h minimum.
    if valid.sum() < 24:
        raise ValueError("Forecasting needs at least 48 consecutive hourly observations.")
    X, y = x.loc[valid], df.loc[valid, "energy_kwh"]
    split = max(int(len(X)*0.8), 1)
    if len(X)-split < 8:
        split = max(len(X)-8, 1)
    model = HistGradientBoostingRegressor(max_iter=100, learning_rate=.07, max_leaf_nodes=15, random_state=42)
    model.fit(X.iloc[:split], y.iloc[:split])
    pred_test = model.predict(X.iloc[split:]) if split < len(X) else np.array([])
    metrics = {}
    if len(pred_test):
        actual = y.iloc[split:].to_numpy()
        metrics = {"mae": round(float(mean_absolute_error(actual, pred_test)), 4),
                   "rmse": round(float(np.sqrt(mean_squared_error(actual, pred_test))), 4),
                   "r2": round(float(r2_score(actual, pred_test)), 4)}
    # Refit on all available labelled history, then recursively forecast.
    model.fit(X, y)
    history = df.copy().reset_index(drop=True)
    points = []
    for _ in range(horizon):
        next_ts = history.timestamp.iloc[-1] + pd.Timedelta(hours=1)
        candidate = pd.DataFrame({"timestamp": [next_ts], "energy_kwh": [np.nan]})
        extended = pd.concat([history, candidate], ignore_index=True)
        row = _features(extended).iloc[[-1]]
        row = row.reindex(columns=X.columns).ffill(axis=1).fillna(0)
        value = max(0.0, float(model.predict(row)[0]))
        points.append({"timestamp": next_ts.isoformat(), "predicted_kwh": round(value, 4)})
        history.loc[len(history)] = [next_ts, value]
    return {"points": points, "metrics": metrics, "model": "HistGradientBoostingRegressor",
            "training_records": int(len(X)), "horizon": horizon,
            "last_observed": str(df.timestamp.max())}

def detect_anomalies(df):
    work = df.copy()
    s = work.energy_kwh
    work["rolling_median"] = s.rolling(24, min_periods=6).median()
    work["deviation"] = (s - work.rolling_median).abs()
    work["hour"] = work.timestamp.dt.hour
    work["weekday"] = work.timestamp.dt.dayofweek
    feats = work[["energy_kwh", "rolling_median", "deviation", "hour", "weekday"]].replace([np.inf,-np.inf], np.nan).dropna()
    if len(feats) < 30:
        return {"events": [], "count": 0, "rate": 0}
    model = IsolationForest(n_estimators=150, contamination=.01, random_state=42)
    labels = model.fit_predict(feats)
    scores = -model.decision_function(feats)
    events = []
    for (idx, row), label, score in zip(feats.iterrows(), labels, scores):
        if label == -1:
            severity = "HIGH" if score >= np.quantile(scores[labels == -1], .8) else "MODERATE"
            events.append({"timestamp": str(work.loc[idx, "timestamp"]), "energy_kwh": round(float(row.energy_kwh),4),
                           "deviation_kwh": round(float(row.deviation),4), "anomaly_score": round(float(score),5),
                           "severity": severity})
    events.sort(key=lambda x: x["anomaly_score"], reverse=True)
    return {"events": events, "count": len(events), "rate": round(100*len(events)/len(feats),2)}

def analyse(df):
    s = df.energy_kwh
    return {"records": len(df), "mean": round(float(s.mean()),3), "peak": round(float(s.max()),3),
            "total": round(float(s.sum()),2), "std": round(float(s.std()),3),
            "start": str(df.timestamp.min()), "end": str(df.timestamp.max())}

def make_insights(df):
    stats = analyse(df)
    anomalies = detect_anomalies(df)
    return [
        {"title":"Consumption baseline", "body":f"Average hourly consumption is {stats['mean']:.3f} kWh across {stats['records']:,} valid hourly records.", "kind":"BASELINE"},
        {"title":"Peak demand observation", "body":f"The highest observed hour is {stats['peak']:.3f} kWh. Compare this period with operational schedules and weather context before drawing conclusions.", "kind":"DEMAND"},
        {"title":"Unusual pattern screening", "body":f"Isolation Forest flagged {anomalies['count']} unusual observations ({anomalies['rate']}% of eligible rows). These are investigation signals, not confirmed faults.", "kind":"ANOMALY"},
        {"title":"Data provenance", "body":f"Active data spans {stats['start']} to {stats['end']}. Forecasts extend this historical series and should not be interpreted as live grid telemetry.", "kind":"GOVERNANCE"},
    ]
