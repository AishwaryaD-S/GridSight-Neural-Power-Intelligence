import pandas as pd
from engine import validate_hourly, analyse, detect_anomalies, make_forecast

def sample():
    ts = pd.date_range("2024-01-01", periods=240, freq="h")
    values = [1.0 + 0.3*((i % 24)/24) + 0.05*((i % 7)/7) for i in range(240)]
    return pd.DataFrame({"timestamp": ts, "energy_kwh": values})

def test_validation_and_stats():
    df = validate_hourly(sample())
    assert len(df) == 240
    assert analyse(df)["records"] == 240

def test_anomaly_output_shape():
    result = detect_anomalies(validate_hourly(sample()))
    assert "events" in result and "count" in result

def test_forecast_horizon():
    result = make_forecast(validate_hourly(sample()), 12)
    assert len(result["points"]) == 12
    assert result["model"] == "HistGradientBoostingRegressor"
