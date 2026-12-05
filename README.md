# GridSight — Neural Power Intelligence

A futuristic, locally runnable energy analytics platform built with Flask, pandas and scikit-learn.

## Features
- Distinct cybernetic command-centre interface with seven separate modules.
- Upload CSV/XLSX hourly data (`timestamp`, `energy_kwh`).
- Also accepts the UCI household minute-level schema (`Date`, `Time`, `Global_active_power`) and aggregates valid hours.
- Forecasting with chronological holdout evaluation and recursive 24–168 hour estimates.
- Isolation Forest anomaly screening.
- Data workbench, insights, model lab and downloadable CSV reports.
- Active uploaded data is used across the application. Reset switches to bundled demo data.

## Important data note
The included dataset is generated demonstration data, not measured utility data. For real analysis, upload your own meter readings or the UCI Individual Household Electric Power Consumption dataset. The UCI data is historical (2006–2010), not live grid telemetry. Forecasts are historical continuations, not real-time system forecasts.

## Windows setup
1. Extract the ZIP.
2. Open the extracted folder in VS Code.
3. In PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

4. Open http://127.0.0.1:5000

## Accepted upload formats

Hourly CSV/XLSX:
```csv
timestamp,energy_kwh
2025-01-01 00:00:00,1.24
2025-01-01 01:00:00,1.18
```

UCI minute-level:
`Date`, `Time`, `Global_active_power`. Values are interpreted as kW and aggregated to hourly average kWh. At least 45 valid minute readings are required per hour.

Minimum 48 hourly observations are required. For meaningful forecasts, use several weeks or months of representative data. The application interpolates gaps of at most two consecutive hours; larger gaps split the timeline by dropping unresolved rows, so check data quality before interpreting results.

## Run tests
```powershell
pytest -q
```

## Free deployment
The app can run locally without paid services or AI APIs. For a free host, use a free Python web service where available; free-tier availability and sleep/limits can change. Uploaded files stored on ephemeral free instances may be lost after restart, so use persistent storage or re-upload after restart. Do not commit private meter data or secrets.
