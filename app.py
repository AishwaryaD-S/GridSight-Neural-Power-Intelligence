from __future__ import annotations
import io, json, uuid
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, send_file, jsonify
from werkzeug.utils import secure_filename
from engine import load_active_data, activate_upload, analyse, make_forecast, detect_anomalies, make_insights

BASE = Path(__file__).resolve().parent
INSTANCE = BASE / "instance"
INSTANCE.mkdir(exist_ok=True)
ACTIVE = INSTANCE / "active_energy.csv"
UPLOAD_LIMIT_MB = 15

app = Flask(__name__)
app.secret_key = "replace-this-with-a-random-secret-before-deployment"
app.config["MAX_CONTENT_LENGTH"] = UPLOAD_LIMIT_MB * 1024 * 1024

def context(page, **kwargs):
    df = load_active_data()
    meta = {"rows": len(df), "start": str(df.timestamp.min()), "end": str(df.timestamp.max()),
            "source": "Uploaded dataset" if ACTIVE.exists() else "Bundled demonstration dataset"}
    return dict(active_page=page, dataset_meta=meta, **kwargs)

@app.get("/")
def index():
    df = load_active_data()
    stats = analyse(df)
    anomalies = detect_anomalies(df)
    forecast = make_forecast(df, 24)
    history = [{"timestamp": r.timestamp.isoformat(), "energy_kwh": float(r.energy_kwh)} for r in df.tail(240).itertuples()]
    return render_template("overview.html", **context("overview", stats=stats, anomalies=anomalies, forecast=forecast, history=history))

@app.get("/forecast")
def forecast_page():
    df = load_active_data()
    horizon = min(max(request.args.get("horizon", 24, type=int), 6), 168)
    result = make_forecast(df, horizon)
    return render_template("forecast.html", **context("forecast", result=result, horizon=horizon))

@app.get("/anomalies")
def anomalies_page():
    df = load_active_data()
    result = detect_anomalies(df)
    severity = request.args.get("severity", "ALL").upper()
    if severity in {"HIGH", "MODERATE"}:
        result["events"] = [x for x in result["events"] if x["severity"] == severity]
    return render_template("anomalies.html", **context("anomalies", result=result, severity=severity))

@app.route("/workbench", methods=["GET", "POST"])
def workbench():
    if request.method == "POST":
        f = request.files.get("dataset")
        if not f or not f.filename:
            flash("Choose a CSV or XLSX file first.", "error")
        elif Path(f.filename).suffix.lower() not in {".csv", ".xlsx"}:
            flash("Only CSV and XLSX files are supported.", "error")
        else:
            try:
                content = f.read()
                df, name = activate_upload(content, secure_filename(f.filename))
                flash(f"Activated {name}: {len(df):,} valid hourly records.", "success")
                return redirect(url_for("workbench"))
            except Exception as exc:
                flash(str(exc), "error")
        return redirect(url_for("workbench"))
    df = load_active_data()
    preview = df.tail(12).to_dict("records")
    return render_template("workbench.html", **context("workbench", preview=preview, columns=list(df.columns)))

@app.post("/workbench/reset")
def reset_data():
    p = INSTANCE / "active_energy.csv"
    if p.exists(): p.unlink()
    flash("Switched back to the bundled demonstration dataset.", "success")
    return redirect(url_for("workbench"))

@app.get("/models")
def models_page():
    df = load_active_data()
    result = make_forecast(df, 24)
    return render_template("models.html", **context("models", result=result))

@app.get("/insights")
def insights_page():
    df = load_active_data()
    items = make_insights(df)
    return render_template("insights.html", **context("insights", items=items))

@app.get("/reports")
def reports_page():
    df = load_active_data()
    return render_template("reports.html", **context("reports", stats=analyse(df), anomalies=detect_anomalies(df)))

@app.get("/download/data.csv")
def download_data():
    df = load_active_data()
    return send_file(io.BytesIO(df.to_csv(index=False).encode()), mimetype="text/csv",
                     as_attachment=True, download_name="gridsight_active_energy.csv")

@app.get("/download/forecast.csv")
def download_forecast():
    df = load_active_data()
    result = make_forecast(df, 168)
    out = pd.DataFrame(result["points"])
    return send_file(io.BytesIO(out.to_csv(index=False).encode()), mimetype="text/csv",
                     as_attachment=True, download_name="gridsight_forecast_7day.csv")

@app.get("/download/anomalies.csv")
def download_anomalies():
    events = detect_anomalies(load_active_data())["events"]
    out = pd.DataFrame(events)
    return send_file(io.BytesIO(out.to_csv(index=False).encode()), mimetype="text/csv",
                     as_attachment=True, download_name="gridsight_anomaly_events.csv")

@app.get("/api/health")
def health():
    return jsonify(status="ok", records=len(load_active_data()), active_source="upload" if ACTIVE.exists() else "demo")

@app.errorhandler(413)
def too_large(_):
    flash(f"Upload exceeds {UPLOAD_LIMIT_MB} MB.", "error")
    return redirect(url_for("workbench"))

@app.errorhandler(404)
def not_found(_):
    return render_template("error.html", code=404, message="That module could not be found."), 404

if __name__ == "__main__":
    app.run(debug=True)
