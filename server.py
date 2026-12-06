"""Flask backend: serves the React frontend and a JSON API around the trained models.

Local run:   python server.py          -> http://localhost:8000
Production:  gunicorn server:app       (see Procfile / render.yaml)
"""
import io
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_file, send_from_directory

from common import FEATURES, behaviour_matrix, prepare, SEGMENT_FEATURES, CLV_FEATURES

ROOT = Path(__file__).parent
app = Flask(__name__, static_folder=str(ROOT / "static"), static_url_path="/static")

# ---- load artifacts once at start-up
MODEL = joblib.load(ROOT / "models" / "churn_model.joblib")
EXPLAIN = joblib.load(ROOT / "models" / "explain_model.joblib")
SEG = joblib.load(ROOT / "models" / "segmenter.joblib")
CLV = joblib.load(ROOT / "models" / "clv_model.joblib")
META = json.loads((ROOT / "models" / "meta.json").read_text())
THRESHOLD = META["metrics"]["threshold"]
SEGMENTS = json.loads((ROOT / "reports" / "segments.json").read_text())
FORECAST_PATH = ROOT / "reports" / "forecast.json"

OPTIONS = META["options"]
INPUT_CATEGORICAL = [c for c in OPTIONS]            # raw categorical columns the user must supply
INPUT_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges"] + INPUT_CATEGORICAL


def tier(p: float) -> str:
    if p >= max(THRESHOLD + 0.15, 0.6):
        return "High"
    if p >= THRESHOLD - 0.15:
        return "Medium"
    return "Low"


def validate_row(d: dict) -> dict:
    row = {}
    for c in INPUT_CATEGORICAL:
        v = d.get(c)
        if v not in OPTIONS[c]:
            raise ValueError(f"'{c}' must be one of {OPTIONS[c]} (got {v!r})")
        row[c] = v
    try:
        row["SeniorCitizen"] = int(d.get("SeniorCitizen", 0))
        row["tenure"] = int(d["tenure"])
        row["MonthlyCharges"] = float(d["MonthlyCharges"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("tenure (int) and MonthlyCharges (number) are required")
    if row["SeniorCitizen"] not in (0, 1):
        raise ValueError("SeniorCitizen must be 0 or 1")
    if not 0 <= row["tenure"] <= 120:
        raise ValueError("tenure must be between 0 and 120 months")
    if not 0 < row["MonthlyCharges"] <= 500:
        raise ValueError("MonthlyCharges must be between 0 and 500")
    tc = d.get("TotalCharges")
    row["TotalCharges"] = float(tc) if tc not in (None, "") else row["tenure"] * row["MonthlyCharges"]
    return row


def to_frame(rows):
    return prepare(pd.DataFrame(rows))


def explain_row(frame: pd.DataFrame, raw: dict, top=3):
    """Per-customer drivers from the interpretable logistic model (coef x scaled value)."""
    pre, clf = EXPLAIN.named_steps["pre"], EXPLAIN.named_steps["clf"]
    Xt = pre.transform(frame[FEATURES])
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    contrib = Xt[0] * clf.coef_[0]
    names = pre.get_feature_names_out()
    cat_cols = sorted(INPUT_CATEGORICAL + ["tenure_group"], key=len, reverse=True)
    grouped, label = {}, {}
    for n, c in zip(names, contrib):
        if n.startswith("num__"):
            col = n[5:]
            grouped[col] = grouped.get(col, 0) + c
            label[col] = f"{col} = {frame.iloc[0][col]:.0f}" if col in ("tenure", "TotalCharges") else f"{col} = {frame.iloc[0][col]:.2f}"
        else:
            body = n[5:]
            col = next(cc for cc in cat_cols if body.startswith(cc + "_"))
            grouped[col] = grouped.get(col, 0) + c
            label[col] = f"{col} = {frame.iloc[0][col]}"
    # engineered duplicates of tenure / price add noise to the explanation, so hide them
    items = sorted(((k, v) for k, v in grouped.items() if k not in ("tenure_group", "TotalCharges",
                                                                    "avg_monthly_spend", "charge_ratio")),
                   key=lambda kv: kv[1])
    up = [{"factor": label[k], "impact": round(float(v), 3)} for k, v in reversed(items) if v > 0.05][:top]
    down = [{"factor": label[k], "impact": round(float(v), 3)} for k, v in items if v < -0.05][:top]
    return up, down


def recommendations(r: dict, p: float):
    if p < THRESHOLD - 0.15:
        return ["Low risk: keep the relationship warm; consider upsell or referral offers."]
    out = []
    if r["Contract"] == "Month-to-month":
        out.append("Offer a discounted 1- or 2-year contract: month-to-month customers churn far more.")
    if r["InternetService"] == "Fiber optic" and r["TechSupport"] == "No":
        out.append("Bundle free Tech Support for 3 months: fiber users without support are a high-risk group.")
    if r["InternetService"] != "No" and r["OnlineSecurity"] == "No":
        out.append("Offer Online Security as a trial add-on: it is associated with lower churn.")
    if r["PaymentMethod"] == "Electronic check":
        out.append("Nudge to automatic payment with a small bill credit.")
    if r["tenure"] < 12:
        out.append("Schedule an onboarding check-in call in the first year.")
    if r["MonthlyCharges"] > 80:
        out.append("Review the plan: a high bill with no loyalty benefit is a churn trigger.")
    return out[:4] or ["Proactive retention call with a personalised offer."]


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.get("/api/meta")
def meta():
    m = META["metrics"]
    return jsonify({
        "options": OPTIONS, "ranges": META["numeric_ranges"], "metrics": m,
        "has_forecast": FORECAST_PATH.exists(), "threshold": THRESHOLD,
    })


@app.post("/api/predict")
def predict():
    try:
        row = validate_row(request.get_json(force=True, silent=True) or {})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    frame = to_frame([row])
    p = float(MODEL.predict_proba(frame[FEATURES])[:, 1][0])
    B = behaviour_matrix(frame)
    seg_id = int(SEG["kmeans"].predict(SEG["scaler"].transform(B[SEGMENT_FEATURES]))[0])
    seg = next(s for s in SEGMENTS["profiles"] if s["id"] == seg_id)
    up, down = explain_row(frame, row)
    return jsonify({
        "probability": round(p, 4), "will_churn": p >= THRESHOLD, "risk_tier": tier(p),
        "threshold": THRESHOLD,
        "segment": {"id": seg_id, "name": seg["name"], "segment_churn_rate": seg["churn_rate"]},
        "revenue_at_risk_12m": round(row["MonthlyCharges"] * 12 * p, 2),
        "estimated_value_to_date": round(float(max(CLV.predict(B[CLV_FEATURES])[0], 0)), 2),
        "risk_factors": up, "protective_factors": down,
        "recommendations": recommendations(row, p),
    })


@app.post("/api/batch")
def batch():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "upload a CSV as form field 'file'"}), 400
    try:
        raw = pd.read_csv(f)
        missing = [c for c in INPUT_COLUMNS if c not in raw.columns]
        if missing:
            return jsonify({"error": f"CSV is missing columns: {missing}"}), 400
        if len(raw) > 20000:
            return jsonify({"error": "max 20,000 rows per upload"}), 400
        rows = [validate_row({**r, "TotalCharges": r.get("TotalCharges")}) for r in raw.to_dict("records")]
    except ValueError as e:
        return jsonify({"error": f"Row validation failed: {e}"}), 400
    except Exception:
        return jsonify({"error": "could not read that CSV"}), 400
    frame = to_frame(rows)
    p = MODEL.predict_proba(frame[FEATURES])[:, 1]
    out = raw.copy()
    out["churn_probability"] = p.round(4)
    out["risk_tier"] = [tier(x) for x in p]
    out["revenue_at_risk_12m"] = (frame["MonthlyCharges"] * 12 * p).round(2).values
    out = out.sort_values("churn_probability", ascending=False)
    buf = io.BytesIO(out.to_csv(index=False).encode())
    return send_file(buf, mimetype="text/csv", as_attachment=True, download_name="scored_customers.csv")


@app.get("/api/segments")
def segments():
    return jsonify(SEGMENTS)


@app.get("/api/forecast")
def forecast():
    if not FORECAST_PATH.exists():
        return jsonify({"error": "forecast not generated (install statsmodels and re-run train.py)"}), 404
    return jsonify(json.loads(FORECAST_PATH.read_text()))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), debug=False)
