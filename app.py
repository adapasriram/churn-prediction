"""Streamlit version of the Customer Churn Prediction & Segmentation app.

Run locally:   streamlit run app.py
Deploy free:   Streamlit Community Cloud (main file = app.py)

It reuses the trained models and helper functions from server.py, so predictions
are identical to the Flask + React version.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

import server as core  # loads models/*.joblib once and exposes the prediction helpers

ROOT = Path(__file__).parent
FIG = ROOT / "reports" / "figures"
TIER_ICON = {"Low": "🟢", "Medium": "🟠", "High": "🔴"}

DEFAULTS = {
    "gender": "Male", "Partner": "No", "Dependents": "No", "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
    "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
}

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="wide")


def score_one(raw: dict) -> dict:
    """Same logic as the /api/predict endpoint in server.py, without Flask."""
    row = core.validate_row(raw)
    frame = core.to_frame([row])
    p = float(core.MODEL.predict_proba(frame[core.FEATURES])[:, 1][0])
    B = core.behaviour_matrix(frame)
    seg_id = int(core.SEG["kmeans"].predict(core.SEG["scaler"].transform(B[core.SEGMENT_FEATURES]))[0])
    seg = next(s for s in core.SEGMENTS["profiles"] if s["id"] == seg_id)
    up, down = core.explain_row(frame, row)
    return {
        "p": p, "tier": core.tier(p), "will_churn": p >= core.THRESHOLD,
        "segment": seg,
        "revenue_at_risk": row["MonthlyCharges"] * 12 * p,
        "value_to_date": float(max(core.CLV.predict(B[core.CLV_FEATURES])[0], 0)),
        "up": up, "down": down, "actions": core.recommendations(row, p),
    }


def score_batch(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in core.INPUT_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    if len(raw) > 20000:
        raise ValueError("Max 20,000 rows per upload")
    work = raw.copy()
    if "TotalCharges" in work.columns:
        work["TotalCharges"] = pd.to_numeric(work["TotalCharges"], errors="coerce")
    rows = [core.validate_row(r) for r in work.to_dict("records")]
    frame = core.to_frame(rows)
    p = core.MODEL.predict_proba(frame[core.FEATURES])[:, 1]
    out = raw.copy()
    out["churn_probability"] = p.round(4)
    out["risk_tier"] = [core.tier(x) for x in p]
    out["revenue_at_risk_12m"] = (frame["MonthlyCharges"] * 12 * p).round(2).values
    return out.sort_values("churn_probability", ascending=False)


metrics = core.META["metrics"]
st.title("📊 Customer Churn Prediction & Segmentation")
st.caption(
    f"IBM Telco dataset · {metrics['selected_model']} · ROC-AUC {metrics['test']['roc_auc']} on held-out data"
)

forecast_path = ROOT / "reports" / "forecast.json"
tab_names = ["Predict", "Segments", "Model performance"]
if forecast_path.exists():
    tab_names.append("Forecast")
tab_names.append("Batch scoring")
tabs = dict(zip(tab_names, st.tabs(tab_names)))

# ------------------------------------------------------------------ Predict
with tabs["Predict"]:
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Customer details")
        with st.form("customer"):
            tenure = st.slider("Tenure (months)", 0, 72, 5)
            monthly = st.slider("Monthly charges", 18, 120, 85)
            senior = st.selectbox("Senior citizen", ["No", "Yes"])
            fields = {}
            c1, c2 = st.columns(2)
            for i, name in enumerate(core.INPUT_CATEGORICAL):
                opts = core.OPTIONS[name]
                default = DEFAULTS.get(name, opts[0])
                idx = opts.index(default) if default in opts else 0
                with (c1 if i % 2 == 0 else c2):
                    fields[name] = st.selectbox(name, opts, index=idx)
            submitted = st.form_submit_button("Predict churn risk", type="primary")
    with right:
        st.subheader("Prediction")
        if not submitted:
            st.info("Fill in the customer profile and press **Predict churn risk**. "
                    "The defaults describe a typical high-risk customer.")
        else:
            try:
                res = score_one({"SeniorCitizen": 1 if senior == "Yes" else 0,
                                 "tenure": tenure, "MonthlyCharges": monthly, **fields})
            except ValueError as e:
                st.error(str(e))
            else:
                st.metric("Churn probability", f"{res['p'] * 100:.1f}%")
                st.progress(min(max(res["p"], 0.0), 1.0))
                st.markdown(
                    f"### {TIER_ICON[res['tier']]} {res['tier']} risk — "
                    f"{'likely to churn' if res['will_churn'] else 'likely to stay'}"
                )
                st.caption(f"Decision threshold {core.THRESHOLD}")
                k1, k2 = st.columns(2)
                k1.metric("12-month revenue at risk", f"${res['revenue_at_risk']:,.0f}")
                k2.metric("Estimated value to date", f"${res['value_to_date']:,.0f}")
                st.markdown(
                    f"**Segment:** {res['segment']['name']} "
                    f"({res['segment']['churn_rate'] * 100:.1f}% of this segment churns)"
                )
                st.markdown("**Why this score**")
                for f in res["up"]:
                    st.markdown(f"- 🔺 {f['factor']} — raises risk")
                for f in res["down"]:
                    st.markdown(f"- 🔻 {f['factor']} — lowers risk")
                st.markdown("**Suggested retention actions**")
                for a in res["actions"]:
                    st.markdown(f"- {a}")

# ------------------------------------------------------------------ Segments
with tabs["Segments"]:
    seg = core.SEGMENTS
    names = {p["id"]: p["name"] for p in seg["profiles"]}
    pts = pd.DataFrame(seg["points"])
    pts["segment"] = pts["s"].map(names)
    st.subheader(f"Customer segments (K-Means, k={seg['k']}, PCA view)")
    st.scatter_chart(pts, x="x", y="y", color="segment")
    st.caption(
        "PCA explained variance: " + ", ".join(f"{v * 100:.0f}%" for v in seg["pca_explained_variance"])
        + " · Silhouette by k: " + " · ".join(f"k={k}: {v}" for k, v in seg["silhouette"].items())
    )
    prof = pd.DataFrame(seg["profiles"])
    st.subheader("Revenue at risk by segment (next 12 months)")
    st.bar_chart(prof.set_index("name")["revenue_at_risk_12m"])
    st.subheader("Segment profiles")
    table = prof[["name", "customers", "churn_rate", "avg_tenure", "avg_monthly", "avg_services",
                  "revenue_at_risk_12m"]].copy()
    table["churn_rate"] = (table["churn_rate"] * 100).round(1).astype(str) + "%"
    table.columns = ["Segment", "Customers", "Churn rate", "Avg tenure (mo)", "Avg monthly",
                     "Avg services", "Revenue at risk (12m)"]
    st.dataframe(table, hide_index=True)

# ------------------------------------------------------------------ Performance
with tabs["Model performance"]:
    t = metrics["test"]
    cols = st.columns(5)
    cols[0].metric("Selected model", metrics["selected_model"])
    cols[1].metric("Test ROC-AUC", t["roc_auc"])
    cols[2].metric("Recall (churners caught)", f"{t['recall'] * 100:.0f}%")
    cols[3].metric("Precision", f"{t['precision'] * 100:.0f}%")
    cols[4].metric("F1", t["f1"])
    st.subheader("Model comparison")
    comp = pd.DataFrame(
        [{"Model": k, "CV ROC-AUC": v["cv_roc_auc"], "Test ROC-AUC": v["test_roc_auc"]}
         for k, v in metrics["models"].items()]
    )
    st.dataframe(comp, hide_index=True)
    st.caption(
        f"Class imbalance (~{metrics['churn_rate'] * 100:.1f}% churners) is handled with balanced class "
        f"weights and a tuned decision threshold ({metrics['threshold']}) instead of the default 0.5."
    )
    st.subheader("Top churn drivers (permutation importance, drop in ROC-AUC)")
    st.bar_chart(pd.Series(metrics["top_drivers"]).sort_values())
    a, b = st.columns(2)
    if (FIG / "02_roc.png").exists():
        a.image(str(FIG / "02_roc.png"), caption="ROC curves (held-out test set)")
    if (FIG / "03_confusion.png").exists():
        b.image(str(FIG / "03_confusion.png"), caption="Confusion matrix")
    if (FIG / "01_eda.png").exists():
        st.image(str(FIG / "01_eda.png"), caption="Exploratory analysis")

# ------------------------------------------------------------------ Forecast
if "Forecast" in tabs:
    with tabs["Forecast"]:
        fc = json.loads(forecast_path.read_text())
        hist = pd.DataFrame(fc["history"]).set_index("tenure")["rate"].rename("Observed (smoothed)")
        fut = pd.DataFrame(fc["forecast"]).set_index("tenure")
        df = pd.concat([hist, fut["rate"].rename("ARIMA forecast"),
                        fut["lo"].rename("Lower 80%"), fut["hi"].rename("Upper 80%")], axis=1)
        st.subheader(f"ARIMA{tuple(fc['order'])} forecast of churn rate across tenure months")
        st.line_chart(df)
        st.caption(
            f"Hold-out MAE: ARIMA {fc['holdout_mae']} vs naive {fc['naive_mae']}. The dataset has no "
            "calendar dates, so the series is indexed by customer tenure, not by calendar time."
        )

# ------------------------------------------------------------------ Batch
with tabs["Batch scoring"]:
    st.subheader("Batch scoring")
    st.write(
        "Upload a CSV with the original Telco columns (gender, SeniorCitizen, Partner, tenure, "
        "MonthlyCharges, Contract …). You get the file back with **churn_probability**, "
        "**risk_tier** and **revenue_at_risk_12m**, sorted from highest to lowest risk."
    )
    up_file = st.file_uploader("CSV file", type="csv")
    if up_file is not None:
        try:
            scored = score_batch(pd.read_csv(up_file))
        except ValueError as e:
            st.error(str(e))
        except Exception:
            st.error("Could not read that CSV.")
        else:
            st.success(f"Scored {len(scored):,} customers.")
            st.dataframe(scored.head(50), hide_index=True)
            st.download_button("Download scored CSV", scored.to_csv(index=False).encode(),
                               file_name="scored_customers.csv", mime="text/csv")
