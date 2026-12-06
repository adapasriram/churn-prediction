"""End-to-end training pipeline for Customer Churn Prediction & Segmentation.

Run:  python train.py
Produces everything the web app needs in models/ and reports/.

Stages
 1. Load + clean + feature engineering
 2. Train/test split (stratified) and model comparison (LogReg, Decision Tree, Random Forest)
    with class-imbalance handling and ROC-AUC based selection
 3. Decision-threshold tuning, evaluation, charts
 4. Interpretable logistic model for per-customer "why" explanations
 5. K-Means + PCA customer segmentation
 6. Linear Regression customer-value model + revenue-at-risk
 7. ARIMA forecast of churn rate across customer-tenure months (needs statsmodels)
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, f1_score, mean_absolute_error,
    precision_score, r2_score, recall_score, roc_auc_score, roc_curve,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import (CATEGORICAL_FEATURES, CLV_FEATURES, FEATURES, NUMERIC_FEATURES,
                    SEGMENT_FEATURES, behaviour_matrix, prepare)

warnings.filterwarnings("ignore")
SEED = 42
ROOT = Path(__file__).parent
DATA = ROOT / "data" / "telco_churn.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
for p in (MODELS, FIG):
    p.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=130)
    plt.close()


# ---------------------------------------------------------------- 1. data
raw = pd.read_csv(DATA)
df = prepare(raw)
df["y"] = (df["Churn"] == "Yes").astype(int)
print(f"Rows: {len(df)}  | churn rate: {df['y'].mean():.3%}")

# EDA charts
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
df.groupby("Contract")["y"].mean().mul(100).reindex(["Month-to-month", "One year", "Two year"]).plot.bar(ax=ax[0], color="#4C78A8")
ax[0].set_title("Churn rate by contract (%)"); ax[0].set_xlabel("")
df.groupby("InternetService")["y"].mean().mul(100).plot.bar(ax=ax[1], color="#F58518")
ax[1].set_title("Churn rate by internet service (%)"); ax[1].set_xlabel("")
sns.kdeplot(data=df, x="tenure", hue="Churn", fill=True, common_norm=False, ax=ax[2])
ax[2].set_title("Tenure distribution (months)")
savefig("01_eda.png")

# ---------------------------------------------------------------- 2. models
X, y = df[FEATURES], df["y"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

pre = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC_FEATURES),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
])
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

candidates = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, class_weight="balanced"),
        {"clf__C": [0.05, 0.1, 0.5, 1, 5]},
    ),
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        {"clf__max_depth": [3, 4, 5, 7], "clf__min_samples_leaf": [10, 30, 60]},
    ),
    "Random Forest": (
        RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
        {"clf__max_depth": [6, 8, 12], "clf__min_samples_leaf": [3, 8, 15]},
    ),
}

results, fitted = {}, {}
for name, (est, grid) in candidates.items():
    pipe = Pipeline([("pre", pre), ("clf", est)])
    gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1).fit(X_train, y_train)
    proba = gs.predict_proba(X_test)[:, 1]
    results[name] = {
        "cv_roc_auc": round(gs.best_score_, 4),
        "test_roc_auc": round(roc_auc_score(y_test, proba), 4),
        "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
    }
    fitted[name] = gs.best_estimator_
    print(f"{name:20s} CV AUC {gs.best_score_:.4f} | test AUC {results[name]['test_roc_auc']:.4f} | {gs.best_params_}")

best_name = max(results, key=lambda n: results[n]["cv_roc_auc"])   # selected on CV, not on test
best = fitted[best_name]
print("Selected model:", best_name)

# ---------------------------------------------------------------- 3. threshold + evaluation
oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
grid_t = np.arange(0.2, 0.8, 0.01)
threshold = float(grid_t[np.argmax([f1_score(y_train, oof >= t) for t in grid_t])])
proba_test = best.predict_proba(X_test)[:, 1]
pred_test = (proba_test >= threshold).astype(int)

metrics = {
    "selected_model": best_name,
    "threshold": round(threshold, 2),
    "test": {
        "roc_auc": round(roc_auc_score(y_test, proba_test), 4),
        "accuracy": round(accuracy_score(y_test, pred_test), 4),
        "precision": round(precision_score(y_test, pred_test), 4),
        "recall": round(recall_score(y_test, pred_test), 4),
        "f1": round(f1_score(y_test, pred_test), 4),
    },
    "models": results,
    "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    "churn_rate": round(float(y.mean()), 4),
}
print(json.dumps(metrics["test"], indent=2))

plt.figure(figsize=(6, 5))
for name, m in fitted.items():
    fpr, tpr, _ = roc_curve(y_test, m.predict_proba(X_test)[:, 1])
    plt.plot(fpr, tpr, label=f"{name} (AUC {results[name]['test_roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC curves (held-out test set)")
plt.legend(loc="lower right")
savefig("02_roc.png")

ConfusionMatrixDisplay.from_predictions(y_test, pred_test, display_labels=["Stay", "Churn"], cmap="Blues")
plt.title(f"Confusion matrix @ threshold {threshold:.2f}")
savefig("03_confusion.png")

# Permutation importance on raw columns (model-agnostic, so it works for any best model)
pi = permutation_importance(best, X_test, y_test, scoring="roc_auc", n_repeats=8, random_state=SEED, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)
plt.figure(figsize=(7, 5))
imp.head(10)[::-1].plot.barh(color="#54A24B")
plt.title("Top drivers of churn (permutation importance, drop in AUC)")
savefig("04_importance.png")
metrics["top_drivers"] = {k: round(float(v), 4) for k, v in imp.head(10).items()}

# ---------------------------------------------------------------- 4. interpretable model for explanations
explain = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=results["Logistic Regression"]["best_params"]["C"]))])
explain.fit(X_train, y_train)

# Refit the selected model + explainer on ALL data for deployment (metrics above stay honest: they are from the held-out split)
from sklearn.base import clone
best_final = clone(best).fit(X, y)
explain_final = clone(explain).fit(X, y)
joblib.dump(best_final, MODELS / "churn_model.joblib")
joblib.dump(explain_final, MODELS / "explain_model.joblib")

# ---------------------------------------------------------------- 5. segmentation
B = behaviour_matrix(df)
S = B[SEGMENT_FEATURES]
seg_scaler = StandardScaler().fit(S)
S_scaled = seg_scaler.transform(S)
sil = {}
for k in range(3, 7):
    sil[k] = silhouette_score(S_scaled, KMeans(k, n_init=10, random_state=SEED).fit_predict(S_scaled))
best_k = max(sil, key=sil.get)
print("Silhouette by k:", {k: round(v, 3) for k, v in sil.items()}, "-> k =", best_k)
km = KMeans(best_k, n_init=20, random_state=SEED).fit(S_scaled)
df["segment"] = km.labels_
pca = PCA(2, random_state=SEED).fit(S_scaled)
coords = pca.transform(S_scaled)

prof = df.assign(**{c: B[c] for c in ["contract_months", "is_fiber", "autopay"]}).groupby("segment").agg(
    customers=("y", "size"), churn_rate=("y", "mean"), avg_tenure=("tenure", "mean"),
    avg_monthly=("MonthlyCharges", "mean"), avg_services=("num_services", "mean"),
    avg_contract_months=("contract_months", "mean"), fiber_share=("is_fiber", "mean"),
)


def name_segment(r):
    """Descriptive, data-driven name: tenure band / bill level / contract style."""
    tenure = "New" if r.avg_tenure < 18 else ("Mid-tenure" if r.avg_tenure <= 40 else "Long-tenure")
    bill = "low bill" if r.avg_monthly < 50 else ("mid bill" if r.avg_monthly < 80 else "high bill")
    contract = ("month-to-month" if r.avg_contract_months < 6
                else "mixed contracts" if r.avg_contract_months <= 15 else "long contracts")
    return f"{tenure} | {bill} | {contract}"


names = {int(i): name_segment(r) for i, r in prof.iterrows()}
# guarantee unique names even if two clusters land in the same bands
seen = {}
for i in sorted(names):
    n = names[i]
    seen[n] = seen.get(n, 0) + 1
    if seen[n] > 1:
        names[i] = f"{n} ({prof.loc[i, 'avg_services']:.0f} svc)"
prof["name"] = prof.index.map(names)
print(prof.round(2))

plt.figure(figsize=(7, 5))
for i in sorted(names):
    m = df["segment"] == i
    plt.scatter(coords[m, 0], coords[m, 1], s=6, alpha=0.5, label=f"{names[i]} ({prof.loc[i,'churn_rate']:.0%} churn)")
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("Customer segments (K-Means, PCA view)")
plt.legend(markerscale=3, fontsize=8)
savefig("05_segments.png")

sample = df.sample(1200, random_state=SEED).index
segments_json = {
    "k": int(best_k),
    "silhouette": {int(k): round(float(v), 3) for k, v in sil.items()},
    "pca_explained_variance": [round(float(v), 3) for v in pca.explained_variance_ratio_],
    "profiles": [
        {"id": int(seg_id), "name": r["name"], "customers": int(r["customers"]),
         "churn_rate": round(float(r["churn_rate"]), 4),
         "avg_tenure": round(float(r["avg_tenure"]), 1), "avg_monthly": round(float(r["avg_monthly"]), 2),
         "avg_services": round(float(r["avg_services"]), 1),
         "avg_contract_months": round(float(r["avg_contract_months"]), 1)}
        for seg_id, r in prof.iterrows()
    ],
    "points": [{"x": round(float(coords[df.index.get_loc(i), 0]), 3), "y": round(float(coords[df.index.get_loc(i), 1]), 3),
                "s": int(df.loc[i, "segment"])} for i in sample],
}
joblib.dump({"scaler": seg_scaler, "kmeans": km, "pca": pca, "names": names}, MODELS / "segmenter.joblib")

# ---------------------------------------------------------------- 6. value model (Linear Regression)
# Target: TotalCharges = revenue the customer has actually generated so far (realised value).
# Honest caveat: it is driven mostly by tenure x monthly price, so R^2 is high by construction.
C = B[CLV_FEATURES]
C_tr, C_te, v_tr, v_te = train_test_split(C, df["TotalCharges"], test_size=0.2, random_state=SEED)
clv = LinearRegression().fit(C_tr, v_tr)
clv_metrics = {"r2": round(r2_score(v_te, clv.predict(C_te)), 4), "mae": round(mean_absolute_error(v_te, clv.predict(C_te)), 2)}
print("Value model:", clv_metrics)
clv = LinearRegression().fit(C, df["TotalCharges"])
joblib.dump(clv, MODELS / "clv_model.joblib")
metrics["value_model"] = clv_metrics

# Revenue at risk (next 12 months) = monthly bill x 12 x churn probability.
# Out-of-fold probabilities: every customer is scored by a model that never saw them (no optimistic in-sample bias).
df["churn_prob"] = cross_val_predict(clone(best), X, y, cv=cv, method="predict_proba")[:, 1]
df["revenue_at_risk_12m"] = df["MonthlyCharges"] * 12 * df["churn_prob"]
seg_rev = df.groupby("segment")["revenue_at_risk_12m"].sum().round(0)
for p in segments_json["profiles"]:
    p["revenue_at_risk_12m"] = float(seg_rev[p["id"]])
metrics["total_revenue_at_risk_12m"] = float(df["revenue_at_risk_12m"].sum().round(0))

# ---------------------------------------------------------------- 7. ARIMA forecast
# NOTE: the Telco file has no calendar dates. The only time-like axis is customer tenure (months).
# We build the churn-rate-by-tenure-month series and forecast its continuation. It is a tenure-indexed
# series, NOT a calendar time series - describe it that way in interviews.
forecast_json = None
try:
    from statsmodels.tsa.arima.model import ARIMA
    s = df[df["tenure"] > 0].groupby("tenure")["y"].mean()
    s = s.rolling(3, min_periods=1, center=True).mean()
    train_s, hold = s.iloc[:-12], s.iloc[-12:]
    best_order, best_aic = None, np.inf
    for order in [(1, 1, 1), (2, 1, 1), (1, 1, 2), (2, 1, 2), (0, 1, 1)]:
        try:
            aic = ARIMA(train_s.values, order=order).fit().aic
            if aic < best_aic:
                best_order, best_aic = order, aic
        except Exception:
            pass
    fc_hold = ARIMA(train_s.values, order=best_order).fit().forecast(12)
    mae_arima = float(np.mean(np.abs(fc_hold - hold.values)))
    mae_naive = float(np.mean(np.abs(train_s.values[-1] - hold.values)))
    final = ARIMA(s.values, order=best_order).fit()
    fc = final.get_forecast(12)
    ci = fc.conf_int(alpha=0.2)
    forecast_json = {
        "order": list(best_order), "holdout_mae": round(mae_arima, 4), "naive_mae": round(mae_naive, 4),
        "history": [{"tenure": int(t), "rate": round(float(v), 4)} for t, v in s.items()],
        "forecast": [{"tenure": int(s.index[-1] + i + 1), "rate": round(float(fc.predicted_mean[i]), 4),
                      "lo": round(float(ci[i, 0]), 4), "hi": round(float(ci[i, 1]), 4)} for i in range(12)],
    }
    plt.figure(figsize=(8, 4))
    plt.plot(s.index, s.values * 100, label="Observed (smoothed)")
    plt.plot([x["tenure"] for x in forecast_json["forecast"]], [x["rate"] * 100 for x in forecast_json["forecast"]], "r--", label="ARIMA forecast")
    plt.fill_between([x["tenure"] for x in forecast_json["forecast"]], [x["lo"] * 100 for x in forecast_json["forecast"]],
                     [x["hi"] * 100 for x in forecast_json["forecast"]], color="red", alpha=0.15)
    plt.xlabel("Customer tenure (months)"); plt.ylabel("Churn rate (%)"); plt.title(f"ARIMA{best_order} churn-rate forecast over tenure")
    plt.legend()
    savefig("06_arima.png")
    print("ARIMA", best_order, "holdout MAE", round(mae_arima, 4), "vs naive", round(mae_naive, 4))
except ImportError:
    print("statsmodels not installed -> ARIMA step skipped (pip install statsmodels, then re-run)")

# ---------------------------------------------------------------- save artifacts for the app
meta = {
    "metrics": metrics,
    "options": {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL_FEATURES if c != "tenure_group"},
    "numeric_ranges": {
        "tenure": [0, int(df.tenure.max())],
        "MonthlyCharges": [round(float(df.MonthlyCharges.min()), 2), round(float(df.MonthlyCharges.max()), 2)],
    },
    "avg_total_by_tenure_hint": "TotalCharges is estimated as tenure x MonthlyCharges when not provided.",
}
(REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
(REPORTS / "segments.json").write_text(json.dumps(segments_json))
if forecast_json:
    (REPORTS / "forecast.json").write_text(json.dumps(forecast_json))
(MODELS / "meta.json").write_text(json.dumps(meta, indent=2))

# scored customer list (handy for the dashboard / Excel / Power BI)
out = df[["customerID", "tenure", "Contract", "MonthlyCharges", "churn_prob", "revenue_at_risk_12m", "segment", "Churn"]].copy()
out["segment_name"] = out["segment"].map(names)
out.sort_values("revenue_at_risk_12m", ascending=False).to_csv(REPORTS / "scored_customers.csv", index=False)
print("\nDone. Artifacts written to models/ and reports/.")
