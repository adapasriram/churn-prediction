# Customer Churn Prediction & Segmentation

End-to-end machine learning project on the IBM Telco Customer Churn dataset (7,043 customers, 21 columns).
It predicts which customers are likely to leave, groups customers into segments, estimates the revenue at
risk, and serves everything through a live web app (React frontend + Flask API).

**Stack:** Python, Pandas, NumPy, Scikit-learn, Statsmodels (ARIMA), Flask, React, Gunicorn

---

## 1. What the project does

| Part | What it does | Where |
|---|---|---|
| Data cleaning | Fixes 11 blank `TotalCharges` values (new customers with tenure 0) | `common.py` |
| Feature engineering | `num_services`, `avg_monthly_spend`, `charge_ratio`, `tenure_group` | `common.py` |
| Model comparison | Logistic Regression, Decision Tree, Random Forest, tuned with 5-fold CV | `train.py` |
| Class imbalance | 26.5% churners → balanced class weights + tuned decision threshold (0.53) | `train.py` |
| Explainability | Permutation importance (global) + logistic coefficients (per customer) | `train.py`, `server.py` |
| Segmentation | K-Means (k chosen by silhouette) + PCA for the 2-D view | `train.py` |
| Customer value | Linear Regression on realised revenue + 12-month revenue at risk | `train.py` |
| Forecasting | ARIMA on churn rate across customer-tenure months | `train.py` |
| Live app | Predict one customer, view segments/metrics, batch-score a CSV | `server.py`, `static/index.html` |

## 2. Results (held-out 20% test set, 1,409 customers)

| Model | CV ROC-AUC | Test ROC-AUC |
|---|---|---|
| Logistic Regression | 0.8458 | 0.8416 |
| Decision Tree | 0.8293 | 0.8337 |
| **Random Forest (selected)** | **0.8481** | **0.8443** |

The model is chosen on cross-validation score, not on the test score. At the tuned threshold (0.53) the
Random Forest catches **75% of churners** (recall 0.75) with precision 0.55, F1 0.63, accuracy 77%.

Main drivers: **contract type** (by far the largest), **tenure**, **internet service (fiber)**,
online security and tech support.

Segments (K-Means, k = 6). The most important one: **new customers on month-to-month plans with a high
bill (1,856 customers) churn at 57%** and account for about 57% of the estimated 12-month revenue at risk
(~$1.39M of ~$2.44M).

## 3. How it works

```
raw CSV ──► clean + features (common.py) ──► train.py ──► models/*.joblib + reports/*.json
                                                              │
browser (React, static/index.html) ◄── JSON ◄── server.py (Flask) loads the saved models
```

`common.py` is used by both training and serving so the app transforms inputs exactly like training did.

## 4. Run it on your computer

Needs Python 3.13 (the versions in `requirements.txt` are the ones used to train the saved models).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py     # optional: retrains everything (~1 min) and also produces the ARIMA forecast
python server.py    # open http://localhost:8000
```

The saved models are already included, so `python server.py` works without retraining. Run
`python train.py` once locally to generate the ARIMA forecast tab before you deploy (the forecast file is
only created when `statsmodels` is installed).

Other devices on your Wi-Fi can open `http://<your-computer-ip>:8000`.

## 5. Get a public URL anyone can open

Pick one. All of them need the project in a GitHub repo first.

### Step 0: push to GitHub (needed for options A and B)

```bash
git init
git add .
git commit -m "Customer churn prediction project"
# create an empty repo on github.com (e.g. churn-prediction), then:
git branch -M main
git remote add origin https://github.com/<your-username>/churn-prediction.git
git push -u origin main
```

### Option A: Render (free, permanent link, recommended)

1. Sign up at render.com with your GitHub account.
2. **New → Web Service** → choose your `churn-prediction` repo.
3. Render reads `render.yaml`. If it asks, set: Runtime **Python**, Build command
   `pip install -r requirements.txt`, Start command
   `gunicorn server:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120`, and an environment variable
   `PYTHON_VERSION` = `3.13.1`.
4. Click **Create Web Service**. After the build finishes you get a link like
   `https://churn-predictor.onrender.com`. That is your public URL; it works on any device.

Free instances go to sleep when idle, so the first visit after a quiet period can take about a minute.
Open the link yourself shortly before sharing it with a recruiter. Check Render's current free-plan terms.

### Option B: Hugging Face Spaces (free, permanent link)

1. Create an account at huggingface.co → **New Space** → SDK **Docker** → Blank.
2. Add these lines at the very top of `README.md` in the Space repo:
   ```
   ---
   title: Churn Predictor
   sdk: docker
   app_port: 7860
   ---
   ```
3. Upload the project files (or `git push` to the Space's repo). The included `Dockerfile` builds and runs
   it. Your URL will be `https://huggingface.co/spaces/<username>/<space-name>`.

### Option C: temporary link from your own laptop (good for a live demo)

Keep `python server.py` running, then in a second terminal:

```bash
# Cloudflare quick tunnel (no account needed)
cloudflared tunnel --url http://localhost:8000
# or ngrok (free account needed)
ngrok http 8000
```

You get a public `https://….trycloudflare.com` (or ngrok) link. It only works while your laptop is on
and the terminal is open, so use A or B for the link on your resume.

## 6. Using the app

- **Predict:** set the customer profile, press the button. You get the churn probability, risk tier,
  segment, 12-month revenue at risk, the factors that raised or lowered the score, and suggested actions.
- **Segments:** scatter plot, profiles table and revenue at risk per segment.
- **Model performance:** metrics, model comparison, ROC curve, confusion matrix, top drivers.
- **Forecast:** ARIMA chart (appears once `reports/forecast.json` exists).
- **Batch scoring:** upload a CSV with the original Telco columns, download it back with probabilities.

API (for reference): `GET /api/meta`, `POST /api/predict`, `POST /api/batch`, `GET /api/segments`,
`GET /api/forecast`, `GET /healthz`.

## 7. Resume bullets (adjust to your own wording)

**Customer Churn Prediction & Segmentation** | Python, Scikit-learn, Pandas, Statsmodels, Flask, React

- Built an end-to-end churn prediction system on the IBM Telco dataset (7,043 customers): cleaned data,
  engineered features, and compared Logistic Regression, Decision Tree and Random Forest with 5-fold CV;
  the best model reached a ROC-AUC of 0.84 on a held-out test set.
- Handled the 26.5% class imbalance with balanced class weights and a tuned decision threshold, catching
  75% of churners; identified contract type, tenure and fiber internet as the main churn drivers.
- Segmented customers with K-Means and PCA (k = 6, silhouette-selected) and found a new,
  month-to-month, high-bill segment with 57% churn accounting for most of the ~$2.4M estimated
  12-month revenue at risk; used Linear Regression for customer value and ARIMA for a churn-rate forecast.
- Deployed a live React + Flask web app (single-customer prediction with explanations, segment dashboard,
  CSV batch scoring) at a public URL.

Put the live link and the GitHub link next to the project title on your resume.

## 8. Be ready to explain (interview notes)

- **Why ROC-AUC and not accuracy?** Only 26.5% of customers churn, so a model that always says "stays"
  is 73.5% accurate and useless. ROC-AUC measures ranking quality independent of the threshold.
- **Why threshold 0.53 instead of 0.5?** It maximises F1 on out-of-fold predictions from the training set.
  A real business would pick it from the cost of a retention offer versus the cost of losing a customer.
- **Why Random Forest if Logistic Regression is almost as good?** The gap is tiny (0.844 vs 0.842).
  Logistic Regression is the simpler model, which is why it is also used for the per-customer explanations.
  Say this openly; it shows judgement.
- **Why is the deployed model trained on all data?** After choosing the model on the split, it is refit on
  all 7,043 rows to use every example. Reported metrics come from the held-out split only.
- **Revenue at risk** = monthly bill × 12 × churn probability, using out-of-fold probabilities.
  It is an estimate, not a forecast of actual losses.

## 9. Limitations (state these honestly)

- **ARIMA axis:** the dataset has no calendar dates. The ARIMA model runs on churn rate by customer
  *tenure month*, not on calendar time, so describe it as "churn-rate pattern across tenure", not as a
  monthly business forecast. Check the hold-out MAE against the naive baseline printed by `train.py`
  before claiming it adds value.
- **Customer value model:** the Linear Regression predicts realised revenue (`TotalCharges`). It scores
  R² ≈ 0.90, but that is mostly because revenue ≈ tenure × monthly price, so treat it as a simple
  value estimate rather than a true lifetime-value model.
- **Data:** a single public sample of one telecom's customers with no dates, so there is no
  time-based validation and no guarantee it transfers to other companies.
- **Explanations** come from a logistic model, not the deployed Random Forest, so they show typical
  direction of effects rather than the Random Forest's exact reasoning.

## 10. Project structure

```
churn-prediction/
├── common.py            # cleaning + feature engineering shared by training and serving
├── train.py             # full ML pipeline; writes models/ and reports/
├── server.py            # Flask API + serves the frontend
├── static/index.html    # React frontend (React via CDN, no build step) + report charts
├── data/telco_churn.csv # IBM Telco Customer Churn dataset
├── models/              # saved model, explainer, segmenter, value model, metadata
├── reports/             # metrics.json, segments.json, scored_customers.csv, figures/
├── requirements.txt  Procfile  render.yaml  Dockerfile
```
