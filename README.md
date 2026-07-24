# ML Drift Monitoring System

**A production-style monitoring layer for deployed ML models.** It watches a live model, detects when the world it was trained on stops matching the world it's now serving, and raises a clear alert before the model quietly starts making bad decisions.

Built to demonstrate MLOps maturity: real deployment problems rarely come from bad model code — they come from a good model meeting a changed reality.

---

## The problem in one paragraph

A machine learning model is trained on a snapshot of the world. Once deployed, the world keeps moving. Customer behavior shifts, an economic cycle turns, a competitor changes prices, a data pipeline upstream starts formatting a field differently. The model doesn't complain — it just keeps returning predictions, only now those predictions are wrong. This silent failure is called **drift**, and catching it is the difference between a model that adds value for years and one that quietly loses money for months before anyone notices.

There are two flavors:

- **Data drift** — the shape of incoming data no longer matches training data (average customer income drops 30% during a recession).
- **Concept drift** — the *relationship* between inputs and outputs changes (same debt-to-income ratio now means much higher default risk, because household savings buffers have been eroded).

Feature-only monitoring catches the first. Catching the second requires watching predictions and, when possible, real outcomes.

---

## What this project does

Simulates a bank's credit-default model going into production and living through a 6-month recession. Every month a new batch of loan applications arrives. The system:

1. Compares each batch against the reference (training) distribution.
2. Computes drift metrics per feature, on the model's own predictions, and on real performance (AUC) once labels arrive.
3. Applies a traffic-light rule: **GREEN** (healthy) → **YELLOW** (investigate) → **RED** (model failing).
4. Logs alerts with the specific features that drifted and by how much.
5. Renders everything in a Streamlit dashboard so the on-call ML engineer can see the picture in five seconds.

The recession scenario is scripted so that batch 1 is stable and by batch 6 the model is failing — giving the monitoring system something real to detect.

---

## Architecture

```
                 ┌────────────────────┐
                 │  reference.csv     │  training distribution (frozen)
                 └─────────┬──────────┘
                           │
                           ▼
   incoming batch  ──►  detect_drift.py  ──►  drift_metrics.csv
   (batch_NN.csv)        (Evidently)             │
                                                 ▼
                                          alerting.py
                                                 │
                                                 ▼
                                          alerts.csv  ──►  dashboard/app.py
                                                                (Streamlit)
```

Each script is a single-purpose stage. They communicate through files, not memory, so the pipeline is trivially portable to Airflow, Prefect, or a cron job.

### Layout

```
drift-monitoring/
├── src/
│   ├── generate_reference.py   # simulate the training-time distribution
│   ├── train_model.py          # train + save the "deployed" model
│   ├── simulate_batches.py     # 6 months of incoming data, progressive drift
│   ├── detect_drift.py         # Evidently drift + performance reports per batch
│   └── alerting.py             # thresholds → GREEN / YELLOW / RED alerts
├── dashboard/
│   └── app.py                  # Streamlit monitoring UI
├── data/
│   ├── reference.csv           # frozen training-time distribution
│   ├── model.joblib            # deployed model + feature list
│   └── batches/                # 6 monthly incoming batches
├── reports/
│   ├── batch_NN.html           # human-readable Evidently reports
│   ├── drift_metrics.csv       # machine-readable metrics per batch
│   └── alerts.csv              # alert log
├── requirements.txt
└── CLAUDE.md
```

---

## How to run

```bash
pip install -r requirements.txt

# generate the world, train the model, simulate incoming data
python src/generate_reference.py
python src/train_model.py
python src/simulate_batches.py

# score drift and raise alerts
python src/detect_drift.py
python src/alerting.py

# open the dashboard
streamlit run dashboard/app.py
```

The console output of `alerting.py` alone tells the story:

```
[OK  ] batch_01: all clear
[WARN] batch_02: prediction distribution drifted
[CRIT] batch_03: 50% of features drifted | prediction distribution drifted
[CRIT] batch_04: 62% of features drifted | prediction distribution drifted
[CRIT] batch_05: 75% of features drifted | prediction distribution drifted
[CRIT] batch_06: 75% of features drifted | prediction distribution drifted
```

---

## Tech stack

| Layer | Tool | Why |
| --- | --- | --- |
| Model | scikit-learn (LogisticRegression) | Simple, interpretable; monitoring is model-agnostic. |
| Drift detection | [Evidently](https://github.com/evidentlyai/evidently) | Open-source industry standard; handles feature drift, prediction drift, and performance in one API. |
| Data | pandas + numpy | The obvious choice. |
| Dashboard | Streamlit + Plotly | Zero-config UI; the whole team can read a chart. |
| Alerting | Python rules on top of Evidently metrics | Easy to port to Slack / PagerDuty / email. |

---

## What I'd add for a real production system

Everything here is deliberately small enough to read in one sitting. In a real deployment the same skeleton would grow:

- **Automated retraining trigger.** A RED alert opens a PR to retrain on a rolling window (with a champion/challenger comparison before promotion).
- **Real notification sinks.** Wire `alerting.py` to Slack, PagerDuty, and an incident ticket instead of `alerts.csv`.
- **Scheduled runs.** Airflow / Prefect DAG that runs the pipeline nightly against the last 24 h of predictions.
- **Feature store integration.** Pull the reference distribution and the current batch from the same feature store the model reads at inference time.
- **Segmented drift.** Recompute drift per customer segment / region; a single overall number often hides critical local failures.
- **Model registry hooks.** Log every alert against the exact model version (MLflow / SageMaker Model Registry) so you can correlate drift with deploys.
- **Label-arrival tracking.** Real labels lag in credit (months). Track drift on predictions immediately and reconcile with performance metrics as ground truth arrives.

---

## Why this matters

Most production ML failures are not modeling failures — they're monitoring failures. A model that silently degrades for six months causes more damage than a model that never shipped. This project is the smallest defensible version of the tooling that prevents that.
