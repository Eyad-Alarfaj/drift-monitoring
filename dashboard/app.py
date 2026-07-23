"""
Drift Monitoring Dashboard.

Reads the artifacts produced by the src/ pipeline and renders:
  - Current model health status (green / yellow / red)
  - Drift metrics over time (feature drift share, prediction drift, AUC)
  - Per-feature drift heatmap
  - Reference vs current distribution for the worst offender
  - The alert log

Run:  streamlit run dashboard/app.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DATA = ROOT / "data"

st.set_page_config(page_title="ML Drift Monitor", page_icon="📉", layout="wide")


@st.cache_data
def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    metrics = pd.read_csv(REPORTS / "drift_metrics.csv")
    alerts = pd.read_csv(REPORTS / "alerts.csv")
    ref = pd.read_csv(DATA / "reference.csv")
    batches = {
        p.stem: pd.read_csv(p)
        for p in sorted((DATA / "batches").glob("batch_*.csv"))
    }
    return metrics, alerts, ref, batches


STATUS_COLOR = {"GREEN": "#16a34a", "YELLOW": "#eab308", "RED": "#dc2626"}
STATUS_LABEL = {"GREEN": "Healthy", "YELLOW": "Investigate", "RED": "Model failing"}


def health_banner(status: str, reasons: str) -> None:
    color = STATUS_COLOR[status]
    label = STATUS_LABEL[status]
    st.markdown(
        f"""
        <div style="background:{color};padding:18px 22px;border-radius:10px;
                    color:white;font-family:system-ui;">
          <div style="font-size:13px;opacity:.85;letter-spacing:1px;">CURRENT STATUS</div>
          <div style="font-size:28px;font-weight:700;margin-top:2px;">{label}</div>
          <div style="font-size:14px;opacity:.95;margin-top:6px;">{reasons}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    metrics, alerts, ref, batches = load()

    st.title("📉 ML Drift Monitoring")
    st.caption(
        "Watching a deployed credit-default model as its world changes. "
        "Reference = training distribution. Each batch = one month of new applicants."
    )

    latest_alert = alerts.iloc[-1]
    health_banner(latest_alert["status"], latest_alert["reasons"])

    st.divider()

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest batch", latest_alert["batch"])
    c2.metric("Features drifted",
              f"{metrics.iloc[-1]['dataset_drift_share']*100:.0f}%")
    c3.metric("AUC (current)",
              f"{metrics.iloc[-1]['auc_current']:.3f}",
              delta=f"{-metrics.iloc[-1]['auc_drop']:+.3f}")
    c4.metric("Alerts fired",
              int((alerts["status"] != "GREEN").sum()))

    st.divider()

    # ---- Drift over time -------------------------------------------------
    st.subheader("Drift over time")
    left, right = st.columns(2)

    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=metrics["batch"], y=metrics["dataset_drift_share"] * 100,
            mode="lines+markers", name="% features drifted",
            line=dict(color="#dc2626", width=3),
        ))
        fig.add_hline(y=50, line_dash="dash", line_color="#dc2626",
                      annotation_text="CRIT threshold")
        fig.add_hline(y=25, line_dash="dash", line_color="#eab308",
                      annotation_text="WARN threshold")
        fig.update_layout(height=340, yaxis_title="% of features drifted",
                          margin=dict(t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=metrics["batch"], y=metrics["auc_current"],
            mode="lines+markers", name="AUC (current)",
            line=dict(color="#2563eb", width=3),
        ))
        fig.add_hline(y=metrics["auc_reference"].iloc[0], line_dash="dash",
                      line_color="#64748b",
                      annotation_text="Reference AUC")
        fig.update_layout(height=340, yaxis_title="ROC-AUC",
                          margin=dict(t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    # ---- Per-feature heatmap --------------------------------------------
    st.subheader("Per-feature drift score (heatmap)")
    feat_cols = [c for c in metrics.columns if c.startswith("drift_score__")]
    heat = metrics.set_index("batch")[feat_cols].copy()
    heat.columns = [c.removeprefix("drift_score__") for c in heat.columns]
    fig = px.imshow(
        heat.T, aspect="auto", color_continuous_scale="Reds",
        labels=dict(x="Batch", y="Feature", color="Drift score"),
    )
    fig.update_layout(height=380, margin=dict(t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

    # ---- Distribution comparison ----------------------------------------
    st.subheader("Reference vs current distribution")
    picked_batch = st.selectbox(
        "Batch", list(batches.keys()), index=len(batches) - 1,
    )
    feature_options = [c for c in ref.columns if c != "default"]
    picked_feat = st.selectbox("Feature", feature_options,
                               index=feature_options.index("debt_ratio"))
    cur_df = batches[picked_batch]
    dist = pd.concat([
        ref[[picked_feat]].assign(dataset="reference"),
        cur_df[[picked_feat]].assign(dataset=picked_batch),
    ])
    fig = px.histogram(dist, x=picked_feat, color="dataset", barmode="overlay",
                       nbins=40, opacity=0.6,
                       color_discrete_map={"reference": "#64748b",
                                           picked_batch: "#dc2626"})
    fig.update_layout(height=340, margin=dict(t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

    # ---- Alert log ------------------------------------------------------
    st.subheader("Alert log")
    def _row_style(row: pd.Series) -> list[str]:
        color = {"GREEN": "#dcfce7", "YELLOW": "#fef9c3", "RED": "#fee2e2"}[row["status"]]
        return [f"background-color: {color}"] * len(row)
    st.dataframe(
        alerts.style.apply(_row_style, axis=1),
        use_container_width=True, hide_index=True,
    )

    with st.expander("What am I looking at?"):
        st.markdown("""
- **Feature drift** — the shape of incoming data has changed from what the model was trained on. Detected with statistical tests per feature (Evidently).
- **Prediction drift** — the model is now outputting a different distribution of scores than before. Often the earliest signal.
- **AUC drop** — real performance decay, only measurable when ground-truth labels arrive later. The gold standard.
- **Concept drift** — same inputs, different outputs. Feature drift can miss this; that's why we watch prediction drift and AUC together.
        """)


if __name__ == "__main__":
    main()
