"""AI-Powered Market Trend & Consumer Sentiment Forecaster.

Central Command Center & Executive Intelligence Portal.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

from src.ui_common import setup_page, render_sidebar, render_banner, render_ticker, format_metric_card, get_active_context
from src.data.csv_ingestion import discover_processed_datasets, load_processed_dataset


setup_page("Command Center", "🚀")
config = render_sidebar()

# Live Ticker
render_ticker()

render_banner(
    title="AI-Powered Market Trend & Consumer Sentiment Forecaster",
    subtitle="Enterprise Multi-Channel Consumer Intelligence, Aspect Sentiment Analysis, and Deep Demand Forecasting System",
    badge="Enterprise AI Platform"
)

# [PPT Slide 12 - Data Pipeline]: Load active product category or uploaded real CSV dataset
active_meta, df_series, _ = get_active_context(config)

# Global KPI Ribbon
k1, k2, k3, k4 = st.columns(4)
total_vol = active_meta.get("total_streamed_reviews", active_meta.get("review_count", len(df_series)))
mean_nsi = float(df_series["net_sentiment_index"].mean())
mean_rat = float(df_series["average_rating_R"].mean())
tsm_mape = active_meta.get("metrics", {}).get("SentiTSMixer", {}).get("MAPE", 0.0)
with k1:
    st.markdown(format_metric_card("Ingested Real Reviews", f"{total_vol:,}", active_meta["category"], True), unsafe_allow_html=True)
with k2:
    st.markdown(format_metric_card("Mean Sentiment Index (NSI)", f"{mean_nsi:+.2f} / 1.0", f"Avg Rating: {mean_rat:.2f} / 5.0", mean_nsi >= 0), unsafe_allow_html=True)
with k3:
    st.markdown(format_metric_card("Time Horizon Covered", f"{len(df_series)} Periods", f"{df_series['week_label'].iloc[0]} → {df_series['week_label'].iloc[-1]}", True), unsafe_allow_html=True)
with k4:
    st.markdown(format_metric_card("Trained SentiTSMixer MAPE", f"{tsm_mape:.2f}%", "Out-of-Sample Test Accuracy", True), unsafe_allow_html=True)

st.markdown("---")

# Sector Sentiment Leaderboard (built from real processed datasets)
st.markdown("### 🌐 Cross-Sector Market Sentiment Leaderboard")
st.caption("Comparative consumer sentiment and forecasting accuracy across ingested real datasets.")

processed_map = discover_processed_datasets("data/processed")
lead_rows = []
for proc_meta in processed_map.values():
    ds = load_processed_dataset(proc_meta["slug"], "data/processed")
    d_df = ds["df"]
    lead_rows.append({
        "Sector / Dataset": f"{proc_meta['icon']} {proc_meta['name']}",
        "Real Reviews": f"{proc_meta.get('total_streamed_reviews', 0):,}",
        "Mean NSI": round(float(d_df["net_sentiment_index"].mean()), 3),
        "Avg Star Rating": round(float(d_df["average_rating_R"].mean()), 2),
        "Mean Weekly Volume": f"{int(round(d_df['buzz_volume'].mean())):,} reviews/wk",
        "SentiTSMixer MAPE": f"{proc_meta.get('metrics', {}).get('SentiTSMixer', {}).get('MAPE', 0.0):.2f}%",
    })
if not lead_rows:
    lead_rows.append({
        "Sector / Dataset": f"{active_meta['icon']} {active_meta['name']}",
        "Real Reviews": f"{total_vol:,}",
        "Mean NSI": round(mean_nsi, 3),
        "Avg Star Rating": round(mean_rat, 2),
        "Mean Weekly Volume": f"{int(round(df_series['buzz_volume'].mean())):,} reviews/period",
        "SentiTSMixer MAPE": f"{tsm_mape:.2f}%",
    })
st.dataframe(pd.DataFrame(lead_rows), use_container_width=True, hide_index=True)

st.markdown("---")

# Architecture & Pipeline Overview
st.markdown("### 🏛️ Complete System Architecture")

col_arch1, col_arch2 = st.columns([1, 1])

with col_arch1:
    st.markdown(
        """
        ```
        ┌────────────────────────────────────────────────────────┐
        │ 1. Multi-Source Ingestion & Scraping Engine            │
        │ - Twitter / X Social Buzz Feed                         │
        │ - Amazon Verified Reviews                              │
        │ - Reddit Communities (r/technology, r/smartphones)     │
        │ - Financial & Tech News RSS                            │
        └───────────────────────────┬────────────────────────────┘
                                    │
                                    ▼
        ┌────────────────────────────────────────────────────────┐
        │ 2. NLP & Aspect-Based Sentiment Analysis (ABSA)        │
        │ - Multi-Head Transformer BERT Probabilities            │
        │ - VADER Lexical Sentiment & Slang Context Rules        │
        │ - Granular Emotion Mining (Joy, Trust, Anger, Sadness) │
        │ - Aspect Extraction (Battery, Build, Price, UI, Speed) │
        └───────────────────────────┬────────────────────────────┘
                                    │
                                    ▼
        ┌────────────────────────────────────────────────────────┐
        │ 3. Unsupervised Topic Modeling & Semantic Clustering   │
        │ - BERTopic Semantic Clustering (UMAP + c-TF-IDF)       │
        │ - Latent Dirichlet Allocation (LDA Topic Mixtures)     │
        │ - Temporal Emerging Trends & Topic Velocity Tracking   │
        └───────────────────────────┬────────────────────────────┘
                                    │
                                    ▼
        ┌────────────────────────────────────────────────────────┐
        │ 4. Deep Trend Forecasting & RAG Knowledge Retrieval   │
        │ - SentiTSMixer (Time-Mixing & Feature-Mixing MLPs)     │
        │ - Bidirectional LSTM Neural Networks & ARIMA Baselines │
        │ - FAISS Dense Vector Database & Gemini LLM RAG Copilot │
        └────────────────────────────────────────────────────────┘
        ```
        """
    )

with col_arch2:
    st.markdown("#### 🧭 Specialized Navigation Suite")
    st.markdown(
        """
        Navigate to any of the 8 dedicated operational dashboards using the left sidebar:
        
        1. **🌐 Live Market Pulse**: Real-time streaming simulation, sentiment velocity gauge, and channel breakdown.
        2. **🔬 Aspect Sentiment Lab**: Aspect-Based Sentiment Analysis (ABSA) across battery, build, price, and emotions.
        3. **🧠 Topic Modeling (BERTopic & LDA)**: Semantic 2D UMAP cluster projections, c-TF-IDF keywords, and topic evolution.
        4. **📈 Deep Trend Forecaster**: SentiTSMixer & Bi-LSTM demand predictions with 12–24 week interactive horizons.
        5. **🏆 Model Evaluation Arena**: Benchmark matrix comparing SentiTSMixer, Bi-LSTM, and ARIMA across MAPE, MSE, and MAE.
        6. **🤖 RAG AI Market Analyst**: Natural language market Q&A grounded in FAISS vector embeddings and Gemini synthesis.
        7. **🔮 What-If Scenario Simulator**: Stress-test price changes, sentiment crises, and supply chain bullwhip impacts.
        8. **📂 Data Pipeline Studio**: Upload custom datasets, generate synthetic review streams, and export forecast reports.
        """
    )

st.markdown("---")

# Quick Visual Preview of Active Product
# [PPT Slide 12 - Parallel Models]: Plots actual sales alongside SentiTSMixer and Bi-LSTM trajectories
st.markdown(f"### 📊 Active Market Trajectory: {active_meta['name']}")
fig_overview = px.line(
    df_series,
    x="timestamp",
    y=["actual_sales", "sentitsmixer_pred", "bilstm_pred"],
    labels={"value": "Demand (Units/Week)", "variable": "Series", "timestamp": "Timeline"},
    color_discrete_map={
        "actual_sales": "#3b82f6",
        "sentitsmixer_pred": "#10b981",
        "bilstm_pred": "#f59e0b"
    },
    template="plotly_dark"
)
fig_overview.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig_overview, use_container_width=True)
