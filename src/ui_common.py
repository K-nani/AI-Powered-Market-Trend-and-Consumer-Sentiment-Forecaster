"""Shared UI Components, Modern Enterprise Styling, and Navigation Controls."""

import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from typing import Dict, Any, List, Tuple
from src.data.csv_ingestion import (
    build_market_dataset_from_reviews,
    discover_local_csv_files,
    discover_processed_datasets,
    load_processed_dataset,
)


def setup_page(title: str, icon: str = "📈"):
    """Sets standard page config with wide layout and modern styling."""
    st.set_page_config(
        page_title=f"{title} | AI Market Trend & Sentiment Forecaster",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded"
    )
    apply_enterprise_styling()


def apply_enterprise_styling():
    """Injects high-end, modern SaaS dark aesthetic with glowing neon accents."""
    st.markdown(
        """
        <style>
        /* Import Inter Font */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Modern Glassmorphic Container Cards */
        .metric-card {
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.7), rgba(15, 23, 42, 0.85));
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 12px;
            padding: 16px 20px;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
            transition: all 0.25s ease-in-out;
            margin-bottom: 12px;
        }
        .metric-card:hover {
            border-color: rgba(99, 102, 241, 0.5);
            box-shadow: 0 12px 30px -5px rgba(99, 102, 241, 0.25);
            transform: translateY(-2px);
        }
        .metric-label {
            font-size: 0.80rem;
            text-transform: uppercase;
            font-weight: 600;
            letter-spacing: 0.08em;
            color: #94a3b8;
            margin-bottom: 6px;
        }
        .metric-value {
            font-size: 1.85rem;
            font-weight: 800;
            color: #f8fafc;
            letter-spacing: -0.02em;
        }
        .metric-sub {
            font-size: 0.82rem;
            color: #10b981;
            font-weight: 600;
            margin-top: 4px;
        }
        .metric-sub-negative {
            font-size: 0.82rem;
            color: #ef4444;
            font-weight: 600;
            margin-top: 4px;
        }

        /* Enterprise Banner Hero */
        .hero-banner {
            background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 70%, #020617 100%);
            border: 1px solid rgba(99, 102, 241, 0.3);
            border-radius: 16px;
            padding: 24px 32px;
            margin-bottom: 24px;
            box-shadow: 0 20px 40px -15px rgba(15, 23, 42, 0.6);
        }
        .hero-title {
            font-size: 2.1rem;
            font-weight: 800;
            color: #ffffff;
            margin: 0;
            letter-spacing: -0.03em;
        }
        .hero-sub {
            font-size: 1.05rem;
            color: #94a3b8;
            margin-top: 6px;
            margin-bottom: 14px;
        }
        .badge-pill {
            display: inline-block;
            background: rgba(99, 102, 241, 0.25);
            border: 1px solid rgba(129, 140, 248, 0.5);
            color: #e0e7ff;
            padding: 4px 14px;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-right: 8px;
        }
        .badge-live {
            background: rgba(16, 185, 129, 0.25);
            border: 1px solid rgba(52, 211, 153, 0.5);
            color: #a7f3d0;
        }

        /* Live Ticker Bar */
        .ticker-wrap {
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid rgba(51, 65, 85, 0.6);
            border-radius: 8px;
            padding: 10px 16px;
            margin-bottom: 20px;
            font-size: 0.85rem;
            color: #cbd5e1;
            display: flex;
            align-items: center;
            overflow-x: hidden;
            white-space: nowrap;
        }
        .ticker-badge {
            background: #ef4444;
            color: #ffffff;
            padding: 2px 8px;
            border-radius: 4px;
            font-weight: 700;
            font-size: 0.72rem;
            margin-right: 12px;
            animation: pulse 2s infinite;
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }
        </style>
        """,
        unsafe_allow_html=True
    )


def _load_file_dataset(file_path: str, engine_type: str = "bert") -> Dict[str, Any]:
    """Load and cache a local CSV/JSON dataset from the data/ directory."""
    cache = st.session_state.setdefault("file_dataset_cache", {})
    cache_key = f"{file_path}::{engine_type}"
    if cache_key not in cache:
        raw_df = pd.read_csv(file_path) if file_path.lower().endswith(".csv") else pd.read_json(file_path)
        name = os.path.splitext(os.path.basename(file_path))[0].replace("_", " ").title()
        cache[cache_key] = build_market_dataset_from_reviews(raw_df, dataset_name=name, engine_type=engine_type)
    return cache[cache_key]


def render_sidebar() -> Dict[str, Any]:
    """Renders persistent global configuration controls in the sidebar."""
    st.sidebar.markdown("## ⚡ Forecaster Control")

    # Quick standard review CSV/JSON upload available across all pages
    sidebar_file = st.sidebar.file_uploader(
        "Upload Real Review CSV / JSON",
        type=["csv", "json"],
        key="sidebar_csv_uploader",
        help="Upload any standard review CSV (e.g., text, rating, helpfulness, date) to power all dashboards."
    )
    if sidebar_file is not None:
        sig = f"{sidebar_file.name}_{sidebar_file.size}"
        if st.session_state.get("sidebar_loaded_sig") != sig:
            try:
                raw_df = (
                    pd.read_csv(sidebar_file)
                    if sidebar_file.name.lower().endswith(".csv")
                    else pd.read_json(sidebar_file)
                )
                dataset_name = os.path.splitext(sidebar_file.name)[0]
                st.session_state["custom_dataset"] = build_market_dataset_from_reviews(
                    raw_df, dataset_name=dataset_name, engine_type="bert"
                )
                st.session_state["sidebar_loaded_sig"] = sig
                st.session_state["active_product_id"] = "custom_uploaded"
            except Exception as e:
                st.sidebar.error(f"CSV load error: {e}")

    # Build available dataset options: custom uploaded + pre-processed Amazon 2023 + local data/ files
    options_meta: Dict[str, Dict[str, Any]] = {}
    custom_ds = st.session_state.get("custom_dataset")
    if custom_ds:
        options_meta["custom_uploaded"] = custom_ds["meta"]

    for proc_key, proc_meta in discover_processed_datasets("data/processed").items():
        options_meta[proc_key] = proc_meta

    for fpath in discover_local_csv_files("data"):
        key = f"file::{fpath}"
        fname = os.path.basename(fpath)
        options_meta[key] = {"icon": "📁", "name": f"CSV: {fname}"}

    catalog_keys = list(options_meta.keys())
    if not catalog_keys:
        st.sidebar.warning("No datasets found. Upload a review CSV/JSON above or run scripts/preprocess_amazon_2023.py.")
        st.stop()

    default_id = st.session_state.get("active_product_id")
    default_idx = catalog_keys.index(default_id) if default_id in catalog_keys else 0

    # Global Brand/Product Selector
    # [PPT Slide 12 - Data Pipeline Input]: User picks a product category or real CSV dataset
    selected_prod = st.sidebar.selectbox(
        "Active Market / Brand Sector",
        options=catalog_keys,
        format_func=lambda x: f"{options_meta[x]['icon']} {options_meta[x]['name']}",
        index=default_idx,
    )
    st.session_state["active_product_id"] = selected_prod

    # Sentiment Classification Engine
    # [PPT Slide 13 - Dual Sentiment Engine]: Switch or combine BERT and VADER sentiment engines
    selected_nlp = st.sidebar.radio(
        "Primary NLP Sentiment Engine",
        options=["Transformer BERT (Multi-Head)", "VADER Lexical Rule-Base", "Hybrid Ensemble (Recommended)"],
        index=2,
        help="Selects neural transformer, lexical rule-based, or hybrid ensemble classification."
    )

    # Multi-Channel Filter
    channel_filter = st.sidebar.multiselect(
        "Ingestion Channels",
        options=["Twitter / X", "Amazon Verified Reviews", "Reddit Communities", "Financial & Tech News"],
        default=["Twitter / X", "Amazon Verified Reviews", "Reddit Communities", "Financial & Tech News"]
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🤖 Generative AI Copilot")
    gemini_key = st.sidebar.text_input(
        "Gemini API Key (Optional)",
        type="password",
        placeholder="AIzaSy...",
        help="Optional: Enter a Gemini API Key to enable conversational RAG market synthesis."
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        <div style="font-size: 0.75rem; color: #64748b; line-height: 1.4;">
            <b>System:</b> AI-Powered Market Trend Forecaster<br/>
            <b>Architecture:</b> SentiTSMixer + Bi-LSTM + FAISS RAG<br/>
            <b>Status:</b> Production Active 🟢
        </div>
        """,
        unsafe_allow_html=True
    )

    return {
        "product_id": selected_prod,
        "nlp_engine": selected_nlp,
        "channels": channel_filter,
        "gemini_api_key": gemini_key
    }


def get_active_context(config: Dict[str, Any]) -> Tuple[Dict[str, Any], pd.DataFrame, List[Dict[str, Any]]]:
    """Return (meta, time_series_df, reviews) for uploaded, pre-processed, or local CSV datasets."""
    pid = config["product_id"]
    if pid == "custom_uploaded" and "custom_dataset" in st.session_state:
        ds = st.session_state["custom_dataset"]
        return ds["meta"], ds["df"].copy(), ds["reviews"]
    if pid.startswith("processed::"):
        slug = pid[len("processed::"):]
        cache = st.session_state.setdefault("processed_dataset_cache", {})
        if slug not in cache:
            cache[slug] = load_processed_dataset(slug, "data/processed")
        ds = cache[slug]
        return ds["meta"], ds["df"].copy(), ds["reviews"]
    if pid.startswith("file::"):
        fpath = pid[len("file::"):]
        engine_type = "vader" if "VADER" in config.get("nlp_engine", "") else "bert"
        ds = _load_file_dataset(fpath, engine_type=engine_type)
        return ds["meta"], ds["df"].copy(), ds["reviews"]
    raise ValueError(f"Unknown dataset identifier: {pid}")


def render_banner(title: str, subtitle: str, badge: str = "Enterprise AI Intelligence"):
    """Displays a standardized hero header banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <span class="badge-pill">{badge}</span>
            <span class="badge-pill badge-live">● Live Stream Online</span>
            <h1 class="hero-title">{title}</h1>
            <p class="hero-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_ticker(items: list = None):
    """Renders real-time dataset pulse ticker from active processed datasets."""
    if not items:
        processed = discover_processed_datasets("data/processed")
        if processed:
            items = [
                f"{m['category'].upper()}: {m.get('total_streamed_reviews', m.get('review_count', 0)):,} reviews | "
                f"SentiTSMixer MAPE {m.get('metrics', {}).get('SentiTSMixer', {}).get('MAPE', 0.0):.2f}%"
                for m in processed.values()
            ]
        else:
            items = ["REAL DATA MODE: Upload a standard review CSV/JSON in the sidebar to begin"]
    ticker_text = "  &nbsp;&nbsp;&nbsp;•&nbsp;&nbsp;&nbsp;  ".join(items)
    st.markdown(
        f"""
        <div class="ticker-wrap">
            <span class="ticker-badge">LIVE PULSE</span>
            <span>{ticker_text}</span>
        </div>
        """,
        unsafe_allow_html=True
    )


def format_metric_card(label: str, value: str, delta: str = "", is_positive: bool = True) -> str:
    """HTML helper for high-visibility metric cards."""
    sub_class = "metric-sub" if is_positive else "metric-sub-negative"
    return f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        {f'<div class="{sub_class}">{delta}</div>' if delta else ''}
    </div>
    """
