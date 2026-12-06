"""Dashboard 8: Data Pipeline Studio & ETL Ingestion."""

import os
import streamlit as st
import pandas as pd
import numpy as np
import io

from src.ui_common import setup_page, render_sidebar, render_banner, format_metric_card, get_active_context
from src.data.csv_ingestion import detect_review_columns, build_market_dataset_from_reviews
from src.engine.sentiment_analyzer import sentiment_engine


setup_page("Data Pipeline Studio", "📂")
config = render_sidebar()

meta, active_series, active_reviews = get_active_context(config)

render_banner(
    title=f"Data Pipeline Studio & Ingestion Engine",
    subtitle="Upload multi-channel consumer feedback, generate synthetic evaluation feeds, run automated NLP ETL pipelines, and export forecasts",
    badge="ETL & Data Architecture"
)

tab_upload, tab_synthetic, tab_pipeline, tab_export = st.tabs([
    "📤 Custom Data Ingestion",
    "⚡ Synthetic Stream Generator",
    "⚙️ Interactive NLP Pipeline Visualizer",
    "💾 Export Intelligence Reports"
])

with tab_upload:
    st.markdown("### 📥 Ingest Standard Customer Review CSV / JSON")
    st.markdown(
        """
        Upload any standard review **CSV** or **JSON** file (Amazon, Flipkart, Kaggle, Trustpilot, or custom exports).
        Columns are auto-detected (e.g., `text`/`review_text`/`Text`, `rating`/`Score`/`overall`, `helpfulness`/`HelpfulnessNumerator`/`votes`, `timestamp`/`date`/`Time`, and optional `channel`/`sales`).
        """
    )

    uploaded_file = st.file_uploader("Choose a CSV or JSON file", type=["csv", "json"])

    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                user_df = pd.read_csv(uploaded_file)
            else:
                user_df = pd.read_json(uploaded_file)

            st.success(f"Successfully loaded {len(user_df):,} records from {uploaded_file.name}!")
            st.dataframe(user_df.head(5), use_container_width=True)

            detected = detect_review_columns(user_df)
            col_options = ["(None)"] + list(user_df.columns)

            with st.expander("🧭 Column Mapping (Auto-Detected)", expanded=True):
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    text_choice = st.selectbox(
                        "Review Text *",
                        options=list(user_df.columns),
                        index=list(user_df.columns).index(detected["text"]) if detected["text"] in user_df.columns else 0,
                    )
                with m2:
                    rat_choice = st.selectbox(
                        "Rating (1–5)",
                        options=col_options,
                        index=col_options.index(detected["rating"]) if detected["rating"] in col_options else 0,
                    )
                with m3:
                    help_choice = st.selectbox(
                        "Helpfulness / Votes",
                        options=col_options,
                        index=col_options.index(detected["helpfulness"]) if detected["helpfulness"] in col_options else 0,
                    )
                with m4:
                    ts_choice = st.selectbox(
                        "Timestamp / Date",
                        options=col_options,
                        index=col_options.index(detected["timestamp"]) if detected["timestamp"] in col_options else 0,
                    )

                m5, m6, m7, m8 = st.columns(4)
                with m5:
                    ch_choice = st.selectbox(
                        "Channel / Source",
                        options=col_options,
                        index=col_options.index(detected["channel"]) if detected["channel"] in col_options else 0,
                    )
                with m6:
                    sales_choice = st.selectbox(
                        "Sales / Units (Optional)",
                        options=col_options,
                        index=col_options.index(detected["sales"]) if detected["sales"] in col_options else 0,
                    )
                with m7:
                    unit_price_in = st.number_input("Unit Price ($)", min_value=1.0, value=99.0, step=10.0)
                with m8:
                    max_rows_in = st.number_input("Max Rows to Process", min_value=50, max_value=5000, value=min(1500, max(50, len(user_df))), step=100)

            if st.button("🚀 Run Pipeline & Activate Across All Dashboards", type="primary"):
                with st.spinner("Running NLP cleaning, ABSA, weekly aggregation, and SentiTSMixer + ARIMA forecasting..."):
                    custom_map = {
                        "text": text_choice,
                        "rating": None if rat_choice == "(None)" else rat_choice,
                        "helpfulness": None if help_choice == "(None)" else help_choice,
                        "timestamp": None if ts_choice == "(None)" else ts_choice,
                        "channel": None if ch_choice == "(None)" else ch_choice,
                        "sales": None if sales_choice == "(None)" else sales_choice,
                    }
                    engine_type = "vader" if "VADER" in config.get("nlp_engine", "") else "bert"
                    dataset_name = os.path.splitext(uploaded_file.name)[0]
                    built = build_market_dataset_from_reviews(
                        user_df,
                        dataset_name=dataset_name,
                        col_map=custom_map,
                        engine_type=engine_type,
                        max_rows=int(max_rows_in),
                        unit_price=float(unit_price_in),
                    )
                    st.session_state["custom_dataset"] = built
                    st.session_state["active_product_id"] = "custom_uploaded"
                    st.session_state["sidebar_loaded_sig"] = f"{uploaded_file.name}_{uploaded_file.size}"

                    st.success(
                        f"Activated **{dataset_name}** ({built['meta']['review_count']} reviews across "
                        f"{built['meta']['period_count']} periods) across all 8 dashboards!"
                    )
                    st.dataframe(pd.DataFrame(built["reviews"]).head(10), use_container_width=True)

        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
    else:
        st.info("💡 **Try with template data:** Download a sample template CSV below, or upload any standard review CSV here or in the left sidebar.")
        sample_df = pd.DataFrame(active_reviews)
        st.download_button(
            label="📥 Download Sample Ingestion Template (CSV)",
            data=sample_df.to_csv(index=False),
            file_name=f"template_{config['product_id']}.csv",
            mime="text/csv"
        )

with tab_synthetic:
    st.markdown("### 🎲 Synthetic Multi-Channel Data Generator")
    st.caption("Generate realistic, high-volume consumer feedback streams for any custom product or benchmark evaluation.")

    syn_col1, syn_col2, syn_col3 = st.columns(3)
    with syn_col1:
        syn_product_name = st.text_input("Product Name", value="Quantum X1 Wireless Earbuds")
    with syn_col2:
        syn_count = st.slider("Record Volume", min_value=50, max_value=500, value=150, step=50)
    with syn_col3:
        syn_bias = st.select_slider("Target Sentiment Bias", options=["Bearish Friction (Negative)", "Neutral Mixed", "Bullish Advocacy (Positive)"], value="Bullish Advocacy (Positive)")

    if st.button("✨ Generate Synthetic Ingestion Stream"):
        with st.spinner("Synthesizing multi-channel review dataset..."):
            np.random.seed(42)
            channels = ["Twitter / X", "Amazon Verified", "Reddit (r/gadgets)", "Tech Review Blog"]
            adjectives_pos = ["revolutionary", "incredible", "seamless", "exceptional", "top-tier", "flawless", "durable"]
            adjectives_neg = ["overpriced", "disappointing", "buggy", "sluggish", "poorly-built", "uncomfortable", "faulty"]

            syn_rows = []
            for i in range(syn_count):
                ch = np.random.choice(channels, p=[0.4, 0.35, 0.15, 0.1])
                is_pos = (syn_bias == "Bullish Advocacy (Positive)") or (syn_bias == "Neutral Mixed" and np.random.rand() > 0.4)
                
                if is_pos:
                    adj = np.random.choice(adjectives_pos)
                    txt = f"The {syn_product_name} is truly {adj}. Battery endurance is top-notch and setup was effortless."
                    rating = np.random.choice([4.0, 4.5, 5.0])
                    sentiment_tag = "Positive"
                else:
                    adj = np.random.choice(adjectives_neg)
                    txt = f"Experiencing {adj} build quality on the {syn_product_name}. Bluetooth drops frequently and customer support was unhelpful."
                    rating = np.random.choice([1.0, 1.5, 2.0, 2.5])
                    sentiment_tag = "Negative"

                votes = int(np.random.exponential(18))
                syn_rows.append({
                    "id": f"SYN_{i+1:04d}",
                    "product": syn_product_name,
                    "channel": ch,
                    "rating": rating,
                    "helpfulness_votes": votes,
                    "sentiment": sentiment_tag,
                    "text": txt
                })

            df_syn = pd.DataFrame(syn_rows)
            st.success(f"Generated {len(df_syn)} synthetic consumer reviews!")
            st.dataframe(df_syn.head(10), use_container_width=True)

            st.download_button(
                label="⬇️ Download Generated Synthetic Corpus (CSV)",
                data=df_syn.to_csv(index=False),
                file_name=f"synthetic_{syn_product_name.lower().replace(' ', '_')}.csv",
                mime="text/csv"
            )

with tab_pipeline:
    # [PPT Slide 12 & Slide 13]: Visualizes Dual Sentiment Inference, Eq. 8-10 normalization, and SentiTSMixer prep
    st.markdown("### ⚙️ End-to-End NLP ETL Pipeline Visualizer")
    st.caption("Inspect each discrete transformation applied to consumer feedback before time-series injection.")

    st.markdown(
        """
        ```
        [Raw Multi-Channel Ingest]
                   │
                   ▼  (1) Text Normalization: Regex noise removal, lowercasing, punctuation handling
        [Cleaned Canonical String]
                   │
                   ▼  (2) Tokenization & Lemmatization: WordPiece + NLTK token stream
        [Filtered Term Tokens]
                   │
                   ▼  (3) Dual Sentiment Inference: BERT Softmax + VADER Context Rules
        [Continuous Valence Score]
                   │
                   ▼  (4) Standardized Feature Scaling: Eq. 8 (0..1), Eq. 9 (1..5), Eq. 10 (Helpfulness)
        [Normalized Vectors: R, S, H, SC]
                   │
                   ▼  (5) Temporal Aggregation: Weekly Resampling & SentiTSMixer Input Prep
        [Forecasting Model Ready Tensor (T, C)]
        ```
        """
    )

with tab_export:
    st.markdown("### 💾 Export Processed Series & Forecast Outputs")
    st.caption("Download the complete historical time-series, multi-model predictions, and market signals.")

    fmt = st.radio("Choose Export Format", ["CSV", "JSON"], horizontal=True)

    if fmt == "CSV":
        csv_bytes = active_series.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Forecasting Dataset (CSV)",
            data=csv_bytes,
            file_name=f"market_forecast_{config['product_id']}.csv",
            mime="text/csv"
        )
    else:
        json_bytes = active_series.to_json(orient="records", date_format="iso").encode("utf-8")
        st.download_button(
            label="⬇️ Download Forecasting Dataset (JSON)",
            data=json_bytes,
            file_name=f"market_forecast_{config['product_id']}.json",
            mime="application/json"
        )
