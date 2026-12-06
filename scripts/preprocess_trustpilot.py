"""Enrich Trustpilot Crawlfeeds CSV with missing schema columns, train models, and export processed artifacts.

Adds/normalizes missing fields (`timestamp` from `reviewed_at`, engagement-derived `helpfulness`,
`channel`, `author`, `sentiment`, `aspect`, and weekly `actual_sales` demand proxy), then reuses
`_train_and_eval_models` to train PyTorch SentiTSMixer, Bi-LSTM, SARIMA, and ARIMA.
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.preprocess_amazon_2023 import _train_and_eval_models
from src.engine.aspect_sentiment import aspect_analyzer
from src.engine.feature_importance import compute_rf_feature_importance
from src.engine.sentiment_analyzer import sentiment_engine


DEFAULT_TRUSTPILOT_CSV = os.path.join(PROJECT_ROOT, "data", "Trustpilot_Reviews_Dataset_Crawlfeeds.csv")


def _derive_helpfulness_votes(text: str, rating: float, vader_compound: float) -> int:
    """Derive deterministic helpfulness engagement proxy when source lacks upvote counts.

    Combines informational depth (word count) and polarity/rating extremity, matching
    empirical e-commerce helpfulness patterns while remaining deterministic.
    """
    words = len(text.split())
    depth_score = min(35.0, (words ** 0.75) * 1.4)
    extremity_boost = abs(rating - 3.0) * 4.5 + abs(vader_compound) * 6.0
    # Negative friction warnings typically attract higher community helpfulness votes
    friction_bonus = 5.0 if rating <= 2.0 else 0.0
    return int(max(0, min(65, round(depth_score + extremity_boost + friction_bonus))))


def process_trustpilot_csv(
    csv_path: str = DEFAULT_TRUSTPILOT_CSV,
    slug: str = "trustpilot_reviews_2025",
    start_date: str = "2021-01-01",
    sample_reviews_count: int = 1000,
) -> Dict[str, Any]:
    """Enrich Trustpilot CSV (>= start_date), build weekly series, train models, and save processed artifacts."""
    t0 = time.time()
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Trustpilot CSV not found: {csv_path}")

    raw_df = pd.read_csv(csv_path)
    raw_df["_ts"] = pd.to_datetime(raw_df["reviewed_at"], errors="coerce", utc=True).dt.tz_localize(None)
    raw_df = raw_df.dropna(subset=["_ts"]).copy()

    # Keep only reviews on or after start_date (default 2021-01-01)
    raw_df = raw_df[raw_df["_ts"] >= pd.Timestamp(start_date)].sort_values("_ts").reset_index(drop=True)
    if len(raw_df) < 100:
        raise RuntimeError(f"Too few valid Trustpilot rows from {start_date}: {len(raw_df)}")

    titles = raw_df["review_title"].fillna("").astype(str).str.strip()
    bodies = raw_df["review_text"].fillna("").astype(str).str.strip()
    full_texts = np.where((titles != "") & (titles != bodies), titles + ". " + bodies, bodies)
    ratings = pd.to_numeric(raw_df["rating"], errors="coerce").fillna(4.0).clip(1.0, 5.0).to_numpy(dtype=np.float64)

    # First pass: VADER compound + derived helpfulness votes
    vader_scores = []
    help_votes = []
    for txt, rat in zip(full_texts, ratings):
        vc = sentiment_engine.analyze_vader(str(txt))["compound"]
        vader_scores.append(vc)
        help_votes.append(_derive_helpfulness_votes(str(txt), float(rat), float(vc)))

    max_votes = max(10.0, float(np.percentile(help_votes, 95)))

    timestamps = raw_df["_ts"].tolist()
    brands = raw_df["name"].fillna("Trustpilot Brand").astype(str).tolist()
    langs = raw_df["language"].fillna("en").astype(str).tolist()

    enriched_rows: List[Dict[str, Any]] = []
    agg_rows: List[Dict[str, Any]] = []
    for idx, (ts, brand, lang, txt, rat, hv, vc) in enumerate(
        zip(timestamps, brands, langs, full_texts, ratings, help_votes, vader_scores)
    ):
        txt_s = str(txt)
        proc = sentiment_engine.process_review_record(
            txt_s, rating=float(rat), helpfulness_votes=float(hv), engine_type="bert", max_votes=max_votes
        )
        sc_5 = round(proc["cumulative_mixture_SC"] * 5.0, 3)
        sent_label = "Positive" if vc >= 0.1 else ("Negative" if vc <= -0.1 else "Neutral")
        brand_name = brand.strip() or "Trustpilot Brand"

        enriched_rows.append({
            "id": f"tp_{idx + 1:05d}",
            "company_name": brand_name,
            "channel": "Trustpilot Verified",
            "author": f"TP_Reviewer_{idx + 1:05d}",
            "text": txt_s,
            "rating": round(float(rat), 2),
            "helpfulness": int(hv),
            "sentiment": sent_label,
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "date": ts.strftime("%Y-%m-%d"),
            "normalized_sentiment_S": proc["normalized_sentiment_S"],
            "normalized_helpfulness_H": proc["normalized_helpfulness_H"],
            "cumulative_mixture_SC": sc_5,
            "language": lang,
        })

        agg_rows.append({
            "timestamp": ts,
            "normalized_sentiment_S": proc["normalized_sentiment_S"],
            "average_rating_R": float(rat),
            "helpfulness_index_H": proc["normalized_helpfulness_H"],
            "sentiment_mixture_SC": sc_5,
        })

    # Save enriched CSV with all missing schema columns filled
    enriched_dir = os.path.join(PROJECT_ROOT, "data", "enriched")
    os.makedirs(enriched_dir, exist_ok=True)
    tag = start_date.replace("-", "")
    enriched_csv_path = os.path.join(enriched_dir, f"trustpilot_reviews_from_{tag}_enriched.csv")
    df_enriched = pd.DataFrame(enriched_rows)
    df_enriched.to_csv(enriched_csv_path, index=False)

    # Weekly aggregation
    df_all = pd.DataFrame(agg_rows)
    df_weekly = (
        df_all.groupby(pd.Grouper(key="timestamp", freq="W"))
        .agg(
            normalized_sentiment_S=("normalized_sentiment_S", "mean"),
            average_rating_R=("average_rating_R", "mean"),
            helpfulness_index_H=("helpfulness_index_H", "mean"),
            sentiment_mixture_SC=("sentiment_mixture_SC", "mean"),
            buzz_volume=("normalized_sentiment_S", "count"),
        )
        .reset_index()
    )
    df_weekly = df_weekly[df_weekly["buzz_volume"] >= 10].sort_values("timestamp").reset_index(drop=True)
    df_weekly["week_label"] = df_weekly["timestamp"].dt.strftime("%Y-%m-%d")
    df_weekly["week_number"] = list(range(1, len(df_weekly) + 1))
    df_weekly["normalized_sentiment_S"] = df_weekly["normalized_sentiment_S"].round(3)
    df_weekly["average_rating_R"] = df_weekly["average_rating_R"].round(3)
    df_weekly["helpfulness_index_H"] = df_weekly["helpfulness_index_H"].round(3)
    df_weekly["sentiment_mixture_SC"] = df_weekly["sentiment_mixture_SC"].round(3)
    df_weekly["net_sentiment_index"] = np.clip((df_weekly["normalized_sentiment_S"] - 3.0) / 2.0, -1.0, 1.0).round(3)
    df_weekly["actual_sales"] = df_weekly["buzz_volume"].astype(int)

    rf_importance = compute_rf_feature_importance(
        df_weekly,
        target_col="actual_sales",
        feature_cols=[
            "normalized_sentiment_S",
            "average_rating_R",
            "helpfulness_index_H",
            "sentiment_mixture_SC",
        ],
    )

    model_path = os.path.join(PROJECT_ROOT, "models", f"{slug}_sentitsmixer.pt")
    df_weekly, metrics, loss_history = _train_and_eval_models(df_weekly, rf_importance, model_path)

    # Curate representative sample reviews + ABSA & emotions
    if len(enriched_rows) > sample_reviews_count:
        idxs = np.linspace(0, len(enriched_rows) - 1, sample_reviews_count, dtype=int)
        sampled = [dict(enriched_rows[i]) for i in idxs]
    else:
        sampled = [dict(r) for r in enriched_rows]

    aspect_scores: Dict[str, List[float]] = {}
    emotion_totals: Dict[str, float] = {}
    for r in sampled:
        absa = aspect_analyzer.extract_aspect_sentiments(r["text"])
        emos = aspect_analyzer.extract_emotions(r["text"])
        for ek, ev in emos.items():
            emotion_totals[ek] = emotion_totals.get(ek, 0.0) + ev

        mentioned = [(a, d) for a, d in absa.items() if d["mentioned"]]
        for a, d in absa.items():
            if d["mentioned"]:
                aspect_scores.setdefault(a, []).append(d["normalized_1_to_5"])

        r["aspect"] = max(mentioned, key=lambda x: abs(x[1]["sentiment_score"]))[0] if mentioned else "General"
        r["text"] = r["text"][:1000]

    aspect_summary = {a: round(float(np.mean(vals)), 2) for a, vals in aspect_scores.items() if vals}
    emo_sum = sum(emotion_totals.values()) or 1.0
    emotion_summary = {k: round(v / emo_sum * 100.0, 1) for k, v in emotion_totals.items()}

    out_dir = os.path.join(PROJECT_ROOT, "data", "processed")
    os.makedirs(out_dir, exist_ok=True)
    df_weekly.to_csv(os.path.join(out_dir, f"{slug}_weekly.csv"), index=False)
    pd.DataFrame(sampled).to_csv(os.path.join(out_dir, f"{slug}_reviews.csv"), index=False)

    min_yr = df_enriched["date"].iloc[0][:4]
    max_yr = df_enriched["date"].iloc[-1][:4]
    meta = {
        "id": f"processed::{slug}",
        "slug": slug,
        "name": f"Trustpilot Brand Reviews (Enriched {min_yr}–{max_yr})",
        "category": "Trustpilot Multi-Brand",
        "icon": "⭐",
        "unit_price": 75.0,
        "primary_competitor": "Service & Retail Benchmark",
        "aspects": list(aspect_summary.keys()) or ["Customer Support & Shipping", "Price & Value", "Build Quality & Design"],
        "description": f"Enriched from {len(enriched_rows):,} real Trustpilot reviews ({len(df_weekly)} weeks, {df_enriched['date'].iloc[0]} to {df_enriched['date'].iloc[-1]}).",
        "is_custom": True,
        "is_pretrained": True,
        "total_streamed_reviews": len(enriched_rows),
        "review_count": len(sampled),
        "period_count": len(df_weekly),
        "demand_source": f"Real Weekly Review Demand ({len(enriched_rows):,} reviews)",
        "enriched_csv_path": os.path.relpath(enriched_csv_path, PROJECT_ROOT).replace("\\", "/"),
        "metrics": metrics,
        "feature_importance": rf_importance,
        "aspect_summary": aspect_summary,
        "emotion_summary": emotion_summary,
        "final_train_loss": loss_history[-1] if loss_history else 0.0,
        "model_checkpoint": os.path.relpath(model_path, PROJECT_ROOT).replace("\\", "/"),
        "dataset_signature": f"{slug}_{len(enriched_rows)}_{df_weekly['week_label'].iloc[0]}_{df_weekly['week_label'].iloc[-1]}",
    }
    with open(os.path.join(out_dir, f"{slug}_meta.json"), "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)

    elapsed = round(time.time() - t0, 1)
    print(
        f"[{slug}] Done in {elapsed}s | enriched={len(enriched_rows):,} | weeks={len(df_weekly)} "
        f"| SentiTSMixer MAPE={metrics['SentiTSMixer']['MAPE']}% vs ARIMA MAPE={metrics['ARIMA']['MAPE']}%"
    )
    return meta


def main():
    parser = argparse.ArgumentParser(description="Enrich Trustpilot CSV and train SentiTSMixer.")
    parser.add_argument("--input", default=DEFAULT_TRUSTPILOT_CSV, help="Path to raw Trustpilot CSV")
    parser.add_argument("--slug", default="trustpilot_reviews_2025", help="Output slug in data/processed/")
    parser.add_argument("--start-date", default="2021-01-01", help="Keep reviews on or after YYYY-MM-DD")
    args = parser.parse_args()
    process_trustpilot_csv(csv_path=args.input, slug=args.slug, start_date=args.start_date)


if __name__ == "__main__":
    main()
