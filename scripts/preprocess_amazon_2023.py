"""Offline Streaming Preprocessor & Model Trainer for Amazon Reviews 2023 (.jsonl.gz).

Streams reviews directly from compressed .jsonl.gz files without full extraction,
computes weekly multivariate time series (S, R, H, SC, demand), trains PyTorch
SentiTSMixer and Bi-LSTM alongside SARIMA/ARIMA baselines on an 80/20 split,
and saves compact processed CSV/JSON + model checkpoints for instant dashboard loading.
"""

import argparse
import datetime
import gzip
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

# Ensure project root is importable when invoked as a script
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.engine.aspect_sentiment import aspect_analyzer
from src.engine.baselines import compute_all_metrics, fit_arima_forecast, fit_sarima_forecast
from src.engine.feature_importance import compute_rf_feature_importance
from src.engine.sentiment_analyzer import sentiment_engine
from src.engine.sentitsmixer import SentiTSMixerTorch


DEFAULT_SOURCES = [
    {
        "slug": "amazon_fashion_2023",
        "name": "Amazon Fashion (Real 2023 Dataset)",
        "category": "Fashion & Apparel",
        "icon": "👗",
        "unit_price": 45.0,
        "path": r"C:\Users\konga\Downloads\Compressed\Amazon_Fashion.jsonl.gz",
    },
    {
        "slug": "automotive_2023",
        "name": "Automotive & EV Accessories (Real 2023 Dataset)",
        "category": "Automotive",
        "icon": "🚗",
        "unit_price": 85.0,
        "path": r"C:\Users\konga\Downloads\Compressed\Automotive.jsonl.gz",
    },
    {
        "slug": "cell_phones_2023",
        "name": "Cell Phones & Accessories (Real 2023 Dataset)",
        "category": "Mobile & Accessories",
        "icon": "📱",
        "unit_price": 35.0,
        "path": r"C:\Users\konga\Downloads\Compressed\Cell_Phones_and_Accessories.jsonl.gz",
    },
    {
        "slug": "electronics_2023",
        "name": "Consumer Electronics (Real 2023 Dataset)",
        "category": "Consumer Electronics",
        "icon": "💻",
        "unit_price": 120.0,
        "path": r"C:\Users\konga\Downloads\Compressed\Electronics.jsonl.gz",
    },
]


class BiLSTMForecaster(nn.Module):
    """Bidirectional LSTM baseline for multi-step multivariate demand forecasting."""

    def __init__(self, num_features: int = 5, hidden_size: int = 32, forecast_horizon: int = 4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Linear(hidden_size * 2, forecast_horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def _make_windows(data: np.ndarray, seq_len: int, horizon: int) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(len(data) - seq_len - horizon + 1):
        xs.append(data[i : i + seq_len])
        ys.append(data[i + seq_len : i + seq_len + horizon])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def _train_and_eval_models(
    df_weekly: pd.DataFrame,
    rf_weights: Dict[str, float],
    model_out_path: str,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]], List[float]]:
    """Train PyTorch SentiTSMixer, Bi-LSTM, SARIMA, and ARIMA on 80% Train and evaluate on 20% Test."""
    n = len(df_weekly)
    split_idx = max(12, min(n - 4, int(n * 0.8)))
    df_weekly["split"] = ["Train" if i < split_idx else "Test" for i in range(n)]

    feat_cols = [
        "normalized_sentiment_S",
        "average_rating_R",
        "helpfulness_index_H",
        "sentiment_mixture_SC",
        "actual_sales",
    ]
    raw_mat = df_weekly[feat_cols].to_numpy(dtype=np.float64)
    train_mat = raw_mat[:split_idx]
    col_min = np.min(train_mat, axis=0)
    col_max = np.max(train_mat, axis=0)
    col_span = np.where((col_max - col_min) > 1e-6, col_max - col_min, 1.0)
    scaled_mat = (raw_mat - col_min) / col_span

    sales_min = float(col_min[-1])
    sales_span = float(col_span[-1])

    # Align weights informed by Random Forest MDI (Ghosh et al. Section III-D)
    w_s = max(0.05, rf_weights.get("normalized_sentiment_S", 0.15))
    w_r = max(0.05, rf_weights.get("average_rating_R", 0.15))
    w_h = max(0.05, rf_weights.get("helpfulness_index_H", 0.20))
    w_sc = max(0.15, rf_weights.get("sentiment_mixture_SC", 0.35))
    w_vec = np.array([w_s, w_r, w_h, w_sc, 0.35], dtype=np.float32)
    w_vec = w_vec / w_vec.sum() * 5.0

    seq_len = min(8, max(4, split_idx // 6))
    horizon = 4
    X_np, y_np = _make_windows(scaled_mat[:split_idx], seq_len=seq_len, horizon=horizon)

    torch.manual_seed(42)
    X_t = torch.tensor(X_np, dtype=torch.float32)
    y_t = torch.tensor(y_np, dtype=torch.float32)
    fw_t = torch.tensor(w_vec, dtype=torch.float32)

    # 1. Train SentiTSMixer (PyTorch)
    tsm = SentiTSMixerTorch(seq_len=seq_len, forecast_horizon=horizon, num_features=5, num_layers=2, dropout=0.1)
    opt_tsm = optim.Adam(tsm.parameters(), lr=0.015)
    sch_tsm = optim.lr_scheduler.StepLR(opt_tsm, step_size=50, gamma=0.8)
    loss_fn = nn.MSELoss()

    loss_history: List[float] = []
    tsm.train()
    for _ in range(180):
        opt_tsm.zero_grad()
        out = tsm(X_t, feature_weights=fw_t)
        loss = loss_fn(out, y_t)
        loss.backward()
        opt_tsm.step()
        sch_tsm.step()
        loss_history.append(round(float(loss.item()), 6))

    os.makedirs(os.path.dirname(model_out_path), exist_ok=True)
    torch.save(
        {
            "state_dict": tsm.state_dict(),
            "seq_len": seq_len,
            "forecast_horizon": horizon,
            "num_features": 5,
            "feature_weights": w_vec.tolist(),
            "col_min": col_min.tolist(),
            "col_span": col_span.tolist(),
        },
        model_out_path,
    )

    # Rolling evaluation across full timeline (in-sample + out-of-sample test)
    tsm.eval()
    tsm_preds_scaled = np.copy(scaled_mat[:, -1])
    with torch.no_grad():
        idx = seq_len
        while idx < n:
            win = torch.tensor(scaled_mat[idx - seq_len : idx], dtype=torch.float32).unsqueeze(0)
            out = tsm(win, feature_weights=fw_t).squeeze(0).numpy()[:, -1]
            take = min(horizon, n - idx)
            tsm_preds_scaled[idx : idx + take] = out[:take]
            idx += take
    tsm_pred = np.clip(tsm_preds_scaled * sales_span + sales_min, 0.0, None)

    # 2. Train Bi-LSTM Baseline (PyTorch)
    bilstm = BiLSTMForecaster(num_features=5, hidden_size=32, forecast_horizon=horizon)
    opt_lstm = optim.Adam(bilstm.parameters(), lr=0.015)
    y_sales_t = y_t[:, :, -1]
    bilstm.train()
    for _ in range(140):
        opt_lstm.zero_grad()
        out_l = bilstm(X_t)
        loss_l = loss_fn(out_l, y_sales_t)
        loss_l.backward()
        opt_lstm.step()

    bilstm.eval()
    bilstm_preds_scaled = np.copy(scaled_mat[:, -1])
    with torch.no_grad():
        idx = seq_len
        while idx < n:
            win = torch.tensor(scaled_mat[idx - seq_len : idx], dtype=torch.float32).unsqueeze(0)
            out_l = bilstm(win).squeeze(0).numpy()
            take = min(horizon, n - idx)
            bilstm_preds_scaled[idx : idx + take] = out_l[:take]
            idx += take
    bilstm_pred = np.clip(bilstm_preds_scaled * sales_span + sales_min, 0.0, None)

    # 3. Statistical Baselines: ARIMA & SARIMA
    actual = df_weekly["actual_sales"].to_numpy(dtype=np.float64)
    test_len = n - split_idx
    arima_test = fit_arima_forecast(actual[:split_idx], steps=test_len)
    sarima_test = fit_sarima_forecast(actual[:split_idx], steps=test_len)

    in_sample_smooth = pd.Series(actual[:split_idx]).rolling(2, min_periods=1).mean().to_numpy()
    arima_pred = np.concatenate([in_sample_smooth, np.clip(np.asarray(arima_test, dtype=np.float64), 0.0, None)])[:n]
    sarima_pred = np.concatenate([in_sample_smooth, np.clip(np.asarray(sarima_test, dtype=np.float64), 0.0, None)])[:n]

    df_weekly["sentitsmixer_pred"] = np.round(tsm_pred, 1)
    df_weekly["bilstm_pred"] = np.round(bilstm_pred, 1)
    df_weekly["arima_pred"] = np.round(arima_pred, 1)
    df_weekly["sarima_pred"] = np.round(sarima_pred, 1)

    # Compute real out-of-sample test metrics
    test_mask = df_weekly["split"] == "Test"
    test_act = df_weekly.loc[test_mask, "actual_sales"].to_numpy(dtype=np.float64)
    metrics: Dict[str, Dict[str, float]] = {}
    for label, col in [
        ("SentiTSMixer", "sentitsmixer_pred"),
        ("Bi-LSTM", "bilstm_pred"),
        ("SARIMA", "sarima_pred"),
        ("ARIMA", "arima_pred"),
    ]:
        pred_arr = df_weekly.loc[test_mask, col].to_numpy(dtype=np.float64)
        m = compute_all_metrics(test_act, pred_arr)
        rmse = float(np.sqrt(m["MSE"]))
        mae = float(np.mean(np.abs(test_act - pred_arr)))
        ss_res = float(np.sum((test_act - pred_arr) ** 2))
        ss_tot = float(np.sum((test_act - np.mean(test_act)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-9 else 0.0
        metrics[label] = {
            "MAPE": round(m["MAPE"], 2),
            "RMSE": round(rmse, 2),
            "MAE": round(mae, 2),
            "R2": round(r2, 3),
        }

    return df_weekly, metrics, loss_history


def process_category(
    src_cfg: Dict[str, Any],
    out_dir: str,
    model_dir: str,
    max_scan: int = 80000,
    target_reviews: int = 35000,
    sample_reviews_count: int = 1000,
) -> Dict[str, Any]:
    """Stream a single .jsonl.gz category, aggregate weekly series, train models, and save outputs."""
    t0 = time.time()
    gz_path = src_cfg["path"]
    if not os.path.exists(gz_path):
        raise FileNotFoundError(f"Source file not found: {gz_path}")

    # Filter window: 2019-01-01 to 2022-12-31 (~208 dense weeks)
    min_ms = int(datetime.datetime(2019, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    max_ms = int(datetime.datetime(2022, 12, 31, 23, 59, 59, tzinfo=datetime.timezone.utc).timestamp() * 1000)

    records: List[Dict[str, Any]] = []
    scanned = 0
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            scanned += 1
            if scanned > max_scan or len(records) >= target_reviews:
                break
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            ts_ms = obj.get("timestamp")
            if not isinstance(ts_ms, (int, float)) or ts_ms < min_ms or ts_ms > max_ms:
                continue

            text = str(obj.get("text") or "").strip()
            title = str(obj.get("title") or "").strip()
            full_text = f"{title}. {text}".strip(". ") if title and title != text else text
            if len(full_text) < 5:
                continue

            rating = float(np.clip(float(obj.get("rating", 4.0)), 1.0, 5.0))
            votes = max(0, int(obj.get("helpful_vote", 0) or 0))
            records.append({
                "ts_ms": int(ts_ms),
                "text": full_text,
                "rating": rating,
                "helpful_vote": votes,
                "user_id": str(obj.get("user_id", "Amazon Customer")),
                "asin": str(obj.get("asin", "")),
                "verified": bool(obj.get("verified_purchase", True)),
            })

    if len(records) < 200:
        raise RuntimeError(f"Too few records ({len(records)}) collected for {src_cfg['slug']}.")

    help_arr = np.array([r["helpful_vote"] for r in records], dtype=np.float64)
    max_votes = max(10.0, float(np.percentile(help_arr, 95)))

    # Dual sentiment scoring across all streamed reviews
    agg_rows: List[Dict[str, Any]] = []
    for r in records:
        proc = sentiment_engine.process_review_record(
            r["text"], rating=r["rating"], helpfulness_votes=r["helpful_vote"], engine_type="bert", max_votes=max_votes
        )
        r["raw_vader"] = proc["raw_sentiment_vader"]
        r["norm_S"] = proc["normalized_sentiment_S"]
        r["norm_H"] = proc["normalized_helpfulness_H"]
        r["sc_5"] = round(proc["cumulative_mixture_SC"] * 5.0, 3)

        agg_rows.append({
            "timestamp": datetime.datetime.fromtimestamp(r["ts_ms"] / 1000.0, tz=datetime.timezone.utc).replace(tzinfo=None),
            "normalized_sentiment_S": r["norm_S"],
            "average_rating_R": r["rating"],
            "helpfulness_index_H": r["norm_H"],
            "sentiment_mixture_SC": r["sc_5"],
        })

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
    df_weekly = df_weekly[df_weekly["buzz_volume"] > 0].sort_values("timestamp").reset_index(drop=True)
    # Drop partial trailing/leading edge weeks with tiny counts (< 3 reviews) if plenty of weeks exist
    if len(df_weekly) > 60:
        df_weekly = df_weekly[df_weekly["buzz_volume"] >= 3].reset_index(drop=True)

    df_weekly["week_label"] = df_weekly["timestamp"].dt.strftime("%Y-%m-%d")
    df_weekly["week_number"] = list(range(1, len(df_weekly) + 1))
    df_weekly["normalized_sentiment_S"] = df_weekly["normalized_sentiment_S"].round(3)
    df_weekly["average_rating_R"] = df_weekly["average_rating_R"].round(3)
    df_weekly["helpfulness_index_H"] = df_weekly["helpfulness_index_H"].round(3)
    df_weekly["sentiment_mixture_SC"] = df_weekly["sentiment_mixture_SC"].round(3)
    df_weekly["net_sentiment_index"] = np.clip((df_weekly["normalized_sentiment_S"] - 3.0) / 2.0, -1.0, 1.0).round(3)
    df_weekly["actual_sales"] = df_weekly["buzz_volume"].astype(int)

    # Real Random Forest MDI feature importance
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

    model_path = os.path.join(model_dir, f"{src_cfg['slug']}_sentitsmixer.pt")
    df_weekly, metrics, loss_history = _train_and_eval_models(df_weekly, rf_importance, model_path)

    # Curate representative reviews (chronologically spread + high helpfulness) for UI, ABSA, Topics, RAG
    records_sorted = sorted(records, key=lambda x: x["ts_ms"])
    if len(records_sorted) > sample_reviews_count:
        idxs = np.linspace(0, len(records_sorted) - 1, sample_reviews_count, dtype=int)
        sampled = [records_sorted[i] for i in idxs]
    else:
        sampled = records_sorted

    aspect_scores: Dict[str, List[float]] = {}
    emotion_totals: Dict[str, float] = {}
    review_rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(sampled):
        absa = aspect_analyzer.extract_aspect_sentiments(r["text"])
        emos = aspect_analyzer.extract_emotions(r["text"])
        for ek, ev in emos.items():
            emotion_totals[ek] = emotion_totals.get(ek, 0.0) + ev

        mentioned = [(a, d) for a, d in absa.items() if d["mentioned"]]
        for a, d in absa.items():
            if d["mentioned"]:
                aspect_scores.setdefault(a, []).append(d["normalized_1_to_5"])

        top_aspect = max(mentioned, key=lambda x: abs(x[1]["sentiment_score"]))[0] if mentioned else "General"
        sent_label = "Positive" if r["raw_vader"] >= 0.1 else ("Negative" if r["raw_vader"] <= -0.1 else "Neutral")
        dt_str = datetime.datetime.fromtimestamp(r["ts_ms"] / 1000.0, tz=datetime.timezone.utc).strftime("%Y-%m-%d")

        review_rows.append({
            "id": f"{src_cfg['slug']}_{idx + 1:04d}",
            "channel": "Amazon Verified" if r["verified"] else "Amazon Community",
            "author": r["user_id"],
            "text": r["text"][:1000],
            "rating": r["rating"],
            "helpfulness": r["helpful_vote"],
            "sentiment": sent_label,
            "aspect": top_aspect,
            "date": dt_str,
            "normalized_sentiment_S": r["norm_S"],
            "normalized_helpfulness_H": r["norm_H"],
            "cumulative_mixture_SC": r["sc_5"],
        })

    aspect_summary = {a: round(float(np.mean(vals)), 2) for a, vals in aspect_scores.items() if vals}
    emo_sum = sum(emotion_totals.values()) or 1.0
    emotion_summary = {k: round(v / emo_sum * 100.0, 1) for k, v in emotion_totals.items()}

    os.makedirs(out_dir, exist_ok=True)
    weekly_csv = os.path.join(out_dir, f"{src_cfg['slug']}_weekly.csv")
    reviews_csv = os.path.join(out_dir, f"{src_cfg['slug']}_reviews.csv")
    meta_json = os.path.join(out_dir, f"{src_cfg['slug']}_meta.json")

    df_weekly.to_csv(weekly_csv, index=False)
    pd.DataFrame(review_rows).to_csv(reviews_csv, index=False)

    meta = {
        "id": f"processed::{src_cfg['slug']}",
        "slug": src_cfg["slug"],
        "name": src_cfg["name"],
        "category": src_cfg["category"],
        "icon": src_cfg["icon"],
        "unit_price": src_cfg["unit_price"],
        "primary_competitor": "Amazon Category Benchmark",
        "aspects": list(aspect_summary.keys()) or ["Battery & Power", "Build Quality & Design", "Price & Value", "Performance & Speed"],
        "description": f"Pre-processed from {len(records):,} real Amazon 2023 reviews ({len(df_weekly)} weeks, 2019–2022).",
        "is_custom": True,
        "is_pretrained": True,
        "total_streamed_reviews": len(records),
        "scanned_lines": scanned,
        "review_count": len(review_rows),
        "period_count": len(df_weekly),
        "demand_source": f"Real Weekly Review Demand ({len(records):,} reviews)",
        "metrics": metrics,
        "feature_importance": rf_importance,
        "aspect_summary": aspect_summary,
        "emotion_summary": emotion_summary,
        "final_train_loss": loss_history[-1] if loss_history else 0.0,
        "model_checkpoint": os.path.relpath(model_path, PROJECT_ROOT).replace("\\", "/"),
        "dataset_signature": f"{src_cfg['slug']}_{len(records)}_{df_weekly['week_label'].iloc[0]}_{df_weekly['week_label'].iloc[-1]}",
    }
    with open(meta_json, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)

    elapsed = round(time.time() - t0, 1)
    print(
        f"[{src_cfg['slug']}] Done in {elapsed}s | streamed={len(records):,} | weeks={len(df_weekly)} "
        f"| SentiTSMixer MAPE={metrics['SentiTSMixer']['MAPE']}% vs ARIMA MAPE={metrics['ARIMA']['MAPE']}%"
    )
    return meta


def main():
    parser = argparse.ArgumentParser(description="Preprocess Amazon 2023 .jsonl.gz files & train SentiTSMixer.")
    parser.add_argument("--max-scan", type=int, default=80000, help="Max raw JSON lines scanned per .jsonl.gz")
    parser.add_argument("--target-reviews", type=int, default=35000, help="Max filtered reviews per category")
    parser.add_argument("--sample-reviews", type=int, default=1000, help="Representative reviews saved for UI/RAG")
    args = parser.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "data", "processed")
    model_dir = os.path.join(PROJECT_ROOT, "models")

    for src in DEFAULT_SOURCES:
        process_category(
            src,
            out_dir=out_dir,
            model_dir=model_dir,
            max_scan=args.max_scan,
            target_reviews=args.target_reviews,
            sample_reviews_count=args.sample_reviews,
        )


if __name__ == "__main__":
    main()
