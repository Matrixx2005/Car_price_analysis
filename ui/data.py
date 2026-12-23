"""Cached access to the allowlisted report tables (never datasets, never a user-given path)."""
from __future__ import annotations

import json
from io import BytesIO

import pandas as pd
import streamlit as st

from result_viewer import read_asset


@st.cache_data(show_spinner=False)
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(BytesIO(read_asset("tables", name)))


@st.cache_data(show_spinner=False)
def json_asset(name: str) -> dict:
    return json.loads(read_asset("json", name).decode("utf-8"))


def figure(name: str) -> bytes:
    return read_asset("figures", name)


# ---------------------------------------------------------------- small derived facts (all read from saved tables)
def funnel() -> pd.DataFrame:
    return table("scope_funnel")


def price_stat(stat: str) -> float:
    df = table("price_statistics")
    return float(df.loc[df["statistic"] == stat, "value"].iloc[0])


def cv_journey() -> pd.DataFrame:
    """MAE of the main models with 5-fold CV on the FULL train split (week 3 table + the label-noise rule)."""
    df = table("week3_hgb_vs_models_fullcv")[["model", "source", "mae_mean", "mae_std", "r2_mean", "medape_mean"]].copy()
    noise = table("label_noise_summary")
    row = noise[(noise["data"] == "full") & (noise["name"] == "hgb_best") & (noise["candidate"] == "week1_rule")]
    if not row.empty:
        r = row.iloc[0]
        df.loc[len(df)] = {"model": "hgb_best_clean", "source": "cải tiến: lọc nhãn lỗi (quy tắc tuần 1), toàn train",
                           "mae_mean": r["mae"], "mae_std": float("nan"), "r2_mean": r["r2"], "medape_mean": r["medape_pct"]}
    return df


def best_cv() -> dict:
    """The model behind the 'Ước tính giá' page: tuned HGB + week-1 label rule, judged by CV on train only."""
    df = cv_journey()
    best = df.loc[df["mae_mean"].idxmin()]
    return {"model": best["model"], "mae": float(best["mae_mean"]), "r2": float(best["r2_mean"]),
            "medape": float(best["medape_mean"])}


def test_selected() -> dict:
    df = table("week3_test_metrics")
    row = df[df["is_selected"].astype(str).str.lower() == "true"].iloc[0]
    naive = df[df["name"] == "naive_median"]
    return {"name": row["name"], "mae": float(row["mae"]), "r2": float(row["r2"]), "medape": float(row["medape_pct"]),
            "rmse": float(row["rmse"]), "naive_mae": float(naive["mae"].iloc[0]) if not naive.empty else float("nan")}


def interval_coverage() -> float:
    df = table("intervals_coverage_summary")
    return float(df[(df["method"] == "by_band") & (df["true_band"] == "all")]["coverage"].iloc[0])


def week2_naive_mae() -> float:
    """Validation MAE of 'always predict the train median' (week 2 diagnostics, same folds as the grid)."""
    base = table("week2_extra_train_vs_valid")
    return float(base.loc[base["model"] == "baseline", "mae_valid_mean"].iloc[0])
