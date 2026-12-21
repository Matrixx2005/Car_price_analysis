"""Label-noise cleaning of the TRAINING rows, judged by GroupKFold CV (TRAIN split only; the test split is never read).

Question: does removing listings whose price is very probably wrong (e.g. '[TEST] NICHT ZU VERKAUFEN' at 999,999 EUR,
an A7 at 420,000 EUR) from the TRAINING rows make the models better on validation rows?

Rules (every one is learned from the training rows of each fold only; validation rows are NEVER removed, so the
validation MAE still contains the wrong labels and stays an honest estimate):
  none        no cleaning (reproduces the week-3 diagnostics: a built-in sanity check)
  week1_rule  the week-1 screen: price > 20 x the brand+model median, or a 999999-style placeholder
  oof_x5/x3/x2  out-of-fold residual screen: a boosting model (the week-3 boosting winner, log price) predicts each
              training row with an INNER GroupKFold on the training fold (a car never vouches for its own listings);
              rows whose price is more than x times above or below that prediction are dropped.

A rule is adopted for a model only by the week-3 decision rule: lower mean MAE AND better in at least 4 of 5 folds.
Because the test split was already used once, the outcome here is CV evidence only; it does not change week-3 results.

Usage:  python -m src.label_noise            (resumable; --jobs N to limit the parallel workers)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

from src import config
from src.cleaning import flag_price_review
from src.experiments import check_signature, load_train, make_dev_sample, regression_metrics, run_signature
from src.pipelines import CAT_WITH_VERSION, NUM
from src.transformers import drop_extreme_prices
from src.week3_experiments import EXPENSIVE_EUR, N_SPLITS, adopt_if_consistent, cfg_from_entry, estimator_from_cfg

T = config.TABLES
RESULTS, SIG = T / "label_noise_fold_results.csv", T / "label_noise_signature.json"
RESIDUALS = config.DATA_INTERIM / "label_noise_residuals.parquet"     # cache (not in git): one row per (data, fold, row)
DECISIONS = config.REPORTS / "label_noise_decisions.json"
EXAMPLES = T / "label_noise_flagged_examples.csv"
SEED = config.RANDOM_SEED
FEATURES = CAT_WITH_VERSION + NUM
INNER_SPLITS = 5
CANDIDATES = {"none": None, "week1_rule": "week1", "oof_x5": 5.0, "oof_x3": 3.0, "oof_x2": 2.0}
REFERENCE_FACTOR = 3.0          # validation rows beyond x3 of the cleaner's prediction: reported apart ("unflagged" MAE)
MODELS_BY_DATA = {"dev20k": ["rf_tuned", "svr_tuned", "hgb_best", "knn_tuned", "ridge_tuned"], "full": ["hgb_best"]}


# ------------------------------------------------------------------ configurations (frozen files only)
def model_entries() -> dict[str, dict]:
    frozen = json.loads((config.REPORTS / "week3_frozen_config.json").read_text(encoding="utf-8"))
    out = {f"{m}_tuned": cfg_from_entry(frozen["models"][m]["final"]) for m in ("knn", "ridge", "svr", "rf")}
    out["hgb_best"] = cfg_from_entry(json.loads((config.REPORTS / "week3_hgb_best.json").read_text(encoding="utf-8"))["final"])
    return out


def cleaner_cfg() -> dict:
    """The cleaner is the week-3 boosting winner (log price, chosen by CV on train)."""
    return model_entries()["hgb_best"]


# ------------------------------------------------------------------ rules (inputs: training-fold rows only)
def inner_oof_log_residuals(X: pd.DataFrame, y: pd.Series, groups: pd.Series, cfg: dict, n_splits: int = INNER_SPLITS) -> np.ndarray:
    """log(price / prediction) of every given row, each predicted by a model that never saw that row's car (group)."""
    out = np.full(len(y), np.nan)
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
        est = estimator_from_cfg(cfg).fit(X.iloc[tr], y.iloc[tr])
        out[va] = np.log(y.iloc[va].to_numpy() / np.maximum(est.predict(X.iloc[va]), 1.0))
    return out


def week1_keep(frame_tr: pd.DataFrame) -> np.ndarray:
    """The week-1 price screen, with the medians computed from the training rows only."""
    df = pd.DataFrame({"make": frame_tr["brand"].to_numpy(), "model": frame_tr["model"].to_numpy(), "price": frame_tr["price"].round().to_numpy()})   # the screen expects whole euros
    return ~flag_price_review(df).to_numpy(dtype=bool)


def keep_mask(candidate: str, frame_tr: pd.DataFrame, resid_tr: np.ndarray | None) -> np.ndarray:
    """Boolean mask over the TRAINING rows to keep. Never looks at validation rows."""
    rule = CANDIDATES[candidate]
    if rule is None:
        return np.ones(len(frame_tr), dtype=bool)
    if rule == "week1":
        return week1_keep(frame_tr)
    if resid_tr is None or len(resid_tr) != len(frame_tr) or np.isnan(resid_tr).any():
        raise ValueError("out-of-fold residuals of every training row are required")
    return np.abs(resid_tr) <= np.log(rule)


# ------------------------------------------------------------------ data and folds
def datasets() -> dict[str, pd.DataFrame]:
    train = load_train()
    return {"dev20k": make_dev_sample(train), "full": train}


def folds_of(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(GroupKFold(n_splits=N_SPLITS).split(df[FEATURES], df["price"], df["group_id"]))


def signature(sizes: dict[str, int]) -> dict:
    ents = model_entries()
    return {**run_signature("label_noise", sizes["full"], N_SPLITS), "n_dev": sizes["dev20k"], "inner_splits": INNER_SPLITS,
            "candidates": {k: v for k, v in CANDIDATES.items()}, "reference_factor": REFERENCE_FACTOR,
            "configs": {k: v["config_id"] for k, v in ents.items()}, "cleaner": cleaner_cfg()["config_id"],
            "models_by_data": MODELS_BY_DATA}


# ------------------------------------------------------------------ stage 1: cleaner residuals (cached)
def residual_task(data: str, fold: int, df: pd.DataFrame, tr: np.ndarray, va: np.ndarray, cfg: dict) -> pd.DataFrame:
    X, y, g = df[FEATURES], df["price"], df["group_id"]
    r_tr = inner_oof_log_residuals(X.iloc[tr], y.iloc[tr], g.iloc[tr], cfg)
    est = estimator_from_cfg(cfg).fit(X.iloc[tr], y.iloc[tr])               # whole training fold -> validation rows (report only)
    r_va = np.log(y.iloc[va].to_numpy() / np.maximum(est.predict(X.iloc[va]), 1.0))
    return pd.DataFrame({"data": data, "fold": fold, "part": ["train"] * len(tr) + ["valid"] * len(va),
                         "row": np.concatenate([tr, va]), "log_resid": np.concatenate([r_tr, r_va])})


def compute_residuals(sets: dict[str, pd.DataFrame], n_jobs: int) -> pd.DataFrame:
    have = pd.read_parquet(RESIDUALS) if RESIDUALS.exists() else pd.DataFrame(columns=["data", "fold"])
    done = set(zip(have["data"], have["fold"]))
    cfg = cleaner_cfg()
    jobs = [(d, k, df, tr, va, cfg) for d, df in sets.items() for k, (tr, va) in enumerate(folds_of(df)) if (d, k) not in done]
    print(f"{len(jobs)} cleaner tasks ({len(done)} cached)", flush=True)
    for part in Parallel(n_jobs=n_jobs, return_as="generator_unordered")(delayed(residual_task)(*j) for j in jobs):
        have = pd.concat([have, part], ignore_index=True) if len(have) else part
        have.to_parquet(RESIDUALS, index=False)                        # saved after every task: resumable
        print(f"  cleaner {part['data'].iloc[0]} fold {part['fold'].iloc[0]} done", flush=True)
    return have


# ------------------------------------------------------------------ stage 2: models trained on cleaned training rows
def fold_task(data: str, name: str, cfg: dict, candidate: str, fold: int, df: pd.DataFrame, tr: np.ndarray, va: np.ndarray,
              r_tr: np.ndarray, r_va: np.ndarray) -> dict:
    X, y = df[FEATURES], df["price"]
    keep = keep_mask(candidate, df.iloc[tr], r_tr)
    used = tr[keep]
    q = cfg["extreme_q"]
    used = used[drop_extreme_prices(y.iloc[used], None if q is None or pd.isna(q) else q)]   # the model's own week-3 option
    est = estimator_from_cfg(cfg)
    t0 = time.perf_counter()
    est.fit(X.iloc[used], y.iloc[used])
    fit_s = time.perf_counter() - t0
    yva, pred = y.iloc[va].to_numpy(), np.asarray(est.predict(X.iloc[va]), dtype=float)
    err = np.abs(yva - pred)
    exp, ok = yva >= EXPENSIVE_EUR, np.abs(r_va) <= np.log(REFERENCE_FACTOR)
    return {"data": data, "name": name, "candidate": candidate, "fold": fold, **regression_metrics(yva, pred),
            "mae_ge_100k": float(err[exp].mean()) if exp.any() else np.nan, "mae_lt_100k": float(err[~exp].mean()),
            "mae_unflagged": float(err[ok].mean()), "n_valid_flagged": int((~ok).sum()),
            "n_train": int(len(tr)), "n_removed": int((~keep).sum()), "n_train_used": int(len(used)), "fit_seconds": fit_s}


def run(n_jobs: int = -1) -> pd.DataFrame:
    sets = datasets()
    check_signature(SIG, signature({k: len(v) for k, v in sets.items()}), RESULTS)
    res = compute_residuals(sets, n_jobs)
    ents = model_entries()
    done = set()
    if RESULTS.exists():
        prev = pd.read_csv(RESULTS)
        done = set(zip(prev["data"], prev["name"], prev["candidate"], prev["fold"]))
    jobs = []
    for data, df in sets.items():
        r = res[res["data"] == data]
        for k, (tr, va) in enumerate(folds_of(df)):
            rk = r[r["fold"] == k]
            r_tr = rk[rk["part"] == "train"].set_index("row").loc[tr, "log_resid"].to_numpy()
            r_va = rk[rk["part"] == "valid"].set_index("row").loc[va, "log_resid"].to_numpy()
            for name in MODELS_BY_DATA[data]:
                for cand in CANDIDATES:
                    if (data, name, cand, k) not in done:
                        jobs.append((data, name, ents[name], cand, k, df, tr, va, r_tr, r_va))
    jobs.sort(key=lambda j: (j[1] != "rf_tuned", j[0] != "full"))         # slowest (Random Forest) first
    print(f"{len(jobs)} model tasks ({len(done)} already done)", flush=True)
    t0 = time.time()
    for i, row in enumerate(Parallel(n_jobs=n_jobs, return_as="generator_unordered")(delayed(fold_task)(*j) for j in jobs), 1):
        pd.DataFrame([row]).to_csv(RESULTS, mode="a", header=not RESULTS.exists(), index=False)
        print(f"  {i}/{len(jobs)} | {row['data']} {row['name']} {row['candidate']} fold {row['fold']} | {time.time() - t0:,.0f}s", flush=True)
    out = pd.read_csv(RESULTS)
    write_decisions(out)
    write_examples(sets["full"], res)
    return out


# ------------------------------------------------------------------ decisions and examples
def decide(results: pd.DataFrame) -> dict:
    """Week-3 rule per (data, model): a rule replaces 'none' only with a lower mean MAE and wins in >= 4 of 5 folds."""
    out = {}
    for (data, name), g in results.groupby(["data", "name"], sort=False):
        g = g.rename(columns={"candidate": "config_id"})
        if g.groupby("config_id")["fold"].nunique().reindex(list(CANDIDATES)).fillna(0).min() < N_SPLITS:
            continue                                                       # incomplete: no decision yet
        chosen, info = adopt_if_consistent(g, "none", [c for c in CANDIDATES if c != "none"])
        out[f"{data}/{name}"] = info
    return out


def write_decisions(results: pd.DataFrame) -> None:
    DECISIONS.write_text(json.dumps(decide(results), indent=2, ensure_ascii=False), encoding="utf-8")


def write_examples(full: pd.DataFrame, res: pd.DataFrame, n: int = 40) -> pd.DataFrame:
    """Training listings the x3 rule removes most often (mean residual over the 4 training folds that contain them)."""
    r = res[(res["data"] == "full") & (res["part"] == "train")].groupby("row")["log_resid"].mean()
    r = r[np.abs(r) > np.log(3.0)]
    top = r.reindex(r.abs().sort_values(ascending=False).index).head(n)
    ex = full.iloc[top.index][["listing_id", "brand", "model", "model_version", "production_year", "mileage_km", "power_kw", "price"]].copy()
    ex["predicted_price"] = (ex["price"].to_numpy() / np.exp(top.to_numpy())).round()
    ex["price_over_predicted"] = np.exp(top.to_numpy()).round(2)
    ex.to_csv(EXAMPLES, index=False)
    return ex


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=-1, help="number of parallel workers (default: all logical cores)")
    args = ap.parse_args()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):    # one thread per worker (see week3_extra)
        os.environ.setdefault(var, "1")
    out = run(args.jobs)
    print(out.groupby(["data", "name", "candidate"], sort=False)["mae"].mean().round(0).to_string())


if __name__ == "__main__":
    main()
