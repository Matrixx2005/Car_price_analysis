"""Small, train-only exercises. Never writes the official experiment results.

Run: python -m src.practice --rows 2000 --folds 3
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from src.experiments import load_train, make_dev_sample, regression_metrics
from src.pipelines import CAT_MAIN, NUM, build_estimator

FEATURES = CAT_MAIN + NUM
PRACTICE_MODELS = ("baseline", "ridge", "knn", "svr", "rf", "hgb")
OUTPUT = Path(__file__).resolve().parents[1] / "reports" / "practice"


def load_sample(n_rows: int = 2000) -> pd.DataFrame:
    if n_rows < 100:
        raise ValueError("Use at least 100 rows for the practice exercise")
    # Reuse the project's whole-group subsampling; a boundary group may exceed n_rows.
    return make_dev_sample(load_train(), n_rows=n_rows)


def make_estimator(model: str, *, imputer: str = "median", encoder: str = "onehot",
                   scaler: str = "standard", log_target: bool = False, params: dict | None = None):
    """Use exactly the project's model/preprocessing factory, with editable imputation."""
    if model not in PRACTICE_MODELS:
        raise ValueError(f"Unknown practice model: {model}")
    if imputer not in ("median", "mean"):
        raise ValueError("imputer must be median or mean")
    if model == "baseline":
        return DummyRegressor(strategy="median")
    est = build_estimator(encoder, scaler, model, log_target=log_target,
                          model_params=params, n_jobs=1)
    prefix = "regressor__" if log_target else ""
    est.set_params(**{prefix + "pre__num__imp__strategy": imputer})
    return est


def group_folds(frame: pd.DataFrame, n_splits: int = 3):
    if frame["group_id"].isna().any():
        raise ValueError("Missing group_id: cannot guarantee a group-safe split")
    if not 2 <= n_splits <= frame["group_id"].nunique():
        raise ValueError("Need at least two folds and at least one distinct group per fold")
    folds = list(GroupKFold(n_splits=n_splits).split(frame, frame["price"], frame["group_id"]))
    for tr, va in folds:
        if not set(frame.iloc[tr]["group_id"]).isdisjoint(frame.iloc[va]["group_id"]):
            raise AssertionError("A vehicle group crossed the fold boundary")
    return folds


def evaluate(frame: pd.DataFrame, model: str, *, n_splits: int = 3, **settings):
    """Return per-fold scores and one out-of-fold prediction per row, without file writes."""
    X, y = frame[FEATURES], frame["price"]
    template = make_estimator(model, **settings)
    rows, predictions = [], []
    # Small demos run sequentially: avoids spawning many Windows workers / nested BLAS threads.
    with threadpool_limits(limits=1):
        for fold, (tr, va) in enumerate(group_folds(frame, n_splits)):
            est = clone(template)
            start = time.perf_counter()
            est.fit(X.iloc[tr], y.iloc[tr])
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            pred = np.asarray(est.predict(X.iloc[va]), dtype=float)
            predict_seconds = time.perf_counter() - start
            if not np.isfinite(pred).all():
                raise ValueError(f"Non-finite predictions: {model}, fold {fold}")
            train_metrics = regression_metrics(y.iloc[tr], est.predict(X.iloc[tr]))
            valid_metrics = regression_metrics(y.iloc[va], pred)
            rows.append(dict(model=model, fold=fold, n_train=len(tr), n_valid=len(va),
                             mae_train=train_metrics["mae"],
                             **{key + "_valid": value for key, value in valid_metrics.items()},
                             fit_seconds=fit_seconds, predict_seconds=predict_seconds))
            predictions.append(pd.DataFrame(dict(model=model, fold=fold, row=va,
                group_id=frame.iloc[va]["group_id"].to_numpy(),
                price=y.iloc[va].to_numpy(), prediction=pred,
                residual=pred - y.iloc[va].to_numpy())))
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True).sort_values("row")


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    return folds.groupby("model", sort=False).agg(
        mae_train_mean=("mae_train", "mean"), mae_valid_mean=("mae_valid", "mean"),
        mae_valid_std=("mae_valid", "std"), rmse_valid_mean=("rmse_valid", "mean"),
        r2_valid_mean=("r2_valid", "mean"), medape_pct_valid_mean=("medape_pct_valid", "mean"),
        fit_seconds_total=("fit_seconds", "sum"), n_folds=("fold", "nunique"),
    ).reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=2000)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--models", nargs="+", choices=PRACTICE_MODELS, default=list(PRACTICE_MODELS))
    args = ap.parse_args()
    start = time.perf_counter()
    frame = load_sample(args.rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    all_folds = []
    for model in args.models:
        scores, _ = evaluate(frame, model, n_splits=args.folds)
        all_folds.append(scores)
        print(f"{model}: {len(scores)} folds OK", flush=True)
    folds = pd.concat(all_folds, ignore_index=True)
    folds.to_csv(OUTPUT / "smoke_fold_results.csv", index=False)
    summary = summarise(folds)
    summary.to_csv(OUTPUT / "smoke_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(f"Practice only: {len(frame)} train rows, {time.perf_counter() - start:.1f}s; output: {OUTPUT}")


if __name__ == "__main__":
    main()
