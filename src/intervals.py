"""90% price intervals (split conformal on the log scale) for the boosting model: TRAIN split only, test never read.

1. Out-of-fold predictions of the week-3 boosting winner on the full train split (the same 5 GroupKFold folds), with
   the label-cleaning rule chosen by src.label_noise for that model (cleaning touches training rows only).
2. Residuals r = log(price / prediction). An interval is  [pred * exp(q_lo), pred * exp(q_hi)]  where q_lo, q_hi are the
   5% / 95% residual quantiles (finite-sample corrected), so its width is proportional to the predicted price.
   method 'global'  : one pair of quantiles;
   method 'by_band' : one pair per band of the PREDICTED price (errors of expensive cars differ); a band with fewer than
                      MIN_BAND calibration rows falls back to the global pair.
3. Honest coverage: the quantiles applied to fold k come from the residuals of the OTHER folds only.
4. Final model: refitted on the whole (cleaned) train split and saved with its quantiles for the price-estimate page.

Usage:  python -m src.intervals
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed

from src import config, label_noise as ln
from src.experiments import load_train, regression_metrics
from src.pipelines import CAT_MAIN, NUM
from src.week3_experiments import estimator_from_cfg

T = config.TABLES
OOF = config.DATA_INTERIM / "intervals_oof.parquet"
COVERAGE = T / "intervals_coverage.csv"
MODEL_DIR = config.PROJECT_ROOT / "models"
MODEL_FILE, META_FILE = MODEL_DIR / "price_model.joblib", MODEL_DIR / "price_model_meta.json"
ALPHA = 0.10
MIN_BAND = 200
BAND_BINS = [0, 10_000, 20_000, 40_000, 80_000, 160_000, np.inf]          # same edges as the week-3 price bands
BAND_LABELS = ["<10k", "10-20k", "20-40k", "40-80k", "80-160k", ">=160k"]
METHODS = ("global", "by_band")


# ------------------------------------------------------------------ conformal pieces (pure functions, unit-tested)
def band_of(pred) -> np.ndarray:
    return np.asarray(pd.cut(np.asarray(pred, float), BAND_BINS, labels=BAND_LABELS, right=False).astype(str))


def conformal_pair(resid: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    """Lower/upper residual quantiles with the split-conformal finite-sample correction (each tail alpha/2)."""
    r = np.sort(np.asarray(resid, float))
    n = len(r)
    if n == 0:
        raise ValueError("no calibration residuals")
    k_hi = min(n, int(np.ceil((n + 1) * (1 - alpha / 2))))
    k_lo = max(1, int(np.floor((n + 1) * (alpha / 2))))
    return float(r[k_lo - 1]), float(r[k_hi - 1])


def calibrate(resid: np.ndarray, pred: np.ndarray, method: str, alpha: float = ALPHA) -> dict:
    out = {"method": method, "alpha": alpha, "global": conformal_pair(resid, alpha), "bands": {}}
    if method == "by_band":
        b = band_of(pred)
        for lab in BAND_LABELS:
            m = b == lab
            if m.sum() >= MIN_BAND:
                out["bands"][lab] = conformal_pair(resid[m], alpha)
    elif method != "global":
        raise ValueError(method)
    return out


def interval(pred, cal: dict) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred, float)
    lo, hi = np.full(len(pred), cal["global"][0]), np.full(len(pred), cal["global"][1])
    if cal["bands"]:
        b = band_of(pred)
        for lab, (ql, qh) in cal["bands"].items():
            lo[b == lab], hi[b == lab] = ql, qh
    return pred * np.exp(lo), pred * np.exp(hi)


# ------------------------------------------------------------------ out-of-fold predictions and honest coverage
def chosen_cleaning(key: str = "full/hgb_best") -> str:
    if not ln.DECISIONS.exists():
        raise FileNotFoundError("run python -m src.label_noise first (it decides the cleaning rule)")
    return json.loads(ln.DECISIONS.read_text(encoding="utf-8"))[key]["chosen"]


def _oof_fold(k, tr, va, train, cfg, cleaning, r_tr):
    X, y = train[ln.FEATURES], train["price"]
    used = tr[ln.keep_mask(cleaning, train.iloc[tr], r_tr)]
    est = estimator_from_cfg(cfg).fit(X.iloc[used], y.iloc[used])
    return pd.DataFrame({"row": va, "fold": k, "price": y.iloc[va].to_numpy(), "pred": est.predict(X.iloc[va])})


def oof_predictions(train: pd.DataFrame, cleaning: str, n_jobs: int = -1) -> pd.DataFrame:
    if OOF.exists():
        prev = pd.read_parquet(OOF)
        if len(prev) == len(train) and (prev["cleaning"] == cleaning).all():
            return prev                                                 # cached for the same cleaning rule
    res = pd.read_parquet(ln.RESIDUALS)
    res = res[(res["data"] == "full") & (res["part"] == "train")]
    cfg = ln.cleaner_cfg()
    jobs = []
    for k, (tr, va) in enumerate(ln.folds_of(train)):
        r_tr = res[res["fold"] == k].set_index("row").loc[tr, "log_resid"].to_numpy()
        jobs.append((k, tr, va, train, cfg, cleaning, r_tr))
    out = pd.concat(Parallel(n_jobs=n_jobs)(delayed(_oof_fold)(*j) for j in jobs), ignore_index=True).sort_values("row")
    out["cleaning"] = cleaning
    out.to_parquet(OOF, index=False)
    return out


def coverage_table(oof: pd.DataFrame, alpha: float = ALPHA) -> pd.DataFrame:
    """Per method, fold and true-price band: share of validation prices inside the interval, and its width."""
    oof = oof.assign(resid=np.log(oof["price"] / oof["pred"]), true_band=band_of(oof["price"]))
    rows = []
    for method in METHODS:
        for k in sorted(oof["fold"].unique()):
            cal_rows, ev = oof[oof["fold"] != k], oof[oof["fold"] == k]
            cal = calibrate(cal_rows["resid"].to_numpy(), cal_rows["pred"].to_numpy(), method, alpha)
            lo, hi = interval(ev["pred"], cal)
            inside = (ev["price"].to_numpy() >= lo) & (ev["price"].to_numpy() <= hi)
            rel = (hi - lo) / ev["pred"].to_numpy()
            for band, m in [("all", np.ones(len(ev), bool))] + [(b, ev["true_band"].to_numpy() == b) for b in BAND_LABELS]:
                if m.any():
                    rows.append({"method": method, "fold": int(k), "true_band": band, "n": int(m.sum()), "coverage": float(inside[m].mean()),
                                 "median_width_eur": float(np.median((hi - lo)[m])), "median_rel_width": float(np.median(rel[m]))})
    return pd.DataFrame(rows)


def choose_method(cov: pd.DataFrame, alpha: float = ALPHA) -> str:
    """'by_band' only if it brings every true-price band closer to the target coverage on average (folds pooled)."""
    t = cov[cov["true_band"] != "all"].groupby(["method", "true_band"])["coverage"].mean().unstack(0)
    gap = (t - (1 - alpha)).abs()
    return "by_band" if gap["by_band"].mean() < gap["global"].mean() else "global"


# ------------------------------------------------------------------ final model for the price-estimate page
def ui_choices(train: pd.DataFrame) -> dict:
    """Input options for the page, taken from the train split (categories seen at least 20 times)."""
    def common(col, min_n=20):
        vc = train[col].value_counts()
        return sorted(vc[vc >= min_n].index.astype(str).tolist())
    by_brand = {b: sorted(g["model"].value_counts().loc[lambda s: s >= 20].index.astype(str).tolist())
                for b, g in train.groupby("brand")}
    num = {c: {"p01": float(train[c].quantile(0.01)), "median": float(train[c].median()), "p99": float(train[c].quantile(0.99))}
           for c in ("production_year", "mileage_km", "power_kw", "engine_cc", "nr_seats")}
    return {"brand_models": {b: m for b, m in by_brand.items() if m},
            **{c: common(c) for c in CAT_MAIN if c not in ("brand", "model")}, "numeric": num}


def fit_final(train: pd.DataFrame, cleaning: str, oof: pd.DataFrame, cov: pd.DataFrame) -> dict:
    cfg = ln.cleaner_cfg()
    X, y, g = train[ln.FEATURES], train["price"], train["group_id"]
    r = ln.inner_oof_log_residuals(X, y, g, cfg) if ln.CANDIDATES[cleaning] not in (None, "week1") else None
    keep = ln.keep_mask(cleaning, train, r)
    est = estimator_from_cfg(cfg).fit(X[keep], y[keep])
    method = choose_method(cov)
    resid = np.log(oof["price"] / oof["pred"]).to_numpy()
    cal = calibrate(resid, oof["pred"].to_numpy(), method)
    m = regression_metrics(oof["price"], oof["pred"])
    pooled = cov[(cov["method"] == method) & (cov["true_band"] == "all")]
    meta = {"created_at": datetime.now().isoformat(timespec="seconds"), "config_id": cfg["config_id"], "model": "hgb",
            "cleaning": cleaning, "n_train": int(len(train)), "n_train_used": int(keep.sum()),
            "features": {"categorical": CAT_MAIN, "numeric": NUM}, "reference_year": config.SNAPSHOT_YEAR,
            "calibration": cal, "cv": {"mae": m["mae"], "medape_pct": m["medape_pct"], "r2": m["r2"],
                                       "coverage": float((pooled["coverage"] * pooled["n"]).sum() / pooled["n"].sum())},
            "evaluated_on_test": False, "sklearn": sklearn.__version__, "choices": ui_choices(train)}
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(est, MODEL_FILE, compress=3)
    META_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    train = load_train()
    cleaning = chosen_cleaning()
    print(f"cleaning rule for the boosting model (decided by CV): {cleaning}", flush=True)
    oof = oof_predictions(train, cleaning, args.jobs)
    cov = coverage_table(oof)
    cov.to_csv(COVERAGE, index=False)
    print(cov[cov["true_band"] == "all"].groupby("method")[["coverage", "median_rel_width"]].mean().round(3).to_string())
    meta = fit_final(train, cleaning, oof, cov)
    print(f"saved {MODEL_FILE.name}: method {meta['calibration']['method']}, CV coverage {meta['cv']['coverage']:.3f}")


if __name__ == "__main__":
    main()
