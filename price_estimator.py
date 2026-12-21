"""Price estimate for one car from the saved model (models/price_model.joblib, made by `python -m src.intervals`).

Kept apart from result_viewer.py (which stays a read-only report viewer). Needs scikit-learn, like the training code.
The model was chosen and calibrated by cross-validation on the TRAIN split only; it was never evaluated on the test split.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_FILE, META_FILE = ROOT / "models" / "price_model.joblib", ROOT / "models" / "price_model_meta.json"
BAND_BINS = [0, 10_000, 20_000, 40_000, 80_000, 160_000, np.inf]
BAND_LABELS = ["<10k", "10-20k", "20-40k", "40-80k", "80-160k", ">=160k"]


def available() -> bool:
    return MODEL_FILE.exists() and META_FILE.exists()


def version_mismatch(meta: dict) -> str | None:
    """The pickled model is only trusted with the scikit-learn version that saved it."""
    try:
        import sklearn
    except ImportError:
        return "Chưa cài scikit-learn (cài requirements.txt)."
    if sklearn.__version__ != meta.get("sklearn"):
        return f"Mô hình được lưu bằng scikit-learn {meta.get('sklearn')}, máy này đang dùng {sklearn.__version__}."
    return None


def load_meta() -> dict:
    return json.loads(META_FILE.read_text(encoding="utf-8"))


def load_model():
    import joblib                      # imported here: the read-only viewer must not need it
    return joblib.load(MODEL_FILE)


def make_row(inputs: dict, meta: dict) -> pd.DataFrame:
    """One input row with exactly the model's columns; vehicle_age is derived the same way as in feature_engineering."""
    feats = meta["features"]
    row = {c: inputs.get(c) for c in feats["categorical"] + feats["numeric"]}
    for c in feats["categorical"]:
        row[c] = np.nan if row[c] in (None, "") else str(row[c])
    for c in feats["numeric"]:
        row[c] = np.nan if row[c] is None else float(row[c])
    if row.get("production_year") is not None and not np.isnan(row["production_year"]):
        row["vehicle_age"] = max(0.0, meta["reference_year"] - row["production_year"])
    return pd.DataFrame([row])


def price_interval(pred: float, calibration: dict) -> tuple[float, float]:
    """Same rule as src.intervals.interval, for one prediction."""
    band = BAND_LABELS[int(np.searchsorted(BAND_BINS, pred, side="right")) - 1]
    lo, hi = calibration["bands"].get(band, calibration["global"])
    return float(pred * np.exp(lo)), float(pred * np.exp(hi))


def estimate(model, meta: dict, inputs: dict) -> dict:
    row = make_row(inputs, meta)
    pred = float(model.predict(row)[0])
    lo, hi = price_interval(pred, meta["calibration"])
    return {"price": pred, "low": lo, "high": hi, "warnings": range_warnings(inputs, meta)}


def range_warnings(inputs: dict, meta: dict) -> list[str]:
    """Inputs outside the 1%-99% range of the training data: the estimate is an extrapolation there."""
    names = {"production_year": "Năm sản xuất", "mileage_km": "Số km", "power_kw": "Công suất (kW)", "engine_cc": "Dung tích (cc)",
             "nr_seats": "Số chỗ"}
    out = []
    for c, r in meta["choices"]["numeric"].items():
        v = inputs.get(c)
        if v is not None and not (r["p01"] <= v <= r["p99"]):
            fmt = "{:.0f}" if c == "production_year" else "{:,.0f}"          # a year has no thousands separator
            out.append(f"{names.get(c, c)} = {fmt.format(v)} nằm ngoài khoảng 1%–99% của dữ liệu huấn luyện "
                       f"({fmt.format(r['p01'])}–{fmt.format(r['p99'])}).")
    return out
