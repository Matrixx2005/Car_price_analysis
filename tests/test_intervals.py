"""Conformal price intervals: quantiles, banding, honest per-fold coverage (synthetic data only)."""
import inspect

import numpy as np
import pandas as pd
import pytest

from src import intervals as iv


def test_never_reads_the_test_split():
    src = inspect.getsource(iv)
    assert "test.parquet" not in src and "final_eval" not in src


def test_conformal_pair_reaches_the_target_coverage_on_new_draws():
    rng = np.random.default_rng(0)
    lo, hi = iv.conformal_pair(rng.normal(0, 0.2, 2000), alpha=0.1)
    new = rng.normal(0, 0.2, 20000)
    assert lo < 0 < hi
    assert ((new >= lo) & (new <= hi)).mean() == pytest.approx(0.9, abs=0.02)
    with pytest.raises(ValueError):
        iv.conformal_pair(np.array([]))


def test_interval_is_proportional_to_the_prediction():
    cal = iv.calibrate(np.log(np.array([0.8, 0.9, 1.0, 1.1, 1.25] * 100)), np.full(500, 20_000.0), "global")
    lo, hi = iv.interval([10_000.0, 100_000.0], cal)
    assert lo[1] / lo[0] == pytest.approx(10) and hi[1] / hi[0] == pytest.approx(10)
    assert (lo < [10_000, 100_000]).all() and (hi > [10_000, 100_000]).all()


def test_by_band_uses_its_own_quantiles_and_falls_back_when_a_band_is_small():
    rng = np.random.default_rng(1)
    pred = np.r_[np.full(1000, 15_000.0), np.full(1000, 200_000.0), np.full(10, 5_000.0)]
    resid = np.r_[rng.normal(0, 0.1, 1000), rng.normal(0, 0.5, 1000), rng.normal(0, 0.1, 10)]
    cal = iv.calibrate(resid, pred, "by_band")
    assert set(cal["bands"]) == {"10-20k", ">=160k"}             # <10k has 10 rows < MIN_BAND -> global pair
    lo, hi = iv.interval([15_000.0, 200_000.0, 5_000.0], cal)
    rel = (hi - lo) / np.array([15_000.0, 200_000.0, 5_000.0])
    assert rel[1] > 3 * rel[0]
    assert (lo[2], hi[2]) == pytest.approx(tuple(5_000.0 * np.exp(np.array(cal["global"]))))
    with pytest.raises(ValueError):
        iv.calibrate(resid, pred, "magic")


def test_coverage_of_a_fold_uses_only_the_other_folds():
    """Fold 0 has much larger errors: if its own residuals were used to calibrate it, its coverage would stay near 90%."""
    rng = np.random.default_rng(2)
    n = 500
    folds = np.repeat(np.arange(5), n)
    scale = np.where(folds == 0, 1.0, 0.1)
    pred = np.full(5 * n, 20_000.0)
    oof = pd.DataFrame({"fold": folds, "pred": pred, "price": pred * np.exp(rng.normal(0, scale))})
    cov = iv.coverage_table(oof)
    g = cov[(cov["method"] == "global") & (cov["true_band"] == "all")].set_index("fold")["coverage"]
    assert g.loc[0] < 0.5 and (g.drop(0) > 0.85).all()


def test_choose_method_prefers_bands_only_when_they_help():
    def cov(glob, band):
        rows = [{"method": m, "fold": 0, "true_band": b, "n": 10, "coverage": c}
                for m, cs in (("global", glob), ("by_band", band)) for b, c in zip(iv.BAND_LABELS, cs)]
        return pd.DataFrame(rows)
    assert iv.choose_method(cov([0.95, 0.9, 0.9, 0.85, 0.7, 0.5], [0.9] * 6)) == "by_band"
    assert iv.choose_method(cov([0.9] * 6, [0.95, 0.9, 0.9, 0.85, 0.7, 0.5])) == "global"
