"""Label-noise cleaning: fold safety, rules and the decision rule (synthetic data; no train/test files needed)."""
import inspect

import numpy as np
import pandas as pd
import pytest

from src import label_noise as ln
from src.week3_experiments import make_cfg
from tests.test_week2_pipelines import make_frame

RIDGE = make_cfg("ridge", "onehot", "standard", log_target=True)


def test_never_reads_the_test_split():
    src = inspect.getsource(ln)
    assert "test.parquet" not in src and "final_eval" not in src


def test_none_keeps_everything_and_oof_rule_needs_residuals():
    df = make_frame(40)
    assert ln.keep_mask("none", df, None).all()
    with pytest.raises(ValueError):
        ln.keep_mask("oof_x3", df, None)
    with pytest.raises(ValueError):
        ln.keep_mask("oof_x3", df, np.full(len(df), np.nan))


def test_oof_thresholds_are_symmetric_in_ratio_and_nested():
    df = make_frame(6)
    r = np.log([1.0, 2.5, 1 / 2.5, 4.0, 1 / 4.0, 6.0])
    assert ln.keep_mask("oof_x5", df, r).tolist() == [True, True, True, True, True, False]
    assert ln.keep_mask("oof_x3", df, r).tolist() == [True, True, True, False, False, False]
    assert ln.keep_mask("oof_x2", df, r).tolist() == [True, False, False, False, False, False]


def test_week1_rule_flags_placeholders_and_far_above_median():
    df = make_frame(60)
    df.loc[0, "price"] = 999_999.0
    df.loc[1:6, ["brand", "model"]] = ["Zastava", "Yugo"]       # one brand+model with 6 listings at 10,000 EUR ...
    df.loc[1:6, "price"] = 10_000.0
    df.loc[1, "price"] = 10_000.0 * 50                          # ... and one of them 50x above that median
    keep = ln.week1_keep(df)
    assert not keep[0] and not keep[1] and keep[2]


def test_inner_residuals_never_use_the_rows_own_car():
    """Multiplying every price of one car (group) must not change the predictions for that car's rows."""
    df = make_frame(120)
    X, y, g = df[ln.FEATURES], df["price"], df["group_id"]
    base = y.to_numpy() / np.exp(ln.inner_oof_log_residuals(X, y, g, RIDGE, n_splits=4))
    y2 = y.copy()
    car = g == g.iloc[0]
    y2[car] *= 10
    moved = y2.to_numpy() / np.exp(ln.inner_oof_log_residuals(X, y2, g, RIDGE, n_splits=4))
    assert np.allclose(base[car.to_numpy()], moved[car.to_numpy()])
    assert not np.allclose(base, moved)                    # other cars did see the change (sanity of the test)


def test_fold_task_removes_training_rows_only():
    df = make_frame(100)
    tr, va = np.arange(80), np.arange(80, 100)
    r_tr = np.zeros(80)
    r_tr[:5] = np.log(10.0)                                # 5 wrong training labels
    out = ln.fold_task("dev20k", "ridge_tuned", RIDGE, "oof_x3", 0, df, tr, va, r_tr, np.zeros(20))
    assert out["n_removed"] == 5 and out["n_train_used"] == 75 and out["n_train"] == 80
    assert out["n_valid_flagged"] == 0 and out["mae_unflagged"] == pytest.approx(out["mae"])
    none = ln.fold_task("dev20k", "ridge_tuned", RIDGE, "none", 0, df, tr, va, r_tr, np.zeros(20))
    assert none["n_removed"] == 0 and none["n_train_used"] == 80


def _results(maes: dict[str, list[float]]) -> pd.DataFrame:
    rows = [{"data": "dev20k", "name": "rf_tuned", "candidate": c, "fold": k, "mae": m}
            for c in ln.CANDIDATES for k, m in enumerate(maes.get(c, [100.0] * 5))]
    return pd.DataFrame(rows)


def test_decision_needs_lower_mean_and_four_of_five_folds():
    win = ln.decide(_results({"oof_x3": [90, 90, 90, 90, 110]}))["dev20k/rf_tuned"]
    assert win["chosen"] == "oof_x3"
    lose = ln.decide(_results({"oof_x3": [50, 50, 50, 110, 110]}))["dev20k/rf_tuned"]
    assert lose["chosen"] == "none"                         # much lower mean, but only 3 of 5 folds


def test_decision_waits_for_complete_results():
    res = _results({})
    assert ln.decide(res[~((res["candidate"] == "oof_x2") & (res["fold"] == 4))]) == {}
