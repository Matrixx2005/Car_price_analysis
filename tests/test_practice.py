import numpy as np
import pytest

from src import practice
from tests.test_week2_pipelines import make_frame


def test_group_folds_cover_every_row_once_without_group_overlap():
    frame = make_frame(100)
    folds = practice.group_folds(frame)
    assert sorted(np.concatenate([va for _, va in folds])) == list(range(len(frame)))
    for tr, va in folds:
        assert set(frame.iloc[tr].group_id).isdisjoint(frame.iloc[va].group_id)


def test_baseline_learns_only_fold_training_median():
    frame = make_frame(100)
    scores, oof = practice.evaluate(frame, "baseline")
    for fold, (tr, _) in enumerate(practice.group_folds(frame)):
        assert np.allclose(oof.loc[oof.fold == fold, "prediction"], frame.iloc[tr].price.median())
    assert len(oof) == len(frame) and oof.row.nunique() == len(frame)
    assert np.allclose(oof.residual, oof.prediction - oof.price)
    assert len(scores) == 3


@pytest.mark.parametrize("log_target", [False, True])
def test_practice_changes_imputation_and_parameter_in_the_actual_pipeline(log_target):
    est = practice.make_estimator("ridge", imputer="mean", log_target=log_target, params={"alpha": 10.0})
    prefix = "regressor__" if log_target else ""
    assert est.get_params()[prefix + "pre__num__imp__strategy"] == "mean"
    assert est.get_params()[prefix + "m__alpha"] == 10.0
    est.fit(make_frame(100)[practice.FEATURES], make_frame(100).price)
    assert np.isfinite(est.predict(make_frame(100)[practice.FEATURES])).all()


def test_invalid_fold_count_and_missing_groups_fail_before_training():
    frame = make_frame(100)
    with pytest.raises(ValueError):
        practice.group_folds(frame, 51)
    frame.loc[0, "group_id"] = np.nan
    with pytest.raises(ValueError, match="Missing group_id"):
        practice.evaluate(frame, "ridge")
