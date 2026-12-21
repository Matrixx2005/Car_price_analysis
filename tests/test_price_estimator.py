"""Price-estimate page: input row, interval rule (same as src.intervals), warnings and UI behaviour."""
import numpy as np
import pandas as pd
import pytest

import price_estimator as pe
from src import intervals as iv
from src.pipelines import CAT_MAIN, NUM

CAL = {"method": "by_band", "alpha": 0.1, "global": (-0.3, 0.25), "bands": {"10-20k": (-0.2, 0.15), ">=160k": (-0.6, 0.5)}}
META = {"features": {"categorical": CAT_MAIN, "numeric": NUM}, "reference_year": 2025, "calibration": CAL,
        "choices": {"numeric": {"mileage_km": {"p01": 10.0, "median": 80_000.0, "p99": 300_000.0},
                                "production_year": {"p01": 1990.0, "median": 2018.0, "p99": 2025.0}}}}


def test_make_row_has_the_model_columns_and_derives_vehicle_age():
    row = pe.make_row({"brand": "BMW", "model": None, "production_year": 2019, "mileage_km": 50_000}, META)
    assert list(row.columns) == CAT_MAIN + NUM and len(row) == 1
    assert row.loc[0, "vehicle_age"] == 6 and row.loc[0, "brand"] == "BMW"
    assert pd.isna(row.loc[0, "model"]) and pd.isna(row.loc[0, "power_kw"])
    assert pe.make_row({"production_year": 2030}, META).loc[0, "vehicle_age"] == 0


@pytest.mark.parametrize("pred", [3_000.0, 10_000.0, 15_000.0, 19_999.0, 50_000.0, 160_000.0, 2e6])
def test_interval_matches_the_training_code(pred):
    lo, hi = iv.interval([pred], CAL)
    assert pe.price_interval(pred, CAL) == pytest.approx((lo[0], hi[0]))


def test_estimate_uses_the_model_and_warns_outside_the_training_range():
    class Fixed:
        def predict(self, X):
            assert list(X.columns) == CAT_MAIN + NUM
            return np.array([15_000.0])
    out = pe.estimate(Fixed(), META, {"brand": "BMW", "production_year": 2018, "mileage_km": 900_000})
    assert out["price"] == 15_000 and out["low"] == pytest.approx(15_000 * np.exp(-0.2))
    assert len(out["warnings"]) == 1 and "Số km" in out["warnings"][0]
    old = pe.range_warnings({"production_year": 1950}, META)
    assert old == ["Năm sản xuất = 1950 nằm ngoài khoảng 1%–99% của dữ liệu huấn luyện (1990–2025)."]


def test_version_mismatch_is_reported():
    assert pe.version_mismatch({"sklearn": "0.0.1"}) is not None


# ---------------------------------------------------------------- UI (optional: needs streamlit)
def _app():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(pe.ROOT / "app.py"), default_timeout=60)


def test_estimate_page_without_a_saved_model_explains_how_to_make_one(monkeypatch):
    app = _app()
    monkeypatch.setattr(pe, "available", lambda: False)
    app.run()
    app.sidebar.radio[0].set_value("Ước tính giá").run()
    assert not app.exception and "src.intervals" in app.info[0].value


needs_usable_model = pytest.mark.skipif(
    not pe.available() or pe.version_mismatch(pe.load_meta() if pe.available() else {}) is not None,
    reason="needs models/price_model.joblib saved with this scikit-learn version")


@needs_usable_model
def test_estimate_page_gives_a_price_inside_its_interval():
    app = _app().run()
    app.sidebar.radio[0].set_value("Ước tính giá").run()
    app.button[0].click().run()
    assert not app.exception
    price = float(app.metric[0].value.replace(",", "").split()[0])
    low, high = (float(x.replace(",", "")) for x in app.metric[1].value.replace(" EUR", "").split(" – "))
    assert 0 < low < price < high


@needs_usable_model
def test_changing_the_brand_updates_the_model_list_before_submitting():
    app = _app().run()
    app.sidebar.radio[0].set_value("Ước tính giá").run()
    meta = pe.load_meta()
    other = sorted(meta["choices"]["brand_models"])[-1]
    app.selectbox[0].set_value(other).run()
    assert app.selectbox[1].options[:-1] == meta["choices"]["brand_models"][other]


@pytest.mark.skipif(not pe.available(), reason="needs models/price_model_meta.json")
def test_estimate_page_with_another_scikit_learn_version_only_warns(monkeypatch):
    app = _app()
    monkeypatch.setattr(pe, "version_mismatch", lambda meta: "phiên bản khác")
    app.run()
    app.sidebar.radio[0].set_value("Ước tính giá").run()
    assert not app.exception and len(app.selectbox) == 0
    assert "requirements-lock.txt" in app.warning[0].value
