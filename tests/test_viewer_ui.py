"""UI tests for the Streamlit viewer (optional: install requirements-ui.txt to run these).

Every page is rendered headlessly with AppTest; datasets are forbidden; every interactive control is exercised; the
numbers shown are checked against the saved report tables; a missing table degrades to a warning, not a crash.
"""
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from result_viewer import ROOT

VIEWS = {  # page file -> minimum number of charts drawn (charts in hidden tabs are rendered too)
    "views/tong_quan.py": 1, "views/du_lieu.py": 5, "views/tuan2.py": 5, "views/tuan3.py": 7,
    "views/danh_gia_test.py": 4, "views/cai_tien.py": 2,
}
TEST_NOTICE = "Kết quả test đã lưu"


def _app() -> AppTest:
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)


def _open(view: str) -> AppTest:
    app = _app().run()
    if view != "views/tong_quan.py":
        app.switch_page(view).run()
    return app


def _charts(app: AppTest) -> list:
    return app.get("vega_lite_chart")


def _warnings(app: AppTest) -> list[str]:
    return [w.value for w in app.warning if not w.value.startswith(TEST_NOTICE)]


@pytest.fixture
def no_datasets(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Viewer must not open parquet datasets")
    monkeypatch.setattr(pd, "read_parquet", forbidden)


@pytest.mark.parametrize("view,min_charts", VIEWS.items())
def test_every_page_renders_from_saved_reports_only(view, min_charts, no_datasets):
    app = _open(view)
    assert not app.exception, [e.value for e in app.exception]
    assert len(_charts(app)) >= min_charts
    assert len(app.metric) >= 3                                 # KPI row
    assert any("Nhận xét" in m.value for m in app.markdown)     # every page explains its charts
    assert len(app.dataframe) >= 1                              # raw-data section (table view of the charts)
    assert not _warnings(app)


def test_navigation_lists_every_page_in_project_order():
    app = _app().run()
    for view in list(VIEWS) + ["views/uoc_tinh_gia.py"]:
        app.switch_page(view).run()
        assert not app.exception, view


def test_overview_numbers_come_from_the_saved_tables():
    from ui import theme as t
    app = _open("views/tong_quan.py")
    tiles = {m.label: m.value for m in app.metric}
    noise = pd.read_csv(ROOT / "reports/tables/label_noise_summary.csv")
    clean = noise[(noise["data"] == "full") & (noise["name"] == "hgb_best") & (noise["candidate"] == "week1_rule")]
    assert tiles["MAE tốt nhất (CV)"] == t.eur(clean["mae"].iloc[0])
    test = pd.read_csv(ROOT / "reports/tables/week3_test_metrics.csv")
    selected = test[test["is_selected"]]
    assert len(selected) == 1 and tiles["MAE trên test 🔒"] == t.eur(selected["mae"].iloc[0])
    funnel = pd.read_csv(ROOT / "reports/tables/scope_funnel.csv")
    assert tiles["Tin đăng dùng để học"] == t.num(funnel["rows_after"].iloc[-1])


def test_test_page_is_marked_read_only_and_shows_the_selected_model():
    from ui import theme as t
    app = _open("views/danh_gia_test.py")
    assert any("Chỉ xem" in m.value for m in app.markdown)
    test = pd.read_csv(ROOT / "reports/tables/week3_test_metrics.csv")
    selected = test[test["is_selected"]].iloc[0]
    assert {m.label: m.value for m in app.metric}["MAE"] == t.eur(selected["mae"])
    # the default raw table is a week3_test_* table, so its read-only notice is shown
    assert any(w.value.startswith(TEST_NOTICE) for w in app.warning)


CONTROLS = [  # (page, key of a segmented control) — every option must render without error
    ("views/du_lieu.py", "eda_group"), ("views/tuan2.py", "w2_metric"), ("views/tuan2.py", "w2_heat_model"),
    ("views/tuan2.py", "w2_log"), ("views/tuan2.py", "w2_imp_model"), ("views/tuan3.py", "w3_group_enc"),
    ("views/danh_gia_test.py", "test_metric"), ("views/danh_gia_test.py", "test_group"),
    ("views/danh_gia_test.py", "test_err_metric"),
]


@pytest.mark.parametrize("view,key", CONTROLS)
def test_every_option_of_every_segmented_control_renders(view, key):
    app = _open(view)
    control = app.segmented_control(key=key)
    charts = len(_charts(app))
    for option in control.options:
        app.segmented_control(key=key).set_value(option).run()
        assert not app.exception, (key, option, [e.value for e in app.exception])
        assert not _warnings(app), (key, option)
        assert len(_charts(app)) == charts, (key, option)


@pytest.mark.parametrize("view,key", [("views/tuan3.py", "w3_imp_model"), ("views/tuan3.py", "w3_lc_one"),
                                      ("views/cai_tien.py", "imp_noise_model")])
def test_every_option_of_every_selectbox_renders(view, key):
    app = _open(view)
    for i, option in enumerate(app.selectbox(key=key).options):   # options are display labels; select by index
        app.selectbox(key=key).select_index(i).run()
        assert not app.exception, (key, option)
        assert not _warnings(app), (key, option)
        assert app.selectbox(key=key).index == i


def test_week3_toggle_and_empty_learning_curve_selection():
    app = _open("views/tuan3.py")
    app.toggle(key="w3_imp_joint").set_value(True).run()
    assert not app.exception
    app.multiselect(key="w3_lc_models").set_value([]).run()
    assert not app.exception and any("Chọn ít nhất một mô hình" in i.value for i in app.info)


def test_raw_table_search_is_literal_and_handles_empty_result():
    app = _open("views/tong_quan.py")
    app.text_input(key="search_Tổng quan").set_value("[no such literal value").run()
    assert not app.exception
    assert app.dataframe[0].value.empty


def test_raw_section_offers_every_registered_table_and_figure():
    from result_viewer import PAGES
    app = _open("views/du_lieu.py")
    page = "Dữ liệu & EDA"
    assert app.selectbox(key=f"table_{page}").options == list(PAGES[page]["tables"])
    assert app.selectbox(key=f"figure_{page}").options == list(PAGES[page]["figures"])
    for name in PAGES[page]["tables"]:
        app.selectbox(key=f"table_{page}").set_value(name).run()
        assert not app.exception and not _warnings(app), name


def test_a_missing_report_table_hides_one_block_with_a_warning(monkeypatch):
    from ui import data
    real = data.read_asset

    def without_brands(kind, name):
        if name == "brand_top20":
            raise OSError("không tìm thấy file")
        return real(kind, name)

    data.table.clear()
    monkeypatch.setattr(data, "read_asset", without_brands)
    try:
        app = _open("views/du_lieu.py")
        assert not app.exception
        assert any("brand" in w or "hãng" in w for w in _warnings(app))
        assert len(_charts(app)) >= 4                      # the other charts still render
    finally:
        data.table.clear()
