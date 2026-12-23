"""Guard the viewer's boundary: registered reports only, never datasets."""
import pytest

import result_viewer as viewer


@pytest.mark.parametrize("kind,name", [
    ("tables", "../../data/processed/test.parquet"),
    ("tables", "test"), ("tables", "week2_extra_oof_predictions"),
    ("data", "week2_best_per_model"),
])
def test_rejects_unregistered_paths(kind, name):
    with pytest.raises(ValueError):
        viewer.read_asset(kind, name)


def test_registered_assets_exist():
    for page in viewer.PAGES.values():
        for kind in ("tables", "figures", "json"):
            for name in page.get(kind, ()):
                assert viewer.report_path(kind, name).is_file(), name


def test_json_kind_reads_only_registered_json_reports():
    assert viewer.report_path("json", "week3_test_evaluation_done").suffix == ".json"
    with pytest.raises(ValueError):
        viewer.report_path("json", "week2_signature")          # exists on disk but is not registered
    with pytest.raises(ValueError):
        viewer.report_path("json", "week2_best_per_model")     # a table name is not a json asset


def test_reads_only_allowed_report(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    (reports / "tables").mkdir(parents=True)
    source = reports / "tables" / "price_statistics.csv"
    source.write_bytes(b"metric,value\nmedian,100\n")
    monkeypatch.setattr(viewer, "ROOT", tmp_path)
    monkeypatch.setattr(viewer, "REPORTS", reports)
    assert viewer.read_asset("tables", "price_statistics") == source.read_bytes()


def test_rejects_report_directory_redirect(tmp_path, monkeypatch):
    # Simulates a redirected reports root without requiring Windows symlink privileges.
    monkeypatch.setattr(viewer, "REPORTS", tmp_path)
    with pytest.raises(ValueError, match="reports/"):
        viewer.report_path("tables", "price_statistics")
