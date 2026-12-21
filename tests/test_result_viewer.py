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
        for kind in ("tables", "figures"):
            for name in page[kind]:
                assert viewer.report_path(kind, name).is_file(), name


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
