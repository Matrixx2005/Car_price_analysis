"""Read-only report access. Deliberately independent of src.config and ML code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

# Explicit allowlist: no user-provided paths, dataset reads, or directory scans.
# One entry per report page of the viewer (in the order of an ML project); "tables"/"figures" are what the page's
# "raw data" section offers, and every chart on the page is drawn from these tables only.
PAGES = {
    "Tổng quan": {
        "note": "Kết quả đã lưu của dự án AutoScout24. MAE/RMSE tính bằng EUR; thấp hơn tốt hơn. R² cao hơn tốt hơn. MedAPE tính bằng %.",
        "tables": ("scope_funnel", "price_statistics", "week3_hgb_vs_models_fullcv", "label_noise_summary", "week3_test_metrics"),
        "figures": ("week2_best_models", "week3_test_models"),
    },
    "Dữ liệu & EDA": {
        "note": "Các bảng thống kê và EDA đã xuất; không mở dữ liệu gốc, train hay test.",
        "tables": ("raw_column_profile", "scope_funnel", "validation_after_cleaning", "price_statistics", "country_summary",
                   "categorical_cardinality", "brand_top20", "models_per_brand", "median_price_by_brand",
                   "median_price_by_year_group", "median_price_by_mileage_group", "median_price_by_fuel_type",
                   "median_price_by_transmission", "median_price_by_country", "feature_audit"),
        "figures": ("price_histograms", "price_boxplot", "categorical_counts", "numeric_correlation",
                    "year_mileage_distribution", "price_vs_year_mileage", "price_relationships", "cardinality"),
    },
    "Huấn luyện (Tuần 2)": {
        "note": "GroupKFold 5 fold trên tập con 20k của train. Kết quả lưới trên tập con và xác nhận toàn train có phạm vi khác nhau; xem bảng tương ứng.",
        "tables": ("week2_best_per_model", "week2_main_grid_ranked", "week2_summary_all", "week2_effect_encoder",
                   "week2_effect_scaler", "week2_log_target_vs_raw_mae", "week2_log_features_vs_raw_mae",
                   "week2_model_version_vs_main_mae", "week2_confirm_full_train", "week2_extra_train_vs_valid",
                   "week2_extra_summary", "week2_extra_permutation_importance", "week2_extra_learning_curve"),
        "figures": ("week2_best_models", "week2_heatmap_mae", "week2_heatmap_rmse", "week2_heatmap_r2",
                    "week2_heatmap_medape", "week2_scaler_effect", "week2_log_target_effect", "week2_log_features_effect",
                    "week2_model_version_effect", "week2_dims_time", "week2_extra_residuals", "week2_extra_train_vs_valid",
                    "week2_extra_learning_curve", "week2_extra_permutation_importance"),
    },
    "Tinh chỉnh (Tuần 3)": {
        "note": "Cấu hình được chọn bằng CV trên train. HGB chỉ được đánh giá bằng CV trên train.",
        "tables": ("week3_summary_all", "week3_tune_vs_default", "week3_grouping_effect", "week3_extremes_effect",
                   "week3_hgb_vs_models_fullcv", "week3_hgb_summary", "week3_diag_summary", "week3_learning_curves_summary",
                   "week3_importance_summary"),
        "figures": ("week3_tuning", "week3_grouping", "week3_extremes", "week3_hgb", "week3_diag_train_valid",
                    "week3_learning_curves", "week3_importance"),
    },
    "Đánh giá test": {
        "note": "Kết quả đánh giá cuối trên tập test (chỉ dùng một lần ở tuần 3). Chỉ để xem: không chạy lại và không chọn lại mô hình theo các bảng này.",
        "tables": ("week3_test_metrics", "week3_test_bootstrap_ci", "week3_test_sensitivity", "week3_test_errors_by_price_band",
                   "week3_test_errors_by_brand", "week3_test_errors_by_country", "week3_test_errors_by_fuel_type",
                   "week3_test_errors_by_age_band", "week3_test_errors_by_worst"),
        "figures": ("week3_test_models", "week3_cv_vs_test", "week3_test_pred_vs_actual", "week3_test_errors_by_group"),
        "json": ("week3_test_evaluation_done",),
    },
    "Cải tiến": {
        "note": "Sau tuần 3, chỉ dùng train (CV theo nhóm xe): lọc nhãn nghi lỗi khỏi dòng huấn luyện và khoảng giá 90% (conformal). Kết quả test tuần 3 không đổi.",
        "tables": ("label_noise_summary", "label_noise_flagged_examples", "intervals_coverage_summary"),
        "figures": ("improvements_label_noise", "improvements_intervals"),
    },
}

_KINDS = {"tables": ("tables", ".csv"), "figures": ("figures", ".png"), "json": ("tables", ".json")}


def report_path(kind: str, name: str) -> Path:
    """Resolve only registered report assets; reject links escaping reports/."""
    if kind not in _KINDS:
        raise ValueError("Loại tài nguyên không được phép")
    allowed = {item for page in PAGES.values() for item in page.get(kind, ())}
    if name not in allowed:
        raise ValueError("Tài nguyên không nằm trong danh sách cho phép")
    folder, suffix = _KINDS[kind]
    path = (REPORTS / folder / (name + suffix)).resolve()
    # Compare to the lexical reports directory, not its resolved symlink target.
    if not path.is_relative_to(ROOT / "reports"):
        raise ValueError("Đường dẫn vượt ra ngoài reports/")
    return path


def read_asset(kind: str, name: str) -> bytes:
    return report_path(kind, name).read_bytes()
