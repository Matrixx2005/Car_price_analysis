"""Read-only report access. Deliberately independent of src.config and ML code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

# Explicit allowlist: no user-provided paths, dataset reads, or directory scans.
PAGES = {
    "Tổng quan": {
        "note": "Kết quả đã lưu của dự án AutoScout24. MAE/RMSE tính bằng EUR; thấp hơn tốt hơn. R² cao hơn tốt hơn. MedAPE tính bằng %.",
        "tables": ("scope_funnel", "price_statistics", "week2_best_per_model"),
        "figures": ("week2_best_models",),
    },
    "Dữ liệu": {
        "note": "Các bảng thống kê và EDA đã xuất; không mở dữ liệu gốc, train hay test.",
        "tables": ("raw_column_profile", "scope_funnel", "validation_after_cleaning", "country_summary", "categorical_cardinality", "brand_top20", "models_per_brand", "median_price_by_brand", "median_price_by_year_group", "median_price_by_mileage_group", "median_price_by_fuel_type", "feature_audit"),
        "figures": ("price_histograms", "categorical_counts", "numeric_correlation", "year_mileage_distribution"),
    },
    "Tuần 2": {
        "note": "GroupKFold trên train. Kết quả lưới trên tập con và xác nhận toàn train có phạm vi khác nhau; xem bảng tương ứng.",
        "tables": ("week2_best_per_model", "week2_main_grid_ranked", "week2_summary_all", "week2_effect_encoder", "week2_effect_scaler", "week2_log_target_vs_raw_mae", "week2_log_features_vs_raw_mae", "week2_model_version_vs_main_mae", "week2_confirm_full_train"),
        "figures": ("week2_best_models", "week2_heatmap_mae", "week2_scaler_effect", "week2_log_target_effect", "week2_dims_time"),
    },
    "Tuần 3": {
        "note": "Cấu hình được chọn bằng CV trên train. Các bảng week3_test_* là kết quả đánh giá cuối đã lưu, không dùng để chọn lại mô hình. HGB chỉ được đánh giá bằng CV trên train.",
        "tables": ("week3_summary_all", "week3_tune_vs_default", "week3_grouping_effect", "week3_extremes_effect", "week3_hgb_vs_models_fullcv", "week3_hgb_summary", "week3_test_metrics", "week3_test_bootstrap_ci", "week3_test_sensitivity"),
        "figures": ("week3_tuning", "week3_grouping", "week3_extremes", "week3_hgb", "week3_test_models", "week3_cv_vs_test"),
    },
    "Cải tiến": {
        "note": "Sau tuần 3, chỉ dùng train (CV theo nhóm xe): lọc nhãn nghi lỗi khỏi dòng huấn luyện và khoảng giá 90% (conformal). Kết quả test tuần 3 không đổi.",
        "tables": ("label_noise_summary", "label_noise_flagged_examples", "intervals_coverage_summary"),
        "figures": ("improvements_label_noise", "improvements_intervals"),
    },
    "Phần dư": {
        "note": "Tuần 2: chẩn đoán ngoài fold trên train. Tuần 3: sai số test đã xuất sẵn. Biểu đồ được hiển thị nguyên bản, không tính lại dự đoán.",
        "tables": ("week2_extra_train_vs_valid", "week2_extra_summary", "week2_extra_permutation_importance", "week2_extra_learning_curve", "week3_diag_summary", "week3_importance_summary", "week3_test_errors_by_price_band", "week3_test_errors_by_brand", "week3_test_errors_by_country", "week3_test_errors_by_fuel_type", "week3_test_errors_by_age_band", "week3_test_errors_by_worst"),
        "figures": ("week2_extra_residuals", "week2_extra_train_vs_valid", "week2_extra_learning_curve", "week2_extra_permutation_importance", "week3_test_pred_vs_actual", "week3_test_errors_by_group", "week3_diag_train_valid", "week3_importance", "week3_learning_curves"),
    },
}


def report_path(kind: str, name: str) -> Path:
    """Resolve only registered report assets; reject links escaping reports/."""
    if kind not in ("tables", "figures"):
        raise ValueError("Loại tài nguyên không được phép")
    allowed = {item for page in PAGES.values() for item in page[kind]}
    if name not in allowed:
        raise ValueError("Tài nguyên không nằm trong danh sách cho phép")
    suffix = ".csv" if kind == "tables" else ".png"
    path = (REPORTS / kind / (name + suffix)).resolve()
    # Compare to the lexical reports directory, not its resolved symlink target.
    if not path.is_relative_to(ROOT / "reports"):
        raise ValueError("Đường dẫn vượt ra ngoài reports/")
    return path


def read_asset(kind: str, name: str) -> bytes:
    return report_path(kind, name).read_bytes()
