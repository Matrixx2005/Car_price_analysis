"""Launch with: python -m streamlit run app.py"""
from io import BytesIO

import pandas as pd
import streamlit as st

import price_estimator as pe
from result_viewer import PAGES, read_asset

ESTIMATE = "Ước tính giá"
UNKNOWN = "(không rõ)"


@st.cache_resource
def _model():
    return pe.load_model()


def render_estimator():
    st.header(ESTIMATE)
    if not pe.available():
        st.info("Chưa có mô hình đã lưu. Tạo bằng: python -m src.intervals (cần train.parquet).")
        return
    meta = pe.load_meta()
    problem = pe.version_mismatch(meta)
    if problem:
        st.warning(problem + " Cài đúng phiên bản bằng requirements-lock.txt rồi mở lại trang này.")
        return
    ch, num = meta["choices"], meta["choices"]["numeric"]
    st.info(f"Mô hình boosting (HGB) được chọn bằng CV trên tập train; MAE CV ≈ {meta['cv']['mae']:,.0f} EUR, "
            f"khoảng 90% chứa giá thật ở {meta['cv']['coverage'] * 100:.1f}% tin đăng (CV). "
            "Mô hình này KHÔNG được đánh giá trên tập test (tập test đã dùng một lần ở tuần 3).")
    # Brand and model stay OUTSIDE the form: widgets inside a form only update on submit, so the model list would
    # otherwise keep showing the previous brand's models.
    b1, b2 = st.columns(2)
    brand = b1.selectbox("Hãng", sorted(ch["brand_models"]))
    model = b2.selectbox("Dòng xe", ch["brand_models"][brand] + [UNKNOWN], key=f"est_model_{brand}")
    with st.form("estimate"):
        c1, c2, c3 = st.columns(3)
        year = c1.number_input("Năm sản xuất", 1950, meta["reference_year"], int(num["production_year"]["median"]))
        mileage = c1.number_input("Số km đã đi", 0, 2_000_000, int(num["mileage_km"]["median"]), step=5_000)
        power = c2.number_input("Công suất (kW)", 0, 1_500, int(num["power_kw"]["median"]))
        engine = c3.number_input("Dung tích (cc, 0 = không rõ)", 0, 9_000, int(num["engine_cc"]["median"]), step=100)
        seats = c3.number_input("Số chỗ", 1, 9, int(num["nr_seats"]["median"]))
        picks = {}
        cols = st.columns(4)
        labels = {"fuel_type": "Nhiên liệu", "transmission": "Hộp số", "body_type": "Kiểu dáng", "country_code": "Quốc gia",
                  "seller_type": "Người bán", "drive_train": "Dẫn động", "body_color": "Màu"}
        for i, (col, label) in enumerate(labels.items()):
            picks[col] = cols[i % 4].selectbox(label, ch[col] + [UNKNOWN], key=f"est_{col}")
        submitted = st.form_submit_button("Ước tính")
    if not submitted:
        return
    inputs = {"brand": brand, "model": model, "production_year": year, "mileage_km": mileage, "power_kw": power,
              "engine_cc": engine or None, "nr_seats": seats, **picks}
    inputs = {k: (None if v == UNKNOWN else v) for k, v in inputs.items()}
    out = pe.estimate(_model(), meta, inputs)
    a, b = st.columns(2)
    a.metric("Giá ước tính", f"{out['price']:,.0f} EUR")
    b.metric("Khoảng 90%", f"{out['low']:,.0f} – {out['high']:,.0f} EUR")
    for w in out["warnings"]:
        st.warning(w + " Kết quả là ngoại suy, kém tin cậy.")
    st.caption("Khoảng 90%: theo CV, khoảng 9/10 tin đăng tương tự có giá nằm trong khoảng này. Đây là giá rao bán trên "
               "AutoScout24 (châu Âu, 11/2025), không phải giá giao dịch thực tế.")


def main():
    st.set_page_config(page_title="Kết quả • Giá ô tô cũ", page_icon="🚗", layout="wide")
    st.title("Dự đoán giá ô tô cũ")
    st.caption("AutoScout24 · Bảng kết quả có sẵn · Chế độ chỉ đọc")
    section = st.sidebar.radio("Nội dung", list(PAGES) + [ESTIMATE])
    st.sidebar.info("Các trang kết quả chỉ đọc reports/tables và reports/figures theo danh sách cho phép. Không tải dữ liệu, "
                    "huấn luyện hoặc đánh giá test. Trang Ước tính giá dùng mô hình đã lưu trong models/.")
    st.sidebar.caption("MAE / RMSE: EUR ↓ · R² ↑ · MedAPE: % ↓")
    if section == ESTIMATE:
        render_estimator()
        return
    page = PAGES[section]
    st.header(section)
    st.info(page["note"])

    tables_tab, figures_tab = st.tabs(["Bảng kết quả", "Biểu đồ có sẵn"])
    with tables_tab:
        name = st.selectbox("Chọn bảng", page["tables"], key=f"table_{section}")
        st.caption(f"Nguồn: reports/tables/{name}.csv")
        if name.startswith("week3_test_"):
            st.warning("Kết quả test đã lưu — không chạy lại đánh giá và không chọn mô hình theo bảng này.")
        try:
            raw = read_asset("tables", name)
            frame = pd.read_csv(BytesIO(raw))
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            st.warning(f"Không thể hiển thị bảng {name}: {exc}")
        else:
            query = st.text_input("Tìm trong tất cả cột (chuỗi văn bản)", key=f"search_{section}")
            filtered = frame
            if query:
                mask = frame.astype(str).apply(lambda col: col.str.contains(query, case=False, regex=False)).any(axis=1)
                filtered = frame.loc[mask]
            st.caption(f"Hiển thị {len(filtered):,} / {len(frame):,} dòng · {len(frame.columns)} cột. Bấm tiêu đề cột để sắp xếp.")
            st.dataframe(filtered, hide_index=True, width="stretch")
            st.download_button("Tải bảng gốc CSV", raw, file_name=f"{name}.csv", mime="text/csv")
    with figures_tab:
        figure = st.selectbox("Chọn biểu đồ", page["figures"], key=f"figure_{section}")
        st.caption(f"Nguồn: reports/figures/{figure}.png")
        try:
            content = read_asset("figures", figure)
        except (OSError, ValueError) as exc:
            st.warning(f"Không thể hiển thị biểu đồ {figure}: {exc}")
        else:
            st.image(content, caption=figure)


if __name__ == "__main__":
    main()
