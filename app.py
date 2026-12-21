"""Launch with: python -m streamlit run app.py"""
from io import BytesIO

import pandas as pd
import streamlit as st

from result_viewer import PAGES, read_asset


def main():
    st.set_page_config(page_title="Kết quả • Giá ô tô cũ", page_icon="🚗", layout="wide")
    st.title("Dự đoán giá ô tô cũ")
    st.caption("AutoScout24 · Bảng kết quả có sẵn · Chế độ chỉ đọc")
    section = st.sidebar.radio("Nội dung", list(PAGES))
    st.sidebar.info("Chỉ đọc reports/tables và reports/figures theo danh sách cho phép. Không tải dữ liệu, huấn luyện hoặc đánh giá test.")
    st.sidebar.caption("MAE / RMSE: EUR ↓ · R² ↑ · MedAPE: % ↓")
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
