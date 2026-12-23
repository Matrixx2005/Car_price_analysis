"""Launch with: python -m streamlit run app.py

Result viewer for the used-car price project. The report pages read only the allowlisted CSV/PNG/JSON files of
result_viewer.py; the 'Ước tính giá' page uses the saved model in models/. Nothing here trains, evaluates on the
test split or opens a dataset.
"""
import streamlit as st

from ui import components, theme

PAGES = {
    "": [st.Page("views/tong_quan.py", title="Tổng quan", icon=":material/home:", default=True)],
    "Quy trình học máy": [
        st.Page("views/du_lieu.py", title="1 · Dữ liệu & EDA", icon=":material/database:"),
        st.Page("views/tuan2.py", title="2 · Huấn luyện (Tuần 2)", icon=":material/model_training:"),
        st.Page("views/tuan3.py", title="3 · Tinh chỉnh (Tuần 3)", icon=":material/tune:"),
        st.Page("views/danh_gia_test.py", title="4 · Đánh giá test", icon=":material/lock:"),
        st.Page("views/cai_tien.py", title="5 · Cải tiến", icon=":material/auto_awesome:"),
    ],
    "Dùng thử mô hình": [st.Page("views/uoc_tinh_gia.py", title="Ước tính giá", icon=":material/calculate:")],
}


def main():
    st.set_page_config(page_title="Giá ô tô cũ • Học máy", page_icon="🚗", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(theme.CSS, unsafe_allow_html=True)
    page = st.navigation(PAGES)
    with st.sidebar:
        st.caption("🚗 **Dự đoán giá ô tô cũ** · AutoScout24  \nMAE / RMSE: EUR ↓ · R² ↑ · MedAPE: % ↓")
        components.glossary()
        st.caption("Chỉ đọc kết quả đã lưu trong reports/ — không tải dữ liệu, không huấn luyện, không đánh giá lại test.")
    page.run()


if __name__ == "__main__":
    main()
