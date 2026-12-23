"""Building blocks shared by every page: header, KPI row, insight box, chart frame and the raw-data section."""
from __future__ import annotations

from contextlib import contextmanager

import pandas as pd
import streamlit as st

from result_viewer import PAGES, read_asset
from ui import data, theme

MISSING = (OSError, ValueError, KeyError, IndexError, pd.errors.ParserError)


def page_header(title: str, lead: str, *, locked: bool = False) -> None:
    badge = ' <span class="lock-badge">🔒 Chỉ xem · test đã dùng 1 lần</span>' if locked else ""
    st.markdown(f"## {title}{badge}", unsafe_allow_html=True)
    st.markdown(f'<p class="lead">{lead}</p>', unsafe_allow_html=True)


def kpis(items: list[dict]) -> None:
    """items: {label, value, help?, delta?, delta_color?} — one bordered tile each, in one row."""
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        col.metric(it["label"], it["value"], delta=it.get("delta"), delta_color=it.get("delta_color", "off"),
                   help=it.get("help"), border=True, height="stretch",
                   delta_arrow="off" if it.get("delta_color", "off") == "off" else "auto")


def insight(text: str) -> None:
    """The one-to-two sentence takeaway printed under a chart."""
    st.markdown(f"💡 **Nhận xét.** {text}")


def chart(c, *, caption: str | None = None) -> None:
    st.altair_chart(c, theme=None, width="stretch")
    if caption:
        st.caption(caption)


@contextmanager
def guarded(what: str):
    """A missing or malformed report table hides one block with a warning instead of breaking the page."""
    try:
        yield
    except MISSING as exc:
        st.warning(f"Không thể hiển thị {what}: {exc}")


def glossary() -> None:
    with st.sidebar.expander("📖 Thuật ngữ & chỉ số", expanded=False):
        st.markdown(
            "- **MAE** – sai số tuyệt đối trung bình (EUR). ↓ tốt hơn.\n"
            "- **RMSE** – căn sai số bình phương trung bình (EUR); rất nhạy với vài xe giá cực lớn. ↓ tốt hơn.\n"
            "- **R²** – tỉ lệ phương sai giá được giải thích (tối đa 1). ↑ tốt hơn.\n"
            "- **MedAPE** – trung vị sai số phần trăm (%). ↓ tốt hơn.\n"
            "- **CV (GroupKFold)** – kiểm định chéo 5 fold; mọi tin đăng của **cùng một chiếc xe** (cùng VIN hoặc cùng "
            "thông số kỹ thuật) nằm chung một phía, không ở cả train lẫn valid.\n"
            "- **Tập test** – 20% dữ liệu giữ riêng, chỉ dùng **một lần** ở cuối tuần 3.\n"
            "- **HGB** – HistGradientBoosting; **RF** – Random Forest; **SVR**, **KNN**, **Ridge** – các mô hình so sánh.\n"
            "- **Khoảng 90%** – khoảng giá chứa giá thật ở khoảng 9/10 tin đăng (conformal, theo CV).")


def raw_data(page: str) -> None:
    """Every page ends with its saved tables (search, sort, CSV download) and the original PNG figures."""
    spec = PAGES[page]
    with st.expander("📄 Bảng số liệu & biểu đồ gốc", expanded=False):
        tables_tab, figures_tab = st.tabs(["Bảng kết quả", "Biểu đồ gốc (PNG)"])
        with tables_tab:
            name = st.selectbox("Chọn bảng", spec["tables"], key=f"table_{page}")
            st.caption(f"Nguồn: reports/tables/{name}.csv")
            if name.startswith("week3_test_"):
                st.warning("Kết quả test đã lưu — không chạy lại đánh giá và không chọn mô hình theo bảng này.")
            try:
                frame = data.table(name)
            except MISSING as exc:
                st.warning(f"Không thể hiển thị bảng {name}: {exc}")
            else:
                query = st.text_input("Tìm trong tất cả cột (chuỗi văn bản)", key=f"search_{page}")
                filtered = frame
                if query:
                    mask = frame.astype(str).apply(lambda c: c.str.contains(query, case=False, regex=False)).any(axis=1)
                    filtered = frame.loc[mask]
                st.caption(f"Hiển thị {theme.num(len(filtered))} / {theme.num(len(frame))} dòng · {len(frame.columns)} cột. "
                           "Bấm tiêu đề cột để sắp xếp.")
                st.dataframe(filtered, hide_index=True, width="stretch")
                st.download_button("⬇️ Tải bảng CSV gốc", read_asset("tables", name), file_name=f"{name}.csv",
                                   mime="text/csv", key=f"dl_{page}")
        with figures_tab:
            fig = st.selectbox("Chọn biểu đồ", spec["figures"], key=f"figure_{page}")
            st.caption(f"Nguồn: reports/figures/{fig}.png (biểu đồ tĩnh xuất từ notebook)")
            try:
                st.image(data.figure(fig), caption=fig)
            except MISSING as exc:
                st.warning(f"Không thể hiển thị biểu đồ {fig}: {exc}")
