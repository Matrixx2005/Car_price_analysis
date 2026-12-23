"""'Ước tính giá' page: the saved boosting model (models/), never evaluated on the test split."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import price_estimator as pe
from ui import charts as ch
from ui import components as c
from ui import data
from ui import theme as t

UNKNOWN = "(không rõ)"
OPTIONAL = {"fuel_type": "Nhiên liệu", "transmission": "Hộp số", "body_type": "Kiểu dáng", "drive_train": "Dẫn động",
            "country_code": "Quốc gia rao bán", "seller_type": "Người bán", "body_color": "Màu xe"}
HISTORY = "est_history"
LAST = "est_last"


@st.cache_resource
def _model():
    return pe.load_model()


def _brand_median(brand: str) -> float | None:
    try:
        b = data.table("median_price_by_brand")
    except c.MISSING:
        return None
    row = b[b["brand"] == brand]
    return float(row["median"].iloc[0]) if not row.empty else None


def render() -> None:
    c.page_header("Ước tính giá xe",
                  "Nhập thông số một chiếc xe cũ → mô hình HGB (tinh chỉnh + lọc nhãn lỗi) trả về <b>giá rao bán ước tính</b> "
                  "và <b>khoảng 90%</b> mà giá thật thường rơi vào.")
    if not pe.available():
        st.info("Chưa có mô hình đã lưu. Tạo bằng: python -m src.intervals (cần train.parquet).")
        return
    meta = pe.load_meta()
    problem = pe.version_mismatch(meta)
    if problem:
        st.warning(problem + " Cài đúng phiên bản bằng requirements-lock.txt rồi mở lại trang này.")
        return
    ch_, num = meta["choices"], meta["choices"]["numeric"]
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.markdown("##### 1 · Thông tin xe")
        # Brand and model stay OUTSIDE the form: widgets inside a form only update on submit, so the model list would
        # otherwise keep showing the previous brand's models.
        b1, b2 = st.columns(2)
        brand = b1.selectbox("Hãng", sorted(ch_["brand_models"]), key="est_brand")
        model = b2.selectbox("Dòng xe", ch_["brand_models"][brand] + [UNKNOWN], key=f"est_model_{brand}")
        with st.form("estimate", border=False):
            r1, r2, r3 = st.columns(3)
            year = r1.number_input("Năm sản xuất", 1950, meta["reference_year"], int(num["production_year"]["median"]),
                                   key="est_year")
            mileage = r2.number_input("Số km đã đi", 0, 2_000_000, int(num["mileage_km"]["median"]), step=5_000,
                                      key="est_mileage")
            power = r3.number_input("Công suất (kW)", 0, 1_500, int(num["power_kw"]["median"]), key="est_power",
                                    help="1 kW ≈ 1,36 mã lực (PS).")
            with st.expander("Thông số khác (không bắt buộc)"):
                st.caption("Để \"(không rõ)\" nếu không biết — mô hình xử lý được giá trị thiếu.")
                o1, o2 = st.columns(2)
                engine = o1.number_input("Dung tích (cc, 0 = không rõ)", 0, 9_000, int(num["engine_cc"]["median"]),
                                         step=100, key="est_engine")
                seats = o2.number_input("Số chỗ", 1, 9, int(num["nr_seats"]["median"]), key="est_seats")
                picks = {}
                for i, (col, label) in enumerate(OPTIONAL.items()):
                    options = [UNKNOWN] + ch_[col]
                    picks[col] = (o1 if i % 2 == 0 else o2).selectbox(label, options, key=f"est_{col}")
            submitted = st.form_submit_button("Ước tính giá", type="primary", icon=":material/calculate:", width="stretch")
        cv = meta["cv"]
        st.caption(f"Mô hình chọn bằng CV trên train: MAE ≈ {t.eur(cv['mae'])}, MedAPE ≈ {t.pct(cv['medape_pct'])}; "
                   f"khoảng 90% chứa giá thật ở {t.pct(cv['coverage'] * 100)} tin đăng (CV). "
                   "Mô hình này **không** được đánh giá trên tập test (tập test đã dùng một lần ở tuần 3).")

    if submitted:
        inputs = {"brand": brand, "model": model, "production_year": year, "mileage_km": mileage, "power_kw": power,
                  "engine_cc": engine or None, "nr_seats": seats, **picks}
        inputs = {k: (None if v == UNKNOWN else v) for k, v in inputs.items()}
        out = pe.estimate(_model(), meta, inputs)
        last = {"inputs": inputs, **out}
        st.session_state[LAST] = last
        hist = st.session_state.setdefault(HISTORY, [])
        if not hist or hist[0]["inputs"] != inputs:          # pressing the button twice adds one row, not two
            hist.insert(0, last)
        del hist[10:]

    with right:
        st.markdown("##### 2 · Kết quả")
        last = st.session_state.get(LAST)
        if last is None:
            with st.container(border=True):
                st.markdown("Chọn **hãng, dòng xe, năm, số km, công suất** rồi bấm **Ước tính giá**.  \n"
                            "Kết quả gồm giá ước tính, khoảng 90% và so sánh với giá trung vị của hãng.")
        else:
            _result(last)
    if st.session_state.get(LAST) is not None:
        _history()


def _describe(inputs: dict) -> str:
    model = inputs.get("model") or "dòng không rõ"
    return f"{inputs['brand']} {model} · {inputs['production_year']:.0f} · {t.num(inputs['mileage_km'])} km · {t.num(inputs['power_kw'])} kW"


def _result(last: dict) -> None:
    inputs, price, low, high = last["inputs"], last["price"], last["low"], last["high"]
    with st.container(border=True):
        st.caption(f"Xe: **{_describe(inputs)}**")
        med = _brand_median(inputs["brand"])
        a, b = st.columns(2)
        a.metric("Giá ước tính", t.eur(price))
        if med:
            b.metric(f"So với trung vị {inputs['brand']}", t.pct((price - med) / med * 100, 0, signed=True),
                     help=f"Giá rao trung vị của {inputs['brand']} trong dữ liệu: {t.eur(med)} (vạch đứt trên biểu đồ).")
        st.metric("Khoảng 90%", f"{t.eur(low)} – {t.eur(high)}")
        ref = (med, f"Trung vị {inputs['brand']}: {t.eur(med)}") if med else None
        c.chart(ch.price_interval(price, low, high, ref=ref),
                caption="Chấm xanh = giá ước tính · dải xanh nhạt = khoảng 90%" + (" · vạch đứt = giá trung vị của hãng." if med else "."))
        for w in last["warnings"]:
            st.warning(w + " Kết quả là ngoại suy, kém tin cậy.", icon="⚠️")
    st.caption("Khoảng 90%: theo CV, khoảng 9/10 tin đăng tương tự có giá nằm trong khoảng này. Đây là giá rao bán trên "
               "AutoScout24 (châu Âu, 11/2025), không phải giá giao dịch thực tế.")


def _history() -> None:
    hist = st.session_state.get(HISTORY, [])
    if len(hist) < 2:
        return
    st.markdown("##### 3 · So sánh các lần ước tính")
    rows = [{"Xe": _describe(h["inputs"]), "Giá ước tính": t.eur(h["price"]),
             "Khoảng 90%": f"{t.eur(h['low'])} – {t.eur(h['high'])}", "Cảnh báo": "⚠️" if h["warnings"] else ""}
            for h in hist]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if st.button("Xoá lịch sử", icon=":material/delete:", key="est_clear"):
        st.session_state[HISTORY] = []
        st.session_state.pop(LAST, None)
        st.rerun()
