"""The six report pages, in the order of the ML project. Every number and every 'Nhận xét' is computed from the
saved report tables at render time (nothing is re-trained, nothing reads the dataset or the test split)."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from ui import charts as ch
from ui import components as c
from ui import data
from ui import theme as t

VIEWS = {  # page -> file (used by the overview's step cards)
    "Dữ liệu & EDA": "views/du_lieu.py", "Huấn luyện (Tuần 2)": "views/tuan2.py",
    "Tinh chỉnh (Tuần 3)": "views/tuan3.py", "Đánh giá test": "views/danh_gia_test.py",
    "Cải tiến": "views/cai_tien.py", "Ước tính giá": "views/uoc_tinh_gia.py",
}
METRICS = {  # label -> (column stem, lower is better, formatter, axis title)
    "MAE": ("mae", True, t.eur, "MAE (EUR) ↓"),
    "RMSE": ("rmse", True, t.eur, "RMSE (EUR) ↓"),
    "R²": ("r2", False, lambda v: t.num(v, 3), "R² ↑"),
    "MedAPE": ("medape_pct", True, lambda v: t.pct(v), "MedAPE (%) ↓"),
}


def _focus(df: pd.DataFrame, mask, color=None) -> pd.DataFrame:
    df = df.copy()
    focus = df["name"].map(t.model_color) if color is None else color
    df["color"] = np.where(mask, focus, t.MUTED)
    return df


def _change(a: float, b: float) -> float:
    return (b - a) / a * 100


def _combo_label(key: str) -> str:
    """'hgb_best|full' -> 'HGB (tinh chỉnh) · toàn train'. Idempotent: an already formatted label is returned as is."""
    if "|" not in key:
        return key
    name, part = key.split("|", 1)
    return f"{t.model_label(name)} · {'toàn train' if part == 'full' else 'tập con 20k'}"


def _combos(df: pd.DataFrame) -> tuple[list[str], int]:
    """Selectable 'model|data' pairs of a table, default = tuned HGB on the full train split when present."""
    combos = list(dict.fromkeys(df["name"] + "|" + df["data"]))
    return combos, combos.index("hgb_best|full") if "hgb_best|full" in combos else 0


# ==================================================================== 1. Tổng quan
def overview() -> None:
    f = data.funnel()
    raw, kept = int(f["rows_before"].iloc[0]), int(f["rows_after"].iloc[-1])
    best, test = data.best_cv(), data.test_selected()
    c.page_header("Dự đoán giá ô tô cũ bằng học máy",
                  "Bài toán <b>hồi quy có giám sát</b>: từ thông tin một tin rao bán ô tô cũ trên AutoScout24 (châu Âu, "
                  "11/2025) — hãng, dòng xe, năm sản xuất, số km, công suất… — dự đoán <b>giá rao bán (EUR)</b>. "
                  "Trang này tóm tắt cả dự án; các trang bên trái đi theo đúng thứ tự một dự án học máy.")
    with c.guarded("các chỉ số chính"):
        cov = data.interval_coverage()
        c.kpis([
            {"label": "Tin đăng dùng để học", "value": t.num(kept),
             "help": f"Từ {t.num(raw)} tin gốc, sau các bước lọc phạm vi và làm sạch (trang Dữ liệu & EDA)."},
            {"label": "Giá rao trung vị", "value": t.eur(data.price_stat("p50"))},
            {"label": "MAE tốt nhất (CV)", "value": t.eur(best["mae"]), "delta": f"R² = {t.num(best['r2'], 3)}",
             "help": "HGB tinh chỉnh + lọc nhãn lỗi; kiểm định chéo 5 fold trên toàn bộ train. Đây là mô hình của trang Ước tính giá."},
            {"label": "MAE trên test 🔒", "value": t.eur(test["mae"]), "delta": f"cơ sở: {t.eur(test['naive_mae'])}",
             "help": f"{t.model_label(test['name'])} — mô hình được chọn ở tuần 3 bằng CV, đánh giá trên test đúng một lần. "
                     "Cơ sở = luôn dự đoán giá trung vị."},
            {"label": "Khoảng giá 90%", "value": t.pct(cov * 100), "delta": "mục tiêu: 90%",
             "help": "Tỉ lệ tin đăng có giá thật nằm trong khoảng 90% (conformal theo dải giá, CV trên train)."},
        ])

    st.markdown("#### Quy trình dự án")
    steps = [
        ("1", "Dữ liệu & EDA", "Lọc phạm vi xe cũ, làm sạch, khám phá phân bố giá và các yếu tố ảnh hưởng."),
        ("2", "Huấn luyện (Tuần 2)", "So sánh 4 mô hình × encoder × scaler bằng GroupKFold; kiểm tra biến đổi log."),
        ("3", "Tinh chỉnh (Tuần 3)", "Tinh chỉnh siêu tham số, thêm HGB, learning curve và mức quan trọng đặc trưng."),
        ("4", "Đánh giá test", "Đánh giá mô hình đã chọn trên tập test giữ riêng — đúng một lần."),
        ("5", "Cải tiến", "Lọc nhãn giá lỗi khỏi dữ liệu huấn luyện và thêm khoảng giá 90%."),
        ("6", "Ước tính giá", "Dùng thử mô hình: nhập thông số xe, nhận giá và khoảng tin cậy."),
    ]
    for row in (steps[:3], steps[3:]):
        cols = st.columns(3)
        for col, (no, name, text) in zip(cols, row):
            with col.container(border=True):
                st.markdown(f'<span class="step-no">{no}</span><span class="step-title">{name}</span>'
                            f'<p class="step-text">{text}</p>', unsafe_allow_html=True)
                st.page_link(VIEWS[name], label="Mở trang", icon=":material/arrow_forward:")

    st.markdown("#### Sai số giảm dần qua từng bước")
    with c.guarded("biểu đồ so sánh mô hình"):
        j = data.cv_journey().rename(columns={"model": "name"})
        j["label"] = j["name"].map(lambda n: "HGB (tinh chỉnh + lọc nhãn lỗi)" if n == "hgb_best_clean" else t.model_label(n))
        j["lo"], j["hi"] = j["mae_mean"] - j["mae_std"].fillna(0), j["mae_mean"] + j["mae_std"].fillna(0)
        j["text"] = j["mae_mean"].map(t.eur)
        j["std_t"] = j["mae_std"].map(lambda v: "–" if pd.isna(v) else f"± {t.eur(v)}")
        j["r2_t"] = j["r2_mean"].map(lambda v: t.num(v, 3))
        j = _focus(j, j["mae_mean"] == j["mae_mean"].min())
        order = list(j.sort_values("mae_mean", ascending=False)["label"])
        c.chart(ch.hbar(j, label="label", value="mae_mean", text="text", lo="lo", hi="hi", order=order,
                        x_title="MAE trung bình 5 fold (EUR) ↓",
                        tips=[("label", "Mô hình"), ("text", "MAE"), ("std_t", "Độ lệch chuẩn giữa fold"),
                              ("r2_t", "R²"), ("source", "Nguồn")]),
                caption="Cùng một cách đánh giá cho mọi thanh: GroupKFold 5 fold trên toàn bộ tập train. Vạch đen = ± 1 độ lệch chuẩn giữa các fold.")
        worst, top = j.loc[j["mae_mean"].idxmax()], j.loc[j["mae_mean"].idxmin()]
        c.insight(f"Từ {worst['label']} ({t.eur(worst['mae_mean'])}) đến {top['label']} ({t.eur(top['mae_mean'])}), "
                  f"MAE giảm {t.pct(-_change(worst['mae_mean'], top['mae_mean']))}. Các mô hình cây (Random Forest, HGB) "
                  "dẫn đầu vì nắm được quan hệ phi tuyến giữa giá với dòng xe, công suất và tuổi xe.")
    st.info("**Vì sao có hai con số \"tốt nhất\"?** Tuần 3 chọn **Random Forest (tinh chỉnh)** bằng CV rồi mới mở tập test "
            "đúng một lần (MAE test ở trên). HGB và bước lọc nhãn được thêm *sau đó*, chỉ đánh giá bằng CV trên train — "
            "không được chọn lại theo test, nên kết quả test của tuần 3 giữ nguyên.", icon="ℹ️")
    c.raw_data("Tổng quan")


# ==================================================================== 2. Dữ liệu & EDA
STEP_NAMES = {
    "used_only": "Chỉ xe đã qua sử dụng", "offer_type": "Loại tin = xe cũ (U)", "vehicle_type": "Chỉ xe con (Car)",
    "commercial_body_type": "Bỏ thân xe thương mại", "currency": "Chỉ giá bằng EUR", "price_not_null": "Có giá",
    "price_positive": "Giá > 0", "price_min": "Giá ≥ 100 €", "content_duplicates": "Bỏ tin đăng trùng lặp",
}
GROUPS = {  # label -> (table, key column, natural order?)
    "Hãng": ("median_price_by_brand", "brand", False), "Năm sản xuất": ("median_price_by_year_group", "year_group", True),
    "Số km": ("median_price_by_mileage_group", "mileage_group", True),
    "Nhiên liệu": ("median_price_by_fuel_type", "fuel_type", False),
    "Hộp số": ("median_price_by_transmission", "transmission", False),
    "Quốc gia": ("median_price_by_country", "country_code", False),
}


def eda() -> None:
    c.page_header("Dữ liệu & khám phá (EDA)",
                  "Nguồn: tin rao bán ô tô trên AutoScout24 (11/2025). Trang này chỉ đọc các bảng thống kê đã xuất — "
                  "không mở dữ liệu gốc, train hay test.")
    with c.guarded("các chỉ số dữ liệu"):
        f = data.funnel()
        raw, kept = int(f["rows_before"].iloc[0]), int(f["rows_after"].iloc[-1])
        card = data.table("categorical_cardinality").set_index("column")["n_unique"]
        c.kpis([
            {"label": "Tin đăng gốc", "value": t.num(raw)},
            {"label": "Sau lọc & làm sạch", "value": t.num(kept), "delta": f"−{t.pct((raw - kept) / raw * 100)}"},
            {"label": "Hãng xe", "value": t.num(card.get("brand", np.nan))},
            {"label": "Dòng xe", "value": t.num(card.get("model", np.nan))},
            {"label": "Quốc gia", "value": t.num(card.get("country_code", np.nan))},
        ])
    tab1, tab2, tab3, tab4 = st.tabs(["🧹 Làm sạch dữ liệu", "📊 Phân bố giá", "🔎 Giá theo đặc điểm", "🚘 Số lượng tin"])
    with tab1, c.guarded("bảng các bước làm sạch"):
        f = data.funnel()
        f = f[f["rows_removed"] > 0].copy()
        f["label"] = f["step"].map(lambda s: STEP_NAMES.get(s, s))
        f["text"] = f["rows_removed"].map(lambda v: f"−{t.num(v)}")
        f["after_t"] = f["rows_after"].map(t.num)
        f["color"] = t.BLUE
        c.chart(ch.hbar(f, label="label", value="rows_removed", text="text", order=list(f["label"]),
                        x_title="Số tin bị loại ở bước này",
                        tips=[("label", "Bước"), ("text", "Số tin bị loại"), ("after_t", "Còn lại"), ("rule", "Điều kiện")]),
                caption="Các bước theo đúng thứ tự áp dụng (từ trên xuống); chỉ hiện bước có loại tin.")
        top = f.loc[f["rows_removed"].idxmax()]
        c.insight(f"Bước loại nhiều nhất là **{top['label'].lower()}** ({t.num(top['rows_removed'])} tin): dự án chỉ dự đoán "
                  "giá **xe cũ**, nên xe mới, xe trưng bày và tin không xác nhận đã qua sử dụng bị loại trước khi chia train/test.")
    with tab2, c.guarded("phân bố giá"):
        s = data.table("price_statistics").set_index("statistic")["value"]
        c.kpis([{"label": "Trung vị", "value": t.eur(s["p50"])}, {"label": "Trung bình", "value": t.eur(s["mean"])},
                {"label": "50% tin ở giữa (EUR)", "value": f"{t.short_eur(s['p25'])} – {t.short_eur(s['p75'])}",
                 "help": f"Từ phân vị 25% ({t.eur(s['p25'])}) đến phân vị 75% ({t.eur(s['p75'])})."},
                {"label": "Độ lệch (skew)", "value": t.num(s["skew"], 1), "delta": f"sau log: {t.num(s['skew_log1p'], 2)}"}])
        c.chart(ch.percentile_strip(s.to_dict()),
                caption="Hộp xanh = 25%–75% tin đăng, vạch đậm = 5%–95%, vạch nhạt = 1%–99%, chấm = trung vị. Trục log.")
        c.insight(f"Giá **lệch phải rất mạnh** (skew {t.num(s['skew'], 1)}; trung bình {t.eur(s['mean'])} > trung vị "
                  f"{t.eur(s['p50'])}; lớn nhất {t.compact_eur(s['max'])}). Sau biến đổi log, skew chỉ còn "
                  f"{t.num(s['skew_log1p'], 2)} — lý do các mô hình được thử với **log(giá)** làm mục tiêu và MAE/MedAPE "
                  "được ưu tiên hơn RMSE.")
    with tab3:
        pick = st.segmented_control("Xem giá trung vị theo", list(GROUPS), default="Hãng", required=True, key="eda_group")
        with c.guarded(f"giá theo {pick}"):
            name, key, ordered = GROUPS[pick]
            g = data.table(name).copy()
            g["text"] = g["median"].map(t.eur)
            g["n_t"] = g["n"].map(t.num)
            tips = [(key, pick), ("text", "Giá trung vị"), ("n_t", "Số tin")]
            if ordered:
                c.chart(ch.vbar(g, label=key, value="median", text="text", order=list(g[key]), y_title="Giá trung vị (EUR)",
                                x_title=pick, tips=tips))
            else:
                g["color"] = t.BLUE
                c.chart(ch.hbar(g, label=key, value="median", text="text", x_title="Giá trung vị (EUR)", tips=tips,
                                order=list(g.sort_values("median", ascending=False)[key])))
            hi, lo = g.loc[g["median"].idxmax()], g.loc[g["median"].idxmin()]
            c.insight(f"Theo {pick.lower()}, giá trung vị cao nhất ở **{hi[key]}** ({t.eur(hi['median'])}, {t.num(hi['n'])} tin) "
                      f"và thấp nhất ở **{lo[key]}** ({t.eur(lo['median'])}) — chênh {t.num(hi['median'] / lo['median'], 1)} lần. "
                      + (f"Theo thứ tự nhóm, giá trung vị đi từ {t.eur(g['median'].iloc[0])} ({g[key].iloc[0]}) đến "
                         f"{t.eur(g['median'].iloc[-1])} ({g[key].iloc[-1]}) — một quan hệ mạnh nhưng không hoàn toàn tuyến tính."
                         if ordered else "Nhóm ít tin (xem số tin trong tooltip) cho trung vị kém ổn định hơn."))
    with tab4:
        left, right = st.columns(2)
        with left, c.guarded("số tin theo hãng"):
            b = data.table("brand_top20").copy()
            b["text"], b["color"] = b["n"].map(t.num), t.BLUE
            st.markdown("**20 hãng nhiều tin nhất**")
            c.chart(ch.hbar(b, label="brand", value="n", text="text", x_title="Số tin đăng",
                            order=list(b.sort_values("n", ascending=False)["brand"]), tips=[("brand", "Hãng"), ("text", "Số tin")]))
        with right, c.guarded("số tin theo quốc gia"):
            k = data.table("country_summary").copy()
            k["text"], k["color"] = k["share_pct"].map(lambda v: t.pct(v, 2 if v < 0.1 else 1)), t.BLUE
            k["n_t"], k["med_t"] = k["n"].map(t.num), k["median_price"].map(t.eur)
            st.markdown("**Tỉ lệ tin theo quốc gia**")
            c.chart(ch.hbar(k, label="country_code", value="share_pct", text="text", x_title="% số tin", x_format=".0f",
                            order=list(k.sort_values("share_pct", ascending=False)["country_code"]),
                            tips=[("country_code", "Quốc gia"), ("text", "Tỉ lệ"), ("n_t", "Số tin"), ("med_t", "Giá trung vị")]))
        with c.guarded("nhận xét số lượng tin"):
            b, k = data.table("brand_top20"), data.table("country_summary")
            top2 = b.sort_values("n", ascending=False).head(2)
            share = top2["n"].sum() / int(data.funnel()["rows_after"].iloc[-1]) * 100
            top_c = k.sort_values("share_pct", ascending=False).iloc[0]
            c.insight(f"Dữ liệu **không cân bằng**: riêng {top2.iloc[0]['brand']} và {top2.iloc[1]['brand']} đã chiếm "
                      f"{t.pct(share, 0)} số tin, {top_c['country_code']} chiếm {t.pct(top_c['share_pct'])}. Mô hình có nhiều ví dụ "
                      "để học ở các nhóm lớn; với hãng hoặc quốc gia ít tin, dự đoán kém chắc chắn hơn (xem sai số theo nhóm "
                      "ở trang Đánh giá test).")
    c.raw_data("Dữ liệu & EDA")


# ==================================================================== 3. Tuần 2
LOG_TESTS = {
    "Log mục tiêu (giá)": ("week2_log_target_vs_raw_mae", "Học log(giá) thay vì giá gốc"),
    "Log đặc trưng số": ("week2_log_features_vs_raw_mae", "Lấy log của số km, công suất…"),
    "Thêm model_version": ("week2_model_version_vs_main_mae", "Thêm cột phiên bản xe vào đặc trưng"),
}


def week2() -> None:
    c.page_header("Huấn luyện & so sánh mô hình (Tuần 2)",
                  "4 mô hình (Ridge, KNN, SVR, Random Forest) × 4 cách mã hoá biến phân loại × 4 cách chuẩn hoá, "
                  "đánh giá bằng <b>GroupKFold 5 fold</b> trên tập con 20k của train.")
    with c.guarded("các chỉ số tuần 2"):
        grid, bestm, naive = data.table("week2_main_grid_ranked"), data.table("week2_best_per_model"), data.week2_naive_mae()
        top = bestm.loc[bestm["mae_mean"].idxmin()]
        c.kpis([{"label": "Số cấu hình đã thử", "value": t.num(len(grid))},
                {"label": f"Tốt nhất: {t.MODEL_NAMES.get(top['model'], top['model'])} · MAE (CV)", "value": t.eur(top["mae_mean"]),
                 "delta": f"{t.ENCODERS.get(top['encoder'], top['encoder'])} · {t.SCALERS.get(top['scaler'], top['scaler'])}"},
                {"label": "Cơ sở: dự đoán trung vị", "value": t.eur(naive), "delta": f"−{t.pct(-_change(naive, top['mae_mean']))} nhờ mô hình"}])
    tabs = st.tabs(["🏁 So sánh mô hình", "🧩 Encoder × Scaler", "📐 Biến đổi log", "🎯 Overfitting", "⭐ Mức quan trọng"])
    with tabs[0]:
        metric = st.segmented_control("Chỉ số", list(METRICS), default="MAE", required=True, key="w2_metric")
        with c.guarded("so sánh mô hình"):
            stem, lower, fmt, title = METRICS[metric]
            naive = data.week2_naive_mae()
            m = data.table("week2_best_per_model").rename(columns={"model": "name"}).copy()
            m["v"], m["sd"] = m[f"{stem}_mean"], m[f"{stem}_std"]
            m["lo"], m["hi"] = (m["v"] - m["sd"]).clip(lower=0), m["v"] + m["sd"]
            m["label"], m["text"], m["sd_t"] = m["name"].map(t.model_label), m["v"].map(fmt), m["sd"].map(fmt)
            m["cfg"] = m["encoder"].map(t.ENCODERS) + " · " + m["scaler"].map(t.SCALERS)
            bestv = m["v"].min() if lower else m["v"].max()
            m = _focus(m, m["v"] == bestv)
            ref = (naive, f"Cơ sở trung vị: {t.eur(naive)}") if metric == "MAE" else None
            c.chart(ch.hbar(m, label="label", value="v", text="text", lo="lo", hi="hi", x_title=title, ref=ref,
                            x_format=".2f" if metric == "R²" else ",.0f",
                            order=list(m.sort_values("v", ascending=not lower)["label"]),
                            tips=[("label", "Mô hình"), ("text", metric), ("sd_t", "Độ lệch chuẩn giữa fold"), ("cfg", "Cấu hình tốt nhất")]),
                    caption="Mỗi thanh = cấu hình tốt nhất của mô hình đó (theo MAE). Vạch đen = ± 1 độ lệch chuẩn giữa 5 fold.")
            b = m.loc[m["v"] == bestv].iloc[0]
            c.insight(f"Theo {metric}, **{b['label']}** tốt nhất ({b['text']}). Độ lệch chuẩn giữa các fold khá lớn "
                      "(đặc biệt với RMSE và R²) vì mỗi fold chứa vài xe siêu đắt khác nhau — một lý do để chọn mô hình theo MAE.")
    with tabs[1], c.guarded("bản đồ nhiệt encoder × scaler"):
        grid = data.table("week2_main_grid_ranked")
        models = list(dict.fromkeys(grid["model"]))
        mdl = st.segmented_control("Mô hình", models, default="rf" if "rf" in models else models[0], required=True,
                                   format_func=lambda x: t.MODEL_NAMES.get(x, x), key="w2_heat_model")
        g = grid[(grid["model"] == mdl)].copy()
        g["enc"], g["sc"] = g["encoder"].map(t.ENCODERS), g["scaler"].map(t.SCALERS)
        g["gap"] = (g["mae_mean"] / g["mae_mean"].min() - 1) * 100
        g["text"] = g["mae_mean"].map(t.num) + np.where(g["gap"] == 0, " ★", "")
        g["mae_t"], g["gap_t"] = g["mae_mean"].map(t.eur), g["gap"].map(lambda v: t.pct(v, signed=True))
        c.chart(ch.heatmap(g, x="enc", y="sc", value="gap", text="text", color_title="% kém hơn ô tốt nhất",
                           x_order=[t.ENCODERS[k] for k in t.ENCODERS if k in set(g["encoder"])],
                           y_order=[t.SCALERS[k] for k in t.SCALERS if k in set(g["scaler"])], x_title="Encoder",
                           tips=[("enc", "Encoder"), ("sc", "Scaler"), ("mae_t", "MAE"), ("gap_t", "So với ô tốt nhất")]),
                caption="Số trong ô = MAE (EUR); ★ = cấu hình tốt nhất của mô hình. Màu đậm hơn = kém hơn.")
        eff = data.table("week2_effect_scaler").set_index("model")["spread_pct_of_min"]
        c.insight(f"Đổi scaler làm MAE thay đổi tới **{t.pct(eff.get('svr', np.nan))} với SVR** và {t.pct(eff.get('knn', np.nan))} với KNN "
                  f"(mô hình dựa trên khoảng cách nên cần cùng thang đo), nhưng chỉ **{t.pct(eff.get('rf', np.nan), 2)} với Random Forest** — "
                  "mô hình cây chỉ so sánh ngưỡng nên không phụ thuộc thang đo.")
    with tabs[2]:
        which = st.segmented_control("Thí nghiệm", list(LOG_TESTS), default="Log mục tiêu (giá)", required=True, key="w2_log")
        with c.guarded("ảnh hưởng của biến đổi"):
            name, desc = LOG_TESTS[which]
            d = data.table(name).copy()
            d["label"] = d["model"].map(lambda x: t.MODEL_NAMES.get(x, x)) + " · " + d["encoder"].map(t.ENCODERS)
            d["text"] = d["rel_change_pct"].map(lambda v: t.pct(v, signed=True))
            d["folds_t"] = d["folds_b_better"].astype(int).astype(str) + "/" + d["folds"].astype(int).astype(str)
            d["a_t"], d["b_t"] = d["a_mean"].map(t.eur), d["b_mean"].map(t.eur)
            c.chart(ch.diverging(d, label="label", value="rel_change_pct", text="text", x_title=f"Thay đổi MAE (%) khi: {desc.lower()}",
                                 tips=[("label", "Mô hình · encoder"), ("a_t", "MAE trước"), ("b_t", "MAE sau"), ("text", "Thay đổi"),
                                       ("folds_t", "Số fold tốt hơn")]),
                    caption="Xanh = MAE giảm (tốt hơn), đỏ = MAE tăng. Tooltip cho biết số fold cải thiện trên 5.")
            better = int((d["rel_change_pct"] < 0).sum())
            c.insight(f"{desc}: cải thiện ở **{better}/{len(d)}** tổ hợp mô hình · encoder. "
                      f"Mạnh nhất: {d.loc[d['rel_change_pct'].idxmin(), 'label']} ({t.pct(d['rel_change_pct'].min(), signed=True)}); "
                      f"tệ nhất: {d.loc[d['rel_change_pct'].idxmax(), 'label']} ({t.pct(d['rel_change_pct'].max(), signed=True)}).")
    with tabs[3], c.guarded("so sánh train và valid"):
        o = data.table("week2_extra_train_vs_valid").rename(columns={"model": "name"}).copy()
        o["label"] = o["name"].map(t.model_label)
        o["text"] = "chênh " + o["mae_gap_eur"].map(t.eur)
        o["tr_t"], o["va_t"] = o["mae_train_mean"].map(t.eur), o["mae_valid_mean"].map(t.eur)
        c.chart(ch.dumbbell(o, label="label", a="mae_train_mean", b="mae_valid_mean", a_name="MAE trên train",
                            b_name="MAE trên valid", x_title="MAE (EUR) ↓", text="text",
                            tips=[("label", "Mô hình"), ("tr_t", "MAE train"), ("va_t", "MAE valid"), ("text", "Khoảng cách")]),
                caption="Train = các fold dùng để học; valid = fold giữ lại. Khoảng cách lớn = học thuộc (overfitting).")
        knn = o[o["name"] == "knn"].iloc[0] if (o["name"] == "knn").any() else None
        ridge = o[o["name"] == "ridge"].iloc[0] if (o["name"] == "ridge").any() else None
        text = ""
        if knn is not None:
            text += (f"KNN gần như **học thuộc** train (MAE train {t.eur(knn['mae_train_mean'])} so với valid "
                     f"{t.eur(knn['mae_valid_mean'])}) — dấu hiệu overfitting rõ của KNN với trọng số theo khoảng cách. ")
        if ridge is not None:
            text += (f"Ngược lại, Ridge có train ≈ valid nhưng cả hai đều cao ({t.eur(ridge['mae_valid_mean'])}) — "
                     "**underfitting**: mô hình tuyến tính quá đơn giản cho giá gốc.")
        c.insight(text)
    with tabs[4], c.guarded("mức quan trọng đặc trưng"):
        imp = data.table("week2_extra_permutation_importance")
        models = list(dict.fromkeys(imp["model"]))
        mdl = st.segmented_control("Mô hình", models, default="rf" if "rf" in models else models[0], required=True,
                                   format_func=lambda x: t.MODEL_NAMES.get(x, x), key="w2_imp_model")
        p = imp[imp["model"] == mdl].sort_values("mae_increase_mean", ascending=False).head(12).copy()
        p["label"] = p["feature"].map(lambda f: t.FEATURES.get(f, f))
        p["lo"] = (p["mae_increase_mean"] - p["mae_increase_std_over_folds"]).clip(lower=0)
        p["hi"] = p["mae_increase_mean"] + p["mae_increase_std_over_folds"]
        p["text"], p["color"] = "+" + p["mae_increase_mean"].map(t.eur), t.model_color(mdl)
        c.chart(ch.hbar(p, label="label", value="mae_increase_mean", text="text", lo="lo", hi="hi",
                        order=list(p["label"]), x_title="MAE tăng thêm khi xáo trộn đặc trưng (EUR)",
                        tips=[("label", "Đặc trưng"), ("text", "MAE tăng")]),
                caption="Permutation importance: xáo trộn ngẫu nhiên một cột trên fold valid và đo MAE tăng bao nhiêu.")
        c.insight(f"Với {t.MODEL_NAMES.get(mdl, mdl)}, **{p.iloc[0]['label']}** quan trọng nhất (xáo trộn làm MAE tăng "
                  f"{t.eur(p.iloc[0]['mae_increase_mean'])}), tiếp theo là {p.iloc[1]['label']} và {p.iloc[2]['label']}.")
    c.raw_data("Huấn luyện (Tuần 2)")


# ==================================================================== 4. Tuần 3
NAMED = {"knn_default": "KNN (mặc định)", "ridge_default": "Ridge (mặc định)", "rf_default": "Random Forest (mặc định)",
         "hgb_default": "HGB (mặc định)", "hgb_best": "HGB (tinh chỉnh)"}
LC_DASH = {"default": [5, 4]}


def week3() -> None:
    c.page_header("Tinh chỉnh & chẩn đoán (Tuần 3)",
                  "Tinh chỉnh siêu tham số cho từng mô hình, thêm <b>HistGradientBoosting (HGB)</b>, rồi chẩn đoán bằng "
                  "learning curve và mức quan trọng đặc trưng. Mọi lựa chọn đều dựa trên CV trên train.")
    with c.guarded("các chỉ số tuần 3"):
        hgb = data.table("week3_hgb_vs_models_fullcv").set_index("model")
        n_cfg = len(data.table("week3_summary_all")) + len(data.table("week3_hgb_summary"))
        hb, rf = hgb.loc["hgb_best"], hgb.loc["rf_default"]
        c.kpis([{"label": "Cấu hình đã thử", "value": t.num(n_cfg)},
                {"label": "HGB tinh chỉnh · MAE (CV)", "value": t.eur(hb["mae_mean"]), "delta": f"R² = {t.num(hb['r2_mean'], 3)}"},
                {"label": "Random Forest mặc định", "value": t.eur(rf["mae_mean"])},
                {"label": "HGB so với RF", "value": t.pct(_change(rf["mae_mean"], hb["mae_mean"]), signed=True),
                 "delta": f"tốt hơn ở {int(rf['hgb_best_wins_folds'])}/5 fold", "delta_color": "off"}])
    tabs = st.tabs(["🎛️ Tinh chỉnh siêu tham số", "🚀 HGB so với các mô hình", "📈 Learning curve", "⭐ Mức quan trọng",
                    "🧪 Nhóm hiếm & ngoại lai"])
    with tabs[0], c.guarded("kết quả tinh chỉnh"):
        d = data.table("week3_tune_vs_default").rename(columns={"model": "name"}).copy()
        d["label"] = d["name"].map(lambda x: t.MODEL_NAMES.get(x, x))
        d["text"] = d["gain_pct"].map(lambda v: t.pct(v, signed=True)) + " (" + d["folds_tuned_better"].astype(int).astype(str) + "/5 fold)"
        d["a_t"], d["b_t"] = d["default_mae"].map(t.eur), d["tuned_mae"].map(t.eur)
        d["n_t"] = d["n_configs_tried"].astype(int).astype(str)
        c.chart(ch.dumbbell(d, label="label", a="default_mae", b="tuned_mae", a_name="Mặc định", b_name="Đã tinh chỉnh",
                            x_title="MAE CV trên tập con 20k (EUR) ↓", text="text",
                            tips=[("label", "Mô hình"), ("a_t", "MAE mặc định"), ("b_t", "MAE tinh chỉnh"), ("text", "Thay đổi"),
                                  ("n_t", "Số cấu hình thử"), ("tuned_params", "Tham số chọn")]))
        big, small = d.loc[d["gain_pct"].idxmin()], d.loc[d["gain_pct"].idxmax()]
        c.insight(f"Tinh chỉnh giúp **{big['label']}** nhiều nhất ({t.pct(big['gain_pct'], signed=True)}, nhờ học log(giá) và chọn "
                  f"lại hệ số phạt), còn **{small['label']}** gần như không đổi ({t.pct(small['gain_pct'], signed=True)}) — "
                  "tham số mặc định của nó đã tốt.")
    with tabs[1], c.guarded("so sánh HGB"):
        hgb = data.table("week3_hgb_vs_models_fullcv").set_index("model")
        hb, rf = hgb.loc["hgb_best"], hgb.loc["rf_default"]
        d = hgb.reset_index().rename(columns={"model": "name"})
        d["label"] = d["name"].map(lambda n: NAMED.get(n, t.model_label(n)))
        d["lo"], d["hi"] = d["mae_mean"] - d["mae_std"], d["mae_mean"] + d["mae_std"]
        d["text"], d["sd_t"] = d["mae_mean"].map(t.eur), d["mae_std"].map(lambda v: f"± {t.eur(v)}")
        d["fit_t"] = d["fit_seconds"].map(lambda v: f"{t.num(v, 0)} giây")
        d = _focus(d, d["name"] == "hgb_best")
        c.chart(ch.hbar(d, label="label", value="mae_mean", text="text", lo="lo", hi="hi", x_title="MAE CV toàn train (EUR) ↓",
                        order=list(d.sort_values("mae_mean", ascending=False)["label"]),
                        tips=[("label", "Mô hình"), ("text", "MAE"), ("sd_t", "Độ lệch chuẩn"), ("fit_t", "Thời gian huấn luyện/fold"),
                              ("source", "Nguồn")]))
        c.insight(f"HGB tinh chỉnh đạt MAE {t.eur(hb['mae_mean'])}, thấp hơn Random Forest mặc định "
                  f"{t.pct(-_change(rf['mae_mean'], hb['mae_mean']))} và tốt hơn ở {int(rf['hgb_best_wins_folds'])}/5 fold, "
                  f"trong khi huấn luyện nhanh hơn ({t.num(hb['fit_seconds'])} so với {t.num(rf['fit_seconds'])} giây/fold).")
    with tabs[2], c.guarded("learning curve"):
        lc = data.table("week3_learning_curves_summary")
        names = list(dict.fromkeys(lc["name"]))
        chosen = st.multiselect("Mô hình hiển thị", names, default=names, format_func=t.model_label, key="w3_lc_models")
        d = lc[lc["name"].isin(chosen)].copy()
        d["label"] = d["name"].map(t.model_label)
        d["lo"], d["hi"] = d["mae_valid"] - d["mae_valid_std"], d["mae_valid"] + d["mae_valid_std"]
        d["n_t"], d["mae_t"] = d["n_train_used"].map(t.num), d["mae_valid"].map(t.eur)
        colors = {t.model_label(n): t.model_color(n) for n in names if n in chosen}
        dashes = {t.model_label(n): LC_DASH["default"] for n in names if n in chosen and n.endswith("_default")}
        if d.empty:
            st.info("Chọn ít nhất một mô hình.")
        else:
            c.chart(ch.lines(d, x="n_train_used", y="mae_valid", series="label", x_title="Số dòng huấn luyện",
                             y_title="MAE trên valid (EUR) ↓", colors=colors, dashes=dashes, lo="lo", hi="hi",
                             tips=[("label", "Mô hình"), ("n_t", "Số dòng train"), ("mae_t", "MAE valid")]),
                    caption="Nét đứt = tham số mặc định. Dải mờ = ± 1 độ lệch chuẩn giữa 5 fold.")
        one = st.selectbox("Train so với valid của mô hình", names, format_func=t.model_label, key="w3_lc_one")
        e = lc[lc["name"] == one].melt(id_vars=["n_train_used"], value_vars=["mae_train", "mae_valid"], var_name="split",
                                        value_name="mae")
        e["split"] = e["split"].map({"mae_train": "Train", "mae_valid": "Valid"})
        e["n_t"], e["mae_t"] = e["n_train_used"].map(t.num), e["mae"].map(t.eur)
        c.chart(ch.lines(e, x="n_train_used", y="mae", series="split", x_title="Số dòng huấn luyện", y_title="MAE (EUR) ↓",
                         colors={"Train": t.NEUTRAL, "Valid": t.model_color(one)}, dashes={"Train": [5, 4]}, height=280,
                         y_zero=True, tips=[("split", "Tập"), ("n_t", "Số dòng train"), ("mae_t", "MAE")]))
        h = lc[lc["name"] == "hgb_best"].sort_values("fraction")
        if len(h) >= 2:
            c.insight(f"MAE valid của HGB vẫn giảm khi tăng dữ liệu (từ {t.eur(h['mae_valid'].iloc[-2])} xuống "
                      f"{t.eur(h['mae_valid'].iloc[-1])} khi tăng từ {t.num(h['n_train_used'].iloc[-2])} lên "
                      f"{t.num(h['n_train_used'].iloc[-1])} dòng): đường cong **chưa bão hoà**, thêm dữ liệu vẫn có thể giúp.")
    with tabs[3], c.guarded("mức quan trọng"):
        imp = data.table("week3_importance_summary")
        combos, default = _combos(imp)
        left, right = st.columns([2, 1])
        key = left.selectbox("Mô hình", combos, index=default, format_func=_combo_label, key="w3_imp_model").split("|")
        joint = right.toggle("Gồm nhóm đặc trưng gộp", value=False, key="w3_imp_joint",
                             help="Xáo trộn cùng lúc các cột liên quan (hãng + dòng xe, năm + tuổi xe).")
        p = imp[(imp["name"] == key[0]) & (imp["data"] == key[1])].copy()
        if not joint:
            p = p[p["kind"] == "single"]
        p = p[p["delta_mae"] > 0].sort_values("delta_mae", ascending=False).head(14)
        p["label"] = p["feature"].map(lambda f: t.FEATURES.get(f, f))
        p["lo"] = (p["delta_mae"] - p["delta_mae_std_folds"]).clip(lower=0)
        p["hi"] = p["delta_mae"] + p["delta_mae_std_folds"]
        p["text"] = "+" + p["delta_mae"].map(t.eur)
        p["color"] = np.where(p["kind"] == "joint", t.MUTED, t.model_color(key[0]))
        p["kind_t"] = p["kind"].map({"single": "một cột", "joint": "nhóm gộp"})
        c.chart(ch.hbar(p, label="label", value="delta_mae", text="text", lo="lo", hi="hi", order=list(p["label"]),
                        x_title="MAE tăng thêm khi xáo trộn (EUR)",
                        tips=[("label", "Đặc trưng"), ("text", "MAE tăng"), ("kind_t", "Loại")]),
                caption="Thanh xám = nhóm gộp (xáo trộn nhiều cột cùng lúc)." if joint else None)
        single = p[p["kind"] == "single"]
        if len(single) >= 3:
            c.insight(f"Ba đặc trưng quan trọng nhất: **{single.iloc[0]['label']}**, **{single.iloc[1]['label']}** và "
                      f"**{single.iloc[2]['label']}** (xáo trộn riêng {single.iloc[0]['label']} làm MAE tăng {single.iloc[0]['text'].lstrip('+')}) — "
                          "mô hình dựa chủ yếu vào loại xe, sức mạnh động cơ và mức độ sử dụng, khớp với trực giác về giá xe cũ.")
    with tabs[4]:
        left, right = st.columns(2)
        with left:
            st.markdown("**Thêm phiên bản xe (model_version) + gộp danh mục hiếm**")
            st.caption("So với cùng mô hình khi không dùng model_version.")
            enc = st.segmented_control("Encoder", ["onehot", "target"], default="onehot", required=True,
                                       format_func=lambda x: t.ENCODERS.get(x, x), key="w3_group_enc")
            with c.guarded("ảnh hưởng gộp hạng hiếm"):
                g = data.table("week3_grouping_effect")
                g = g[g["encoder"] == enc].copy()
                g["label"] = g["model"].map(lambda x: t.MODEL_NAMES.get(x, x)) + " · " + g["rare_min_count"].astype(str).map(
                    lambda n: "không gộp" if n == "none" else f"gộp < {n} lần")
                g["text"] = g["rel_change_pct"].map(lambda v: t.pct(v, signed=True))
                g["folds_t"] = g["folds_better"].astype(int).astype(str) + "/5"
                c.chart(ch.diverging(g, label="label", value="rel_change_pct", text="text", x_title="Thay đổi MAE (%)",
                                     order=list(g["label"]), tips=[("label", "Mô hình · ngưỡng"), ("text", "Thay đổi MAE"),
                                                                   ("folds_t", "Số fold tốt hơn")]))
        with right:
            st.markdown("**Cắt bỏ giá cực trị khi huấn luyện**")
            with c.guarded("ảnh hưởng cắt cực trị"):
                x = data.table("week3_extremes_effect")
                x = x[x["extreme_q"].astype(str) != "none"].copy()
                x["label"] = x["model"].map(lambda m: t.MODEL_NAMES.get(m, m)) + " · bỏ trên " + x["extreme_q"].map(
                    lambda q: f"phân vị {t.num(float(q) * 100, 1)}%")
                x["text"] = x["rel_change_pct"].map(lambda v: t.pct(v, signed=True))
                x["ge_t"] = x["mae_ge_100k"].map(t.eur)
                c.chart(ch.diverging(x, label="label", value="rel_change_pct", text="text", x_title="Thay đổi MAE (%)",
                                     order=list(x["label"]), tips=[("label", "Mô hình · ngưỡng"), ("text", "Thay đổi MAE"),
                                                                   ("ge_t", "MAE xe ≥ 100k €")]))
        with c.guarded("nhận xét nhóm hiếm & ngoại lai"):
            g = data.table("week3_grouping_effect")
            strong = g[g["rare_min_count"].astype(str).isin(["50", "200"])]
            gain = g[(g["rel_change_pct"] < 0) & (g["folds_better"] >= 4)]
            x = data.table("week3_extremes_effect")
            x = x[x["extreme_q"].astype(str) != "none"]
            helped = x[(x["rel_change_pct"] < 0) & (x["folds_better_than_none"] >= 4)]
            parts = [f"Gộp mạnh (danh mục < 50 hoặc < 200 lần) làm MAE tăng ở {int((strong['rel_change_pct'] > 0).sum())}/{len(strong)} cấu hình."]
            if not gain.empty:
                parts.append("Thêm model_version chỉ cải thiện rõ (≥ 4/5 fold) ở: " + ", ".join(
                    f"{t.MODEL_NAMES.get(r.model, r.model)} · {t.ENCODERS.get(r.encoder, r.encoder)} · "
                    f"{'không gộp' if str(r.rare_min_count) == 'none' else 'gộp < ' + str(r.rare_min_count)} ({t.pct(r.rel_change_pct, signed=True)})"
                    for r in gain.itertuples()) + ".")
            parts.append("Cắt xe giá cực trị khỏi train làm MAE xe ≥ 100k € tăng ở hầu hết mô hình (mô hình đoán thấp xe đắt)"
                         + ("; chỉ " + ", ".join(f"{t.MODEL_NAMES.get(r.model, r.model)} (bỏ trên phân vị {t.num(float(r.extreme_q) * 100, 1)}%: "
                                                 f"{t.pct(r.rel_change_pct, signed=True)})" for r in helped.itertuples())
                            + " tốt hơn ở ≥ 4/5 fold." if not helped.empty else "."))
            c.insight(" ".join(parts))
    c.raw_data("Tinh chỉnh (Tuần 3)")


# ==================================================================== 5. Đánh giá test
ERR_GROUPS = {  # label -> (table, natural order?)
    "Khoảng giá": ("week3_test_errors_by_price_band", True), "Tuổi xe (năm)": ("week3_test_errors_by_age_band", True),
    "Hãng": ("week3_test_errors_by_brand", False), "Quốc gia": ("week3_test_errors_by_country", False),
    "Nhiên liệu": ("week3_test_errors_by_fuel_type", False),
}
ERR_METRICS = {"MAE (EUR)": "mae", "MedAPE (%)": "medape_pct", "Độ lệch (dự đoán − thật)": "bias"}


def test_page() -> None:
    when, n_test = "?", "?"
    with c.guarded("thông tin lần đánh giá test"):
        info = data.json_asset("week3_test_evaluation_done")
        when = datetime.fromisoformat(info["evaluated_at"]).strftime("%d/%m/%Y")
        n_test = t.num(info["n_test"])
    sel = data.test_selected()
    c.page_header("Đánh giá cuối trên tập test",
                  f"Tập test ({n_test} tin, giữ riêng từ đầu) được dùng <b>đúng một lần</b> ngày {when}, sau khi mô hình "
                  f"<b>{t.model_label(sel['name'])}</b> đã được chọn bằng CV. Trang này chỉ hiển thị kết quả đã lưu.", locked=True)
    c.kpis([{"label": "MAE", "value": t.eur(sel["mae"]),
             "delta": f"−{t.pct(-_change(sel['naive_mae'], sel['mae']))} so với cơ sở"},
            {"label": "MedAPE", "value": t.pct(sel["medape"]), "delta": "sai số % điển hình"},
            {"label": "R²", "value": t.num(sel["r2"], 3), "delta": "bị kéo xuống bởi vài nhãn lỗi"},
            {"label": "RMSE", "value": t.eur(sel["rmse"])}])
    tabs = st.tabs(["🏁 So sánh mô hình", "🔎 Sai số theo nhóm", "⚠️ Ảnh hưởng của nhãn lỗi", "📋 10 lỗi lớn nhất"])
    with tabs[0]:
        metric = st.segmented_control("Chỉ số", list(METRICS), default="MAE", required=True, key="test_metric")
        with c.guarded("so sánh mô hình trên test"):
            stem, lower, fmt, title = METRICS[metric]
            m = data.table("week3_test_metrics").copy()
            ci = data.table("week3_test_bootstrap_ci")
            ci = ci[(ci["kind"] == "metric") & (ci["metric"] == stem)].set_index("name")
            naive = m[m["name"] == "naive_median"]
            m = m[m["name"] != "naive_median"].copy()
            m["v"] = m[stem]
            m["lo"], m["hi"] = m["name"].map(ci["ci_low"]), m["name"].map(ci["ci_high"])
            ref_flag = m["is_reference"].astype(str).str.lower() == "true"
            m["label"] = np.where(ref_flag, m["name"].map(t.model_short) + " (tham chiếu)", m["name"].map(t.model_label))
            m["text"] = m["v"].map(fmt)
            m["ci_t"] = m["lo"].map(fmt) + " – " + m["hi"].map(fmt)
            m = _focus(m, m["is_selected"].astype(str).str.lower() == "true")
            ref = None
            if metric in ("MAE", "MedAPE") and not naive.empty:
                ref = (float(naive[stem].iloc[0]), f"Cơ sở trung vị: {fmt(float(naive[stem].iloc[0]))}")
            c.chart(ch.hbar(m, label="label", value="v", text="text", lo="lo", hi="hi", x_title=title, ref=ref,
                            x_format=".2f" if metric == "R²" else ",.0f",
                            order=list(m.sort_values("v", ascending=not lower)["label"]),
                            tips=[("label", "Mô hình"), ("text", metric), ("ci_t", "Khoảng tin cậy 95% (bootstrap)")]),
                    caption="Thanh màu = mô hình được chọn trước khi mở test. Vạch đen = khoảng tin cậy 95% (bootstrap 1.000 lần). "
                            "\"Tham chiếu\" = cấu hình tốt nhất CV trên tập con 20k.")
        with c.guarded("so sánh cặp"):
            pairs = data.table("week3_test_bootstrap_ci")
            pairs = pairs[pairs["kind"] == "paired_mae_diff"].copy()
            maes = data.table("week3_test_metrics").set_index("name")["mae"]
            ab = pairs["name"].str.split(" - ", expand=True)
            pairs["est"] = maes.reindex(ab[0]).values - maes.reindex(ab[1]).values
            pairs["left"], pairs["right"] = ab[0].map(t.model_short), ab[1].map(t.model_short)
            pairs["label"] = pairs["left"] + " − " + pairs["right"]
            pairs["state"] = np.where(pairs["ci_high"] < 0, "Vế trái tốt hơn (rõ ràng)",
                                      np.where(pairs["ci_low"] > 0, "Vế phải tốt hơn (rõ ràng)", "Chưa đủ bằng chứng"))
            pairs["text"] = pairs["est"].map(lambda v: ("+" if v > 0 else "") + t.eur(v))
            pairs["ci_t"] = pairs["ci_low"].map(t.eur) + " – " + pairs["ci_high"].map(t.eur)
            st.markdown("**Chênh lệch MAE theo cặp (khoảng tin cậy 95%)** — khoảng cắt qua 0 nghĩa là chưa đủ bằng chứng hai mô hình khác nhau.")
            c.chart(ch.ci_bars(pairs, label="label", est="est", lo="ci_low", hi="ci_high", state="state", text="text",
                               x_title="MAE vế trái − MAE vế phải (EUR)",
                               states={"Vế trái tốt hơn (rõ ràng)": t.BETTER, "Chưa đủ bằng chứng": t.NEUTRAL,
                                       "Vế phải tốt hơn (rõ ràng)": t.WORSE},
                               tips=[("label", "Cặp"), ("text", "Chênh lệch"), ("ci_t", "Khoảng tin cậy 95%"), ("state", "Kết luận")]))
            unclear = pairs[pairs["state"] == "Chưa đủ bằng chứng"]
            worse = pairs[pairs["state"] == "Vế phải tốt hơn (rõ ràng)"]
            msg = []
            if not unclear.empty:
                msg.append("Chưa đủ bằng chứng để nói khác nhau: "
                           + ", ".join(f"{r.left} và {r.right}" for r in unclear.itertuples()) + ".")
            if not worse.empty:
                msg.append("Nói thẳng: trên test, " + ", ".join(f"**{r.right}** tốt hơn {r.left} ({r.text})" for r in worse.itertuples())
                           + " — nhưng mô hình đã được chọn bằng CV từ trước nên **không được đổi** theo test "
                           "(đổi theo test là rò rỉ thông tin, làm kết quả test mất giá trị).")
            if msg:
                c.insight(" ".join(msg))
    with tabs[1]:
        left, right = st.columns(2)
        grp = left.segmented_control("Nhóm theo", list(ERR_GROUPS), default="Khoảng giá", required=True, key="test_group")
        met = right.segmented_control("Chỉ số", list(ERR_METRICS), default="MAE (EUR)", required=True, key="test_err_metric")
        with c.guarded("sai số theo nhóm"):
            name, ordered = ERR_GROUPS[grp]
            col = ERR_METRICS[met]
            e = data.table(name).copy()
            e["key"] = e["key"].astype(str)
            fmt = (lambda v: t.pct(v)) if col == "medape_pct" else t.eur
            e["text"] = e[col].map(fmt) if col != "bias" else e[col].map(lambda v: ("+" if v > 0 else "") + t.eur(v))
            e["n_t"], e["mae_t"], e["med_t"] = e["n"].map(t.num), e["mae"].map(t.eur), e["medape_pct"].map(t.pct)
            e["price_t"] = e["median_price"].map(t.eur)
            tips = [("key", grp), ("n_t", "Số tin test"), ("mae_t", "MAE"), ("med_t", "MedAPE"), ("price_t", "Giá trung vị")]
            order = list(e["key"]) if ordered else list(e.sort_values(col, ascending=False)["key"])
            if col == "bias":
                c.chart(ch.diverging(e, label="key", value=col, text="text", x_title="Độ lệch trung bình (EUR)", order=order,
                                     better_name="Dự đoán thấp hơn giá thật", worse_name="Dự đoán cao hơn giá thật", tips=tips))
            else:
                e["color"] = t.model_color(sel["name"])
                c.chart(ch.hbar(e, label="key", value=col, text="text", x_title=met + " ↓", order=order, tips=tips,
                                x_format=".0f" if col == "medape_pct" else ",.0f"))
            if grp == "Khoảng giá":
                c.insight("MAE (EUR) tăng theo giá xe — sai 5% của xe 200.000 € lớn hơn nhiều sai 5% của xe 10.000 €. Nhưng "
                          f"**sai số phần trăm lại cao nhất ở xe rẻ** (MedAPE {t.pct(e.loc[e['medape_pct'].idxmax(), 'medape_pct'])} ở nhóm "
                          f"{e.loc[e['medape_pct'].idxmax(), 'key']}) — có thể vì giá xe rẻ phụ thuộc nhiều vào tình trạng xe, thông tin không có trong dữ liệu.")
            else:
                w = e.loc[e[col].idxmax()] if col != "bias" else e.loc[e[col].abs().idxmax()]
                c.insight(f"Nhóm **{w['key']}** có {met.split(' (')[0]} lớn nhất ({w['text']}, {w['n_t']} tin test).")
    with tabs[2], c.guarded("độ nhạy với nhãn lỗi"):
        s = data.table("week3_test_sensitivity").copy()
        s["label"] = s["name"].map(t.model_label)
        s["text"] = "R² " + s["r2"].map(lambda v: t.num(v, 2)) + " → " + s["r2_without_flagged"].map(lambda v: t.num(v, 2))
        s["a_t"], s["b_t"] = s["rmse"].map(t.eur), s["rmse_without_flagged"].map(t.eur)
        c.chart(ch.dumbbell(s, label="label", a="rmse", b="rmse_without_flagged", a_name="RMSE trên toàn bộ test",
                            b_name="RMSE khi bỏ tin bị đánh dấu", x_title="RMSE (EUR) ↓", text="text", colors=(t.RED, t.BLUE),
                            tips=[("label", "Mô hình"), ("a_t", "RMSE đầy đủ"), ("b_t", "RMSE bỏ tin lỗi"), ("text", "R²")]))
        worst = data.table("week3_test_errors_by_worst").iloc[0]
        r = s[s["name"] == sel["name"]].iloc[0] if (s["name"] == sel["name"]).any() else s.iloc[0]
        c.insight(f"Chỉ **{int(r['n_flagged_excluded'])} tin** — {worst['brand']} {worst['model']} đời {int(worst['production_year'])} "
                  f"rao {t.eur(worst['price'])} (mô hình đoán {t.eur(worst['pred'])}), gần như chắc chắn là nhập sai — đủ làm RMSE "
                  f"của {t.model_label(r['name'])} tăng từ {t.eur(r['rmse_without_flagged'])} lên {t.eur(r['rmse'])} và R² giảm từ "
                  f"{t.num(r['r2_without_flagged'], 2)} xuống {t.num(r['r2'], 2)}. 5 lỗi lớn nhất chiếm "
                  f"{t.pct(r['share_sse_top5_errors_pct'], 0)} tổng bình phương sai số — vì vậy MAE/MedAPE là chỉ số chính.")
    with tabs[3], c.guarded("bảng lỗi lớn nhất"):
        w = data.table("week3_test_errors_by_worst").copy()
        view = pd.DataFrame({"Hãng": w["brand"], "Dòng xe": w["model"].fillna("–"),
                             "Năm": w["production_year"].map(lambda v: "–" if pd.isna(v) else str(int(v))),
                             "Số km": w["mileage_km"].map(t.num), "Quốc gia": w["country_code"],
                             "Giá rao": w["price"].map(t.eur), "Dự đoán": w["pred"].map(t.eur),
                             "Sai số": w["err"].map(lambda v: ("+" if v > 0 else "") + t.eur(v))})
        st.dataframe(view, hide_index=True, width="stretch")
        under, over = w[w["price"] > 3 * w["pred"]], w[w["pred"] > 3 * w["price"]]
        msg = [f"Trong {len(w)} lỗi lớn nhất: {len(under)} tin có giá rao cao gấp > 3 lần dự đoán và {len(over)} tin bị mô hình "
               "đoán cao gấp > 3 lần giá rao."]
        if not under.empty:
            r = under.iloc[0]
            msg.append(f"Ví dụ nhãn nghi lỗi: {r['brand']} {r['model']} rao {t.eur(r['price'])}.")
        if not over.empty:
            r = over.iloc[0]
            msg.append(f"Ví dụ mô hình sai: {r['brand']} {r['model'] if pd.notna(r['model']) else ''} đời "
                       f"{int(r['production_year'])} rao {t.eur(r['price'])} nhưng bị đoán {t.eur(r['pred'])}.")
        msg.append("Hầu hết là siêu xe hoặc giá bất thường — nhóm có rất ít ví dụ để học; vài lỗi cực lớn này chi phối RMSE, "
                   "trong khi MAE/MedAPE phản ánh chất lượng chung tốt hơn.")
        c.insight(" ".join(msg))
    c.raw_data("Đánh giá test")


# ==================================================================== 6. Cải tiến
CANDIDATES = {"none": "Không lọc", "week1_rule": "Luật tuần 1 (×20 trung vị, 999999)", "oof_x2": "Phần dư ×2",
              "oof_x3": "Phần dư ×3", "oof_x5": "Phần dư ×5"}
BANDS = ["<10k", "10-20k", "20-40k", "40-80k", "80-160k", ">=160k"]


def improvements() -> None:
    c.page_header("Cải tiến sau tuần 3",
                  "Hai cải tiến, <b>chỉ dùng train</b> (CV theo nhóm xe): (1) lọc tin có giá gần như chắc chắn sai khỏi dữ liệu "
                  "huấn luyện, (2) thêm <b>khoảng giá 90%</b> để biết dự đoán chắc chắn đến đâu. Kết quả test tuần 3 không đổi.")
    with c.guarded("các chỉ số cải tiến"):
        noise = data.table("label_noise_summary")
        full = noise[(noise["data"] == "full") & (noise["name"] == "hgb_best")].set_index("candidate")
        iv = data.table("intervals_coverage_summary")
        allb = iv[iv["true_band"] == "all"].set_index("method")
        c.kpis([{"label": "HGB · MAE không lọc", "value": t.eur(full.loc["none", "mae"])},
                {"label": "HGB · MAE sau lọc nhãn", "value": t.eur(full.loc["week1_rule", "mae"]),
                 "delta": t.pct(full.loc["week1_rule", "mae_change_pct"], 2, signed=True), "delta_color": "inverse"},
                {"label": "Độ phủ khoảng 90%", "value": t.pct(allb.loc["by_band", "coverage"] * 100), "delta": "mục tiêu 90%"},
                {"label": "Độ rộng khoảng (trung vị)", "value": t.eur(allb.loc["by_band", "median_width_eur"]),
                 "delta": f"±{t.pct(allb.loc['by_band', 'median_rel_width'] * 50, 0)} quanh giá dự đoán"}])
    tab1, tab2 = st.tabs(["🧹 Lọc nhãn lỗi", "📏 Khoảng giá 90%"])
    with tab1, c.guarded("kết quả lọc nhãn"):
        noise = data.table("label_noise_summary")
        combos, default = _combos(noise)
        choice = st.selectbox("Mô hình", combos, index=default, format_func=_combo_label, key="imp_noise_model")
        key = choice.split("|")
        d = noise[(noise["name"] == key[0]) & (noise["data"] == key[1]) & (noise["candidate"] != "none")].copy()
        d["label"] = d["candidate"].map(lambda x: CANDIDATES.get(x, x))
        d["text"] = d["mae_change_pct"].map(lambda v: t.pct(v, 2, signed=True))
        d["rm_t"] = d["n_removed_per_fold"].map(lambda v: t.num(v, 1))
        d["folds_t"] = d["folds_better_than_none"].fillna(0).astype(int).astype(str) + "/5"
        d["mae_t"] = d["mae"].map(t.eur)
        d["chosen"] = (d["mae_change_pct"] < 0) & (d["folds_better_than_none"].fillna(0) >= 4)
        best = d[d["chosen"]].sort_values("mae").head(1)
        c.chart(ch.diverging(d, label="label", value="mae_change_pct", text="text", x_title="Thay đổi MAE CV so với không lọc (%)",
                             order=[CANDIDATES[k] for k in CANDIDATES if k in set(d["candidate"])],
                             tips=[("label", "Luật lọc"), ("mae_t", "MAE"), ("text", "Thay đổi"), ("rm_t", "Số dòng bỏ / fold"),
                                   ("folds_t", "Số fold tốt hơn")]),
                caption="Dòng validation không bao giờ bị bỏ, nên MAE vẫn là ước lượng trung thực. "
                        "Quy tắc chọn: MAE thấp hơn **và** tốt hơn ở ít nhất 4/5 fold.")
        if best.empty:
            c.insight(f"Với {_combo_label(choice)}, không luật nào thoả quy tắc 4/5 fold → **giữ nguyên dữ liệu**. "
                      "Lọc mạnh tay (phần dư ×2, ×3) làm MAE tăng — có thể vì bỏ cả những xe hiếm nhưng giá thật.")
        else:
            b = best.iloc[0]
            c.insight(f"Với {_combo_label(choice)}, **{b['label']}** được chọn: MAE {t.pct(b['mae_change_pct'], 2, signed=True)}, "
                      f"tốt hơn ở {b['folds_t']} fold, chỉ bỏ khoảng {b['rm_t']} dòng mỗi fold. Lọc mạnh tay hơn (bỏ hàng trăm dòng) "
                      "lại làm mô hình kém đi — có thể vì bỏ cả những xe hiếm nhưng giá thật.")
    with tab2, c.guarded("độ phủ khoảng giá"):
        iv = data.table("intervals_coverage_summary")
        names = {"global": "Một khoảng chung cho mọi xe", "by_band": "Khoảng riêng theo dải giá (đang dùng)"}
        v = iv[iv["true_band"] != "all"].copy()
        v["method_t"] = v["method"].map(names)
        v["cov"] = v["coverage"] * 100
        v["cov_t"], v["n_t"], v["w_t"] = v["cov"].map(t.pct), v["n"].map(t.num), v["median_width_eur"].map(t.eur)
        order = [b for b in BANDS if b in set(v["true_band"])]
        c.chart(ch.coverage(v, label="true_band", value="cov", series="method_t", order=order, target=90,
                            y_title="Dải giá thật (EUR)",
                            colors={names["global"]: t.NEUTRAL, names["by_band"]: t.BLUE},
                            tips=[("method_t", "Cách tính"), ("true_band", "Dải giá thật"), ("cov_t", "Độ phủ"), ("w_t", "Độ rộng trung vị"),
                                  ("n_t", "Số tin")]),
                caption="Mỗi chấm = tỉ lệ tin đăng (theo CV trên train) có giá thật nằm trong khoảng dự đoán, theo dải giá thật.")
        g = v[(v["method"] == "global") & (v["true_band"] == "<10k")]
        b = v[(v["method"] == "by_band") & (v["true_band"] == "<10k")]
        if not g.empty and not b.empty:
            c.insight(f"Một khoảng chung đạt 90% *trung bình* nhưng chỉ phủ **{t.pct(g['cov'].iloc[0])}** xe dưới 10.000 € "
                      f"(xe rẻ có sai số % lớn). Tính khoảng riêng theo dải giá nâng con số này lên **{t.pct(b['cov'].iloc[0])}** "
                      "mà vẫn giữ độ phủ chung ≈ 90% — đây là cách trang Ước tính giá dùng.")
    c.raw_data("Cải tiến")
