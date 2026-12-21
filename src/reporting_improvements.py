"""Write reports/improvements_report.md: label-noise cleaning (src.label_noise) and 90% price intervals (src.intervals).
Numbers come from the CSV/JSON results; interpretive claims are re-checked in verify_claims (Appendix A).
Everything here is TRAIN-only cross-validation: the week-3 test results are unchanged.

Run:  python -m src.reporting_improvements
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, intervals as iv, label_noise as ln
from src.reporting import md_table
from src.week3_extra_analysis import NAME_LABEL

R, T, F = config.REPORTS, config.TABLES, config.FIGURES
RULE_LABEL = {"none": "không lọc", "week1_rule": "luật tuần 1 (×20 trung vị, 999999)", "oof_x5": "phần dư ×5",
              "oof_x3": "phần dư ×3", "oof_x2": "phần dư ×2"}
DATA_LABEL = {"dev20k": "tập con 20k", "full": "toàn train"}


def _label(data: str, name: str) -> str:
    return f"{NAME_LABEL.get(name, name)} · {DATA_LABEL[data]}"


# ------------------------------------------------------------------ summary tables
def label_noise_summary(res: pd.DataFrame) -> pd.DataFrame:
    g = res.groupby(["data", "name", "candidate"], sort=False)
    out = g.agg(mae=("mae", "mean"), mae_unflagged=("mae_unflagged", "mean"), mae_ge_100k=("mae_ge_100k", "mean"),
                mae_lt_100k=("mae_lt_100k", "mean"), medape_pct=("medape_pct", "mean"), r2=("r2", "mean"),
                n_removed_per_fold=("n_removed", "mean")).reset_index()
    base = out[out["candidate"] == "none"].set_index(["data", "name"])
    key = list(zip(out["data"], out["name"]))
    for col in ("mae", "mae_ge_100k", "mae_lt_100k"):
        out[f"{col}_change_pct"] = (out[col].to_numpy() / base.loc[key, col].to_numpy() - 1) * 100
    wins = []
    for (d, n, c), grp in g:
        b = res[(res["data"] == d) & (res["name"] == n) & (res["candidate"] == "none")].set_index("fold")["mae"]
        wins.append(int((grp.set_index("fold")["mae"].reindex(b.index) < b).sum()) if c != "none" else np.nan)
    out["folds_better_than_none"] = wins
    return out


def coverage_summary(cov: pd.DataFrame) -> pd.DataFrame:
    g = cov.groupby(["method", "true_band"], sort=False)
    return pd.DataFrame({"n": g["n"].sum(), "coverage": g.apply(lambda x: (x["coverage"] * x["n"]).sum() / x["n"].sum(), include_groups=False),
                         "coverage_min_fold": g["coverage"].min(), "median_rel_width": g["median_rel_width"].mean(),
                         "median_width_eur": g["median_width_eur"].mean()}).reset_index()


# ------------------------------------------------------------------ figures
def fig_label_noise(res: pd.DataFrame) -> None:
    base = res[res["candidate"] == "none"].set_index(["data", "name", "fold"])["mae"]
    r = res[res["candidate"] != "none"].copy()
    r["chg"] = (r["mae"].to_numpy() / base.loc[list(zip(r["data"], r["name"], r["fold"]))].to_numpy() - 1) * 100
    rows = list(dict.fromkeys(zip(r["data"], r["name"])))
    cands = [c for c in ln.CANDIDATES if c != "none"]
    colors = dict(zip(cands, ["#7f7f7f", "#9bb7d4", "#3b6ea5", "#c0504d"]))
    fig, ax = plt.subplots(figsize=(11, 0.75 * len(rows) * 1.0 + 1.6))
    for i, (d, n) in enumerate(rows):
        for j, c in enumerate(cands):
            y = i + (j - 1.5) * 0.17
            v = r[(r["data"] == d) & (r["name"] == n) & (r["candidate"] == c)]["chg"]
            ax.plot([v.min(), v.max()], [y, y], color=colors[c], lw=1, alpha=0.6)
            ax.scatter(v, [y] * len(v), color=colors[c], s=10, alpha=0.6)
            ax.scatter([v.mean()], [y], color=colors[c], s=45, edgecolor="k", linewidth=0.5, zorder=3, label=RULE_LABEL[c] if i == 0 else None)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(rows)), [_label(d, n) for d, n in rows])
    ax.invert_yaxis()
    ax.set_xlabel("thay đổi MAE validation so với không lọc (%) — âm là tốt hơn; chấm nhỏ = từng fold, chấm lớn = trung bình")
    ax.set_title("Lọc nhãn nghi lỗi khỏi dòng huấn luyện: ảnh hưởng tới MAE (GroupKFold 5 fold, chỉ train)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "improvements_label_noise.png", dpi=130)
    plt.close(fig)


def fig_intervals(cs: pd.DataFrame) -> None:
    t = cs[cs["true_band"] != "all"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    x = np.arange(len(iv.BAND_LABELS))
    for k, (m, col, lab) in enumerate([("global", "#9bb7d4", "một khoảng chung"), ("by_band", "#c0504d", "theo phân khúc giá dự đoán")]):
        s = t[t["method"] == m].set_index("true_band").loc[iv.BAND_LABELS]
        ax[0].bar(x + (k - 0.5) * 0.38, s["coverage"] * 100, 0.38, color=col, label=lab)
        ax[1].bar(x + (k - 0.5) * 0.38, s["median_rel_width"] * 100, 0.38, color=col, label=lab)
    ax[0].axhline(90, color="k", lw=0.9, ls="--")
    ax[0].set_ylim(50, 100)
    ax[0].set_ylabel("% giá thật nằm trong khoảng")
    ax[0].set_title("Độ phủ của khoảng 90% theo khoảng giá thật (CV)")
    ax[1].set_ylabel("độ rộng trung vị, % giá dự đoán")
    ax[1].set_title("Độ rộng khoảng")
    for a in ax:
        a.set_xticks(x, iv.BAND_LABELS)
        a.set_xlabel("khoảng giá thật (EUR)")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "improvements_intervals.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ claims
def verify_claims(c: dict) -> list[tuple[str, str, bool]]:
    out = []

    def add(i, t, ok):
        out.append((i, t, bool(ok)))

    s = c["ln"].set_index(["data", "name", "candidate"])
    res = c["res"]
    none = res[(res["candidate"] == "none") & (res["data"] == "dev20k")].merge(c["diag"], on=["name", "fold"])
    add("I1", "Không lọc tái lập đúng MAE validation của chẩn đoán tuần 3 (sai khác < 1 EUR ở mọi mô hình và fold, tập con 20k)",
        len(none) == 25 and (none["mae"] - none["mae_valid"]).abs().max() < 1)
    oof = s[s.index.get_level_values(2).str.startswith("oof")]
    add("I2", "Lọc theo phần dư làm MAE trung bình tệ hơn không lọc ở đa số (mô hình × ngưỡng)", (oof["mae_change_pct"] > 0).mean() > 0.5)
    add("I3", "Khi lọc theo phần dư làm MAE tệ hơn, MAE của xe ≥ 100.000 EUR tăng theo ở ít nhất 80% trường hợp",
        ((oof["mae_change_pct"] > 0) <= (oof["mae_ge_100k_change_pct"] > 0)).mean() >= 0.8)
    rf = c["dec"]["dev20k/rf_tuned"]["chosen"]
    add("I4", "Mô hình được chọn ở tuần 3 (Random Forest tinh chỉnh) không được lợi từ luật lọc nào (quy tắc 4/5 fold giữ 'không lọc')", rf == "none")
    hf = c["dec"]["full/hgb_best"]
    add("I5", "Với boosting trên toàn train, luật tuần 1 được chấp nhận theo quy tắc 4/5 fold", hf["chosen"] == "week1_rule")
    add("I6", "Cùng luật tuần 1 cũng giúp boosting trên tập con 20k (kết luận nhất quán giữa hai cỡ dữ liệu)",
        s.loc[("dev20k", "hgb_best", "week1_rule"), "mae_change_pct"] < 0)
    cs = c["cs"].set_index(["method", "true_band"])
    add("I7", "Khoảng theo phân khúc giữ độ phủ chung trong 89–91% (CV, từng fold dùng hệ số học từ các fold khác)",
        0.89 <= cs.loc[("by_band", "all"), "coverage"] <= 0.91)
    add("I8", "Khoảng theo phân khúc đưa độ phủ của mọi khoảng giá thật về gần 90% hơn khoảng chung (sai lệch trung bình nhỏ hơn)",
        c["method"] == "by_band")
    add("I9", "Khoảng theo phân khúc hẹp hơn khoảng chung (độ rộng tương đối trung vị, mọi xe)",
        cs.loc[("by_band", "all"), "median_rel_width"] < cs.loc[("global", "all"), "median_rel_width"])
    add("I10", "Mọi khoảng giá thật đạt độ phủ ít nhất 85% với khoảng theo phân khúc",
        (cs.loc["by_band"].drop(index="all")["coverage"] >= 0.85).all())
    return out


# ------------------------------------------------------------------ report
def build_context() -> dict:
    res = pd.read_csv(ln.RESULTS)
    lns = label_noise_summary(res)
    lns.to_csv(T / "label_noise_summary.csv", index=False)
    cov = pd.read_csv(iv.COVERAGE)
    cs = coverage_summary(cov)
    cs.to_csv(T / "intervals_coverage_summary.csv", index=False)
    diag = pd.read_csv(T / "week3_diag_metrics.csv")
    diag = diag[diag["data"] == "dev20k"][["name", "fold", "mae_valid"]]
    meta = json.loads(iv.META_FILE.read_text(encoding="utf-8"))
    c = dict(res=res, ln=lns, cov=cov, cs=cs, diag=diag, meta=meta, method=iv.choose_method(cov),
             dec=json.loads(ln.DECISIONS.read_text(encoding="utf-8")), ex=pd.read_csv(ln.EXAMPLES))
    fig_label_noise(res)
    fig_intervals(cs)
    c["claims"] = verify_claims(c)
    return c


def section_label_noise(c) -> str:
    t = c["ln"].copy()
    t["mô hình"] = [_label(d, n) for d, n in zip(t["data"], t["name"])]
    t["luật"] = t["candidate"].map(RULE_LABEL)
    tab = t[["mô hình", "luật", "n_removed_per_fold", "mae", "mae_change_pct", "folds_better_than_none", "mae_ge_100k_change_pct", "mae_unflagged"]].rename(columns={
        "n_removed_per_fold": "dòng bỏ / fold", "mae": "MAE CV", "mae_change_pct": "Δ MAE %", "folds_better_than_none": "fold tốt hơn (/5)",
        "mae_ge_100k_change_pct": "Δ MAE xe ≥100k %", "mae_unflagged": "MAE (bỏ dòng validation lệch >×3)"})
    dec = pd.DataFrame([{"mô hình": _label(*k.split("/")), "luật được chọn": RULE_LABEL[v["chosen"]],
                         "MAE không lọc": v["baseline_mae"], "MAE sau quyết định": v["chosen_mae"]} for k, v in c["dec"].items()])
    ex = c["ex"].head(12)[["brand", "model", "model_version", "production_year", "mileage_km", "power_kw", "price", "predicted_price", "price_over_predicted"]]
    ex = ex.rename(columns={"brand": "hãng", "model": "dòng", "model_version": "phiên bản", "production_year": "năm", "mileage_km": "km",
                            "power_kw": "kW", "price": "giá rao", "predicted_price": "giá dự đoán (ngoài fold)", "price_over_predicted": "giá rao / dự đoán"})
    ex["phiên bản"] = ex["phiên bản"].fillna("").astype(str).str.slice(0, 40)
    return f"""## 1. Lọc nhãn nghi lỗi khỏi dữ liệu huấn luyện

**Câu hỏi.** Báo cáo tuần 3 cho thấy R² bị chi phối bởi vài nhãn giá sai. Nếu bỏ các tin có giá gần như chắc chắn sai **khỏi dòng huấn luyện**, mô hình có dự đoán tốt hơn không?

**Cách làm (chống rò rỉ).**
- Mọi luật chỉ học từ dòng train của từng fold (GroupKFold 5 fold theo nhóm xe; cùng tập con 20k và cùng các fold như tuần 3, cộng boosting trên toàn train).
- Dòng validation **không bao giờ bị bỏ**, nên MAE validation vẫn chứa nhãn lỗi và là ước lượng trung thực. Cột cuối của bảng kết quả bỏ các dòng validation lệch quá ×3 chỉ để tham khảo.
- Luật "phần dư ×k": mô hình boosting (log giá) dự đoán từng dòng train bằng GroupKFold **lồng bên trong** fold train (một chiếc xe không tự "làm chứng" cho tin đăng của chính nó); dòng có giá rao lệch quá k lần so với dự đoán bị bỏ.
- Quyết định giống tuần 3: luật chỉ thay "không lọc" nếu MAE trung bình thấp hơn **và** tốt hơn ở ít nhất 4/5 fold.
- Kiểm tra: "không lọc" tái lập đúng đến từng euro MAE của chẩn đoán tuần 3 (phát biểu I1).

![Lọc nhãn](figures/improvements_label_noise.png)

{md_table(tab)}

**Quyết định theo quy tắc 4/5 fold:**

{md_table(dec)}

**Những tin bị luật phần dư ×3 đánh dấu mạnh nhất (toàn train):**

{md_table(ex)}

**Nhận xét.**
1. Luật phần dư bắt được nhãn sai thật (tin "[TEST] NICHT ZU VERKAUFEN" giá 999.999, giá 123.456, Audi A7 420.000 EUR, giá 450 EUR cho xe 2024) **nhưng cũng bắt cả siêu xe có giá thật** (Bugatti Chiron, Aston Martin Zagato, Maybach Landaulet): mô hình không thể dự đoán được giá của chúng nên chúng trông như "lỗi". Bỏ chúng khỏi train làm mô hình kém hẳn ở xe đắt, nên MAE chung tăng ở hầu hết mô hình.
2. Luật tuần 1 (chỉ bắt giá gấp >20 lần trung vị cùng dòng xe và giá dạng 999999) bỏ rất ít dòng và an toàn hơn; nó được chấp nhận cho boosting trên toàn train nhưng **không** giúp boosting trên tập con 20k, nên bằng chứng còn yếu.
3. Mô hình đã chọn ở tuần 3 (Random Forest tinh chỉnh) giữ nguyên "không lọc": luật phần dư tốt hơn ở 4/5 fold nhưng tệ hơn rất nhiều ở một fold (xem biểu đồ), nên MAE trung bình tăng. Đây đúng là tình huống quy tắc "MAE trung bình thấp hơn **và** 4/5 fold" được thiết kế để chặn. **Kết quả test của tuần 3 không đổi.**
4. Bài học: với dữ liệu giá có đuôi dài, "lệch xa so với dự đoán" không đồng nghĩa với "sai". Muốn làm sạch tốt hơn cần đối chiếu nguồn ngoài (ví dụ giá niêm yết) hoặc kiểm tra thủ công danh sách trên, không chỉ dựa vào mô hình.
"""


def section_intervals(c) -> str:
    cs = c["cs"].copy()
    cs["cách"] = cs["method"].map({"global": "một khoảng chung", "by_band": "theo phân khúc giá dự đoán"})
    tab = cs[["cách", "true_band", "n", "coverage", "coverage_min_fold", "median_rel_width", "median_width_eur"]].rename(columns={
        "true_band": "khoảng giá thật", "coverage": "độ phủ", "coverage_min_fold": "độ phủ thấp nhất (fold)",
        "median_rel_width": "độ rộng / giá dự đoán", "median_width_eur": "độ rộng trung vị (EUR)"})
    m = c["meta"]
    cal = m["calibration"]
    band_rows = pd.DataFrame([{"phân khúc giá dự đoán": b, "cận dưới (× dự đoán)": np.exp(lo), "cận trên (× dự đoán)": np.exp(hi)}
                              for b, (lo, hi) in (cal["bands"] or {"chung": cal["global"]}).items()])
    return f"""## 2. Khoảng giá 90% (conformal prediction)

**Mục tiêu.** Thay vì một con số, đưa ra một khoảng giá mà khoảng 9/10 xe tương tự có giá nằm trong đó.

**Cách làm.** Dùng boosting (cấu hình tốt nhất tuần 3, log giá, luật lọc đã chọn ở mục 1: *{RULE_LABEL[m['cleaning']]}*):
- Lấy dự đoán ngoài fold trên toàn train (5 fold theo nhóm xe) và tính phần dư r = log(giá / dự đoán).
- Khoảng = [dự đoán × e^q5%, dự đoán × e^q95%], có hiệu chỉnh mẫu hữu hạn. Khoảng tỷ lệ với giá: xe đắt có khoảng rộng hơn tính theo EUR.
- Có hai cách: một cặp phân vị chung, hoặc một cặp cho mỗi phân khúc **giá dự đoán** (không dùng giá thật nên áp dụng được cho xe mới).
- **Kiểm tra trung thực:** độ phủ của fold k dùng phân vị học từ 4 fold còn lại.

![Khoảng giá](figures/improvements_intervals.png)

{md_table(tab)}

Cách được chọn: **{"theo phân khúc giá dự đoán" if c["method"] == "by_band" else "một khoảng chung"}** (đưa độ phủ của các khoảng giá thật về gần 90% hơn). Hệ số cuối cùng (học trên toàn bộ dự đoán ngoài fold):

{md_table(band_rows, floatfmt="{:,.3f}")}

**Nhận xét.** Khoảng chung đạt 90% tính gộp nhưng phân bố rất lệch: xe rẻ (< 10.000 EUR) bị phủ thiếu nghiêm trọng vì sai số tương đối của chúng lớn, còn xe tầm trung bị phủ thừa. Chia theo phân khúc sửa được điều này và còn làm khoảng hẹp hơn với đa số xe. Xe ≥ 160.000 EUR vẫn hơi thiếu (xe hiếm, ít mẫu).

**Giới hạn.** Độ phủ 90% là trung bình trên các tin đăng giống phân phối train (AutoScout24, 11/2025), không phải cam kết cho từng xe; nhãn lỗi trong dữ liệu kiểm tra làm độ phủ đo được hơi thấp hơn thực tế. Mô hình boosting **chưa được đánh giá trên tập test** (tập test đã dùng một lần ở tuần 3).
"""


def section_app(c) -> str:
    m = c["meta"]
    return f"""## 3. Trang "Ước tính giá" trong giao diện

Mô hình ở mục 2 được huấn luyện lại trên toàn bộ train ({m['n_train_used']:,} / {m['n_train']:,} dòng sau khi lọc) và lưu vào `models/price_model.joblib` (kèm `models/price_model_meta.json`: hệ số khoảng, danh sách lựa chọn cho giao diện, phiên bản scikit-learn {m['sklearn']}).

- Mở bằng `XEM_KET_QUA.cmd` hoặc `python -m streamlit run app.py`, chọn **Ước tính giá** ở thanh bên.
- Nhập thông tin xe → giá ước tính và khoảng 90%. Giao diện cảnh báo khi đầu vào nằm ngoài khoảng 1–99% của dữ liệu huấn luyện (ngoại suy).
- Trang này cần scikit-learn đúng phiên bản đã lưu mô hình; các trang xem kết quả vẫn chỉ đọc như trước.
- MAE CV của mô hình: {m['cv']['mae']:,.0f} EUR, MedAPE {m['cv']['medape_pct']:.1f}%, độ phủ khoảng {m['cv']['coverage'] * 100:.1f}%.
"""


def section_claims(claims) -> str:
    rows = pd.DataFrame([{"mã": i, "phát biểu": t, "kiểm tra với dữ liệu": "ĐÚNG" if ok else "KHÔNG ĐÚNG"} for i, t, ok in claims])
    return f"""## Phụ lục A. Tự kiểm chứng các phát biểu

Các phát biểu được máy tính kiểm tra lại với bảng số liệu mỗi lần sinh báo cáo. "KHÔNG ĐÚNG" là kết quả thật của thí nghiệm, không phải lỗi.

{md_table(rows)}
"""


def write():
    c = build_context()
    failed = [(i, t) for i, t, ok in c["claims"] if not ok]
    head = """# Cải tiến sau tuần 3: lọc nhãn lỗi và khoảng giá 90%

_Mọi số liệu tính từ `reports/tables/label_noise_*.csv`, `reports/tables/intervals_*.csv`, `reports/label_noise_decisions.json` và `models/price_model_meta.json`. Sinh lại bằng `python -m src.reporting_improvements`._

Toàn bộ phần này **chỉ dùng tập train** (cross-validation theo nhóm xe). Tập test đã được đánh giá đúng một lần ở tuần 3 và không được đọc lại; các kết quả test và cấu hình đóng băng của tuần 3 giữ nguyên.
""" + ("\n> **Lưu ý:** có phát biểu ở Phụ lục A không đúng với dữ liệu; đó là kết quả thật và được nêu trong báo cáo.\n" if failed else "")
    body = "\n".join([head, section_label_noise(c), section_intervals(c), section_app(c), section_claims(c["claims"])])
    (R / "improvements_report.md").write_text(body, encoding="utf-8")
    for i, t in failed:
        print(f"[CLAIM NOT TRUE] {i}: {t}")
    print("wrote", R / "improvements_report.md", "| claims:", len(c["claims"]), "| not true:", len(failed))
    return failed


if __name__ == "__main__":
    write()
