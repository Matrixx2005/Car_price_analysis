"""One palette and one number format for the whole viewer.

Categorical slots are used in a fixed order and follow the ENTITY (a model family keeps its colour on every page),
never its rank. The five model colours pass the colour-blind checks of the data-viz validator on white
(worst adjacent CVD dE 11.8, normal-vision dE 20.5); the light slots are below 3:1 contrast, so every chart that
uses them also carries direct labels, tooltips and a table view.
"""
from __future__ import annotations

import math

# ---------------------------------------------------------------- colours
SURFACE = "#ffffff"
PAGE = "#f6f7f9"
INK = "#191919"            # primary text
INK_2 = "#666666"          # axis ticks, titles, legend
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MUTED = "#c4c9d1"          # de-emphasised marks (bars that are not the focus)
NEUTRAL = "#8c8c8c"        # naive baseline

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
RED = "#ec4647"
CATEGORICAL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, "#008a17", "#6a4ce2", RED]

# Model family -> colour (fixed everywhere).
MODEL_COLORS = {"hgb": BLUE, "rf": ORANGE, "svr": AQUA, "knn": YELLOW, "ridge": MAGENTA, "naive": NEUTRAL,
                "baseline": NEUTRAL}
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# Diverging: blue = better (error goes down), red = worse, grey midpoint.
BETTER, WORSE, MIDPOINT = BLUE, RED, "#efefef"

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'

MODEL_NAMES = {"hgb": "HGB", "rf": "Random Forest", "svr": "SVR", "knn": "KNN", "ridge": "Ridge",
               "naive": "Trung vị (cơ sở)", "baseline": "Trung vị (cơ sở)"}
VARIANTS = {"default": "mặc định", "tuned": "tinh chỉnh", "best": "tinh chỉnh", "cvbest": "tốt nhất CV",
            "median": ""}


def family(name: str) -> str:
    """'rf_tuned' -> 'rf', 'knn_default' -> 'knn', 'naive_median' -> 'naive'."""
    return str(name).split("_")[0].lower()


def model_color(name: str) -> str:
    return MODEL_COLORS.get(family(name), NEUTRAL)


def model_label(name: str) -> str:
    """Readable Vietnamese label: 'rf_tuned' -> 'Random Forest (tinh chỉnh)', 'svr_cvbest_20k' -> 'SVR (tốt nhất CV, 20k)'."""
    parts = str(name).split("_")
    base = MODEL_NAMES.get(parts[0].lower(), parts[0])
    if base == MODEL_NAMES["naive"] or len(parts) == 1:
        return base
    extra = [VARIANTS.get(p, p) for p in parts[1:]]
    extra = [e for e in extra if e]
    return f"{base} ({', '.join(extra)})" if extra else base


SHORT = {"hgb": "HGB", "rf": "RF", "svr": "SVR", "knn": "KNN", "ridge": "Ridge", "naive": "Trung vị", "baseline": "Trung vị"}


def model_short(name: str) -> str:
    """Compact label for dense rows: 'rf_tuned' -> 'RF tinh chỉnh', 'svr_cvbest_20k' -> 'SVR tốt nhất CV 20k'."""
    parts = str(name).split("_")
    extra = [VARIANTS.get(p, p) for p in parts[1:]]
    return " ".join([SHORT.get(parts[0].lower(), parts[0])] + [e for e in extra if e])


FEATURES = {
    "brand": "Hãng", "model": "Dòng xe", "model_version": "Phiên bản", "power_kw": "Công suất (kW)",
    "mileage_km": "Số km", "production_year": "Năm sản xuất", "vehicle_age": "Tuổi xe", "engine_cc": "Dung tích (cc)",
    "country_code": "Quốc gia", "body_type": "Kiểu dáng", "fuel_type": "Nhiên liệu", "nr_seats": "Số chỗ",
    "drive_train": "Dẫn động", "transmission": "Hộp số", "body_color": "Màu", "seller_type": "Người bán",
    "identity (brand+model[+version])": "Hãng + dòng xe (gộp)", "age (year+vehicle_age)": "Năm + tuổi xe (gộp)",
}
ENCODERS = {"onehot": "One-hot", "ordinal": "Ordinal", "target": "Target", "frequency": "Frequency"}
SCALERS = {"none": "Không chuẩn hoá", "standard": "Standard", "minmax": "MinMax", "robust": "Robust"}


# ---------------------------------------------------------------- numbers (Vietnamese: 1.234.567,8)
def _vi(text: str) -> str:
    return text.replace(",", "\0").replace(".", ",").replace("\0", ".")


def num(value, digits: int = 0) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return _vi(f"{value:,.{digits}f}")


def eur(value, digits: int = 0) -> str:
    return "–" if num(value) == "–" else f"{num(value, digits)} €"


def pct(value, digits: int = 1, signed: bool = False) -> str:
    """value is already in percent (7.39 -> '7,4%')."""
    if num(value) == "–":
        return "–"
    sign = "+" if signed and value > 0 else ""
    return f"{sign}{num(value, digits)}%"


def short_eur(value) -> str:
    """Tile-sized: 21590 -> '21,6k', 1.2e6 -> '1,2 tr' (no currency sign; the tile says EUR)."""
    if abs(value) >= 1e6:
        return f"{num(value / 1e6, 1)} tr"
    if abs(value) >= 1e3:
        return f"{num(value / 1e3, 1)}k"
    return num(value)


def compact_eur(value) -> str:
    """5804 -> '5,8 nghìn €', 1.2e6 -> '1,2 triệu €' (for short captions)."""
    if abs(value) >= 1e6:
        return f"{num(value / 1e6, 1)} triệu €"
    if abs(value) >= 1e4:
        return f"{num(value / 1e3, 1)} nghìn €"
    return eur(value)


# ---------------------------------------------------------------- Altair
LOCALE = {"number": {"decimal": ",", "thousands": ".", "grouping": [3], "currency": ["", " €"]}}


def configure(chart, height: int | None = None):
    """Apply the shared look to a top-level Altair chart (call once, last)."""
    if height is not None:
        chart = chart.properties(height=height)
    return (chart
            .configure(font=FONT, background=SURFACE, locale=LOCALE, padding={"left": 4, "right": 12, "top": 8, "bottom": 4})
            .configure_view(stroke=None)
            .configure_axis(labelColor=INK_2, titleColor=INK_2, labelFontSize=12, titleFontSize=12, titleFontWeight=500,
                            gridColor=GRID, domainColor=AXIS, tickColor=AXIS, labelLimit=220, titlePadding=10)
            .configure_legend(labelColor=INK_2, titleColor=INK_2, labelFontSize=12, titleFontSize=12, titleFontWeight=500,
                              orient="top", symbolSize=120, columnPadding=16, labelLimit=260)
            .configure_title(color=INK, fontSize=14, fontWeight=600, anchor="start", subtitleColor=INK_2,
                             subtitleFontSize=12, offset=12)
            .configure_header(labelColor=INK, labelFontSize=12, titleColor=INK_2)
            .configure_text(font=FONT))


CSS = f"""
<style>
.block-container {{padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px;}}
h1, h2, h3 {{letter-spacing: -0.01em;}}
[data-testid="stMetric"] {{background: {SURFACE};}}
[data-testid="stMetricLabel"] p {{color: {INK_2}; font-size: 0.86rem;}}
[data-testid="stMetricValue"] {{font-weight: 650;}}
.lead {{color: {INK_2}; font-size: 1.02rem; margin: -0.4rem 0 1.1rem 0; line-height: 1.55;}}
.step-no {{display: inline-block; min-width: 1.6rem; height: 1.6rem; line-height: 1.6rem; border-radius: 0.8rem;
          text-align: center; background: {BLUE}; color: #fff; font-weight: 600; font-size: 0.85rem; margin-right: 0.4rem;}}
.step-title {{font-weight: 600; color: {INK};}}
.step-text {{color: {INK_2}; font-size: 0.88rem; line-height: 1.45; margin: 0.35rem 0 0 0;}}
.lock-badge {{display: inline-block; padding: 0.1rem 0.55rem; border-radius: 0.8rem; background: #fdecec;
             color: #a3191a; font-size: 0.8rem; font-weight: 600; vertical-align: middle;}}
</style>
"""
