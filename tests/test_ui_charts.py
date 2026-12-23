"""Viewer theme and chart builders, without a Streamlit session (optional: needs altair from requirements-ui.txt)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("altair")
from ui import charts as ch
from ui import theme as t


# ---------------------------------------------------------------- Vietnamese number format
@pytest.mark.parametrize("value,expected", [(5804.04, "5.804 €"), (1_234_567, "1.234.567 €"), (0, "0 €"), (-6592.4, "-6.592 €")])
def test_eur_uses_dot_thousands(value, expected):
    assert t.eur(value) == expected


def test_decimals_percent_and_missing_values():
    assert t.num(0.8556, 3) == "0,856"
    assert t.pct(7.3926) == "7,4%" and t.pct(-1.298, 2, signed=True) == "-1,30%" and t.pct(3.5, signed=True) == "+3,5%"
    assert t.num(np.nan) == "–" and t.eur(None) == "–" and t.pct(float("nan")) == "–"
    assert t.short_eur(21590) == "21,6k" and t.short_eur(13_500_000) == "13,5 tr"
    assert t.compact_eur(13_500_000) == "13,5 triệu €"


@pytest.mark.parametrize("name,label,short,color", [
    ("rf_tuned", "Random Forest (tinh chỉnh)", "RF tinh chỉnh", t.ORANGE),
    ("hgb_best", "HGB (tinh chỉnh)", "HGB tinh chỉnh", t.BLUE),
    ("knn_default", "KNN (mặc định)", "KNN mặc định", t.YELLOW),
    ("svr_cvbest_20k", "SVR (tốt nhất CV, 20k)", "SVR tốt nhất CV 20k", t.AQUA),
    ("naive_median", "Trung vị (cơ sở)", "Trung vị", t.NEUTRAL),
    ("ridge", "Ridge", "Ridge", t.MAGENTA),
])
def test_model_names_and_fixed_colours(name, label, short, color):
    assert t.model_label(name) == label and t.model_short(name) == short and t.model_color(name) == color


def test_each_model_family_keeps_its_own_colour():
    colours = [t.MODEL_COLORS[k] for k in ("hgb", "rf", "svr", "knn", "ridge")]
    assert len(set(colours)) == 5 and t.NEUTRAL not in colours


# ---------------------------------------------------------------- chart builders produce valid Vega-Lite
def _spec(chart) -> dict:
    return chart.to_dict()                       # raises if the spec does not validate against the schema


def _layers(spec):
    return spec.get("layer", [spec])


def test_hbar_keeps_order_handles_missing_labels_and_uses_vietnamese_locale():
    df = pd.DataFrame({"k": ["DE", None, "IT"], "v": [3.0, 1.0, 2.0], "text": ["3", "1", "2"], "color": t.BLUE})
    spec = _spec(ch.hbar(df, label="k", value="v", text="text", x_title="x", order=["IT", "DE", None]))
    assert spec["config"]["locale"]["number"]["thousands"] == "."
    bar = _layers(spec)[0]
    assert bar["encoding"]["y"]["sort"] == ["IT", "DE", ch.NA]
    rows = [r for d in spec["datasets"].values() for r in d]
    assert {r["k"] for r in rows} == {"DE", "IT", ch.NA}
    assert bar["mark"]["size"] <= 24 and bar["mark"]["cornerRadiusEnd"] == 4


def test_hbar_reference_line_and_error_bars_widen_the_axis():
    df = pd.DataFrame({"k": ["a", "b"], "v": [10.0, 20.0], "lo": [8.0, 18.0], "hi": [12.0, 22.0], "text": ["10", "20"],
                       "color": t.BLUE})
    spec = _spec(ch.hbar(df, label="k", value="v", text="text", x_title="x", lo="lo", hi="hi", ref=(50.0, "mốc")))
    domain = _layers(spec)[0]["encoding"]["x"]["scale"]["domain"]
    assert domain[0] == 0 and domain[1] > 50


def test_diverging_legend_lists_only_directions_present():
    df = pd.DataFrame({"k": ["a", "b"], "v": [-2.0, -1.0], "text": ["-2", "-1"]})
    spec = _spec(ch.diverging(df, label="k", value="v", text="text", x_title="%"))
    color = _layers(spec)[0]["encoding"]["color"]
    assert color["scale"]["domain"] == ["Tốt hơn (sai số giảm)"] and color["scale"]["range"] == [t.BETTER]


def test_line_chart_has_one_merged_legend_with_dashes():
    df = pd.DataFrame({"x": [1, 2, 1, 2], "y": [3, 4, 5, 6], "lo": [2, 3, 4, 5], "hi": [4, 5, 6, 7], "s": list("AABB")})
    spec = _spec(ch.lines(df, x="x", y="y", series="s", x_title="x", y_title="y", colors={"A": t.BLUE, "B": t.ORANGE},
                          dashes={"B": [5, 4]}, lo="lo", hi="hi"))
    for layer in _layers(spec):                  # no layer may switch the shared legend off
        assert layer["encoding"]["color"].get("legend", {}) is not None
    line = [l for l in _layers(spec) if l["mark"]["type"] == "line"][0]
    assert line["encoding"]["strokeDash"]["scale"]["range"] == [[1, 0], [5, 4]]


@pytest.mark.parametrize("builder", [
    lambda: ch.vbar(pd.DataFrame({"g": ["a", "b"], "v": [1, 2], "text": ["1", "2"]}), label="g", value="v", text="text",
                    y_title="y", order=["a", "b"]),
    lambda: ch.percentile_strip({"p1": 1950, "p5": 6300, "p25": 21590, "p50": 34490, "p75": 65490, "p95": 154495,
                                 "p99": 252900}),
    lambda: ch.heatmap(pd.DataFrame({"x": ["a", "b"], "y": ["c", "c"], "v": [0.0, 5.0], "text": ["1", "2"]}), x="x", y="y",
                       value="v", text="text", color_title="%", x_order=["a", "b"], y_order=["c"]),
    lambda: ch.dumbbell(pd.DataFrame({"k": ["a", "b"], "a": [1.0, 2.0], "b": [3.0, 1.0], "text": ["x", "y"]}), label="k",
                        a="a", b="b", a_name="A", b_name="B", x_title="x", text="text"),
    lambda: ch.coverage(pd.DataFrame({"band": ["<10k", "<10k"], "cov": [58.5, 86.9], "m": ["A", "B"]}), label="band",
                        value="cov", series="m", order=["<10k"], colors={"A": t.NEUTRAL, "B": t.BLUE}, target=90),
    lambda: ch.ci_bars(pd.DataFrame({"k": ["a", "b"], "e": [-5.0, 2.0], "lo": [-7.0, -1.0], "hi": [-3.0, 5.0],
                                     "s": ["L", "N"], "text": ["-5", "+2"]}), label="k", est="e", lo="lo", hi="hi",
                       state="s", text="text", x_title="x", states={"L": t.BETTER, "N": t.NEUTRAL}),
    lambda: ch.price_interval(24_000, 20_000, 29_000, ref=(25_000, "Trung vị")),
    lambda: ch.price_interval(24_000, 20_000, 29_000),
])
def test_every_builder_returns_a_valid_spec(builder):
    spec = _spec(builder())
    assert spec["config"]["background"] == t.SURFACE


def test_price_interval_axis_contains_estimate_interval_and_reference():
    spec = _spec(ch.price_interval(24_000, 20_000, 29_000, ref=(40_000, "Trung vị")))
    lo, hi = [l for l in _layers(spec) if l["mark"]["type"] == "bar"][0]["encoding"]["x"]["scale"]["domain"]
    assert lo <= 20_000 and hi >= 40_000 and lo >= 0
