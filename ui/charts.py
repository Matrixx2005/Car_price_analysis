"""Chart builders: pure functions DataFrame -> configured Altair chart (no Streamlit, no file access).

Shared specs (see ui.theme): bars <= 20px with a 4px rounded data end, 2px lines, >= 8px markers with a white ring,
hairline grid, one axis per chart, labels and tooltips with Vietnamese number formatting (pre-formatted strings, so
the numbers read the same in the chart, the tooltip and the KPI tiles).
"""
from __future__ import annotations

from typing import Sequence

import altair as alt
import pandas as pd

from ui import theme as t

BAR = 18          # bar thickness (px)
ROW = 34          # px per bar row
Tip = Sequence[tuple[str, str]]
SIGNED = "datum.value > 0 ? '+' + datum.label : datum.label"   # '+20', '0', '−20' on a diverging axis          # (column, title) pairs; columns hold pre-formatted strings or plain numbers


def _tips(tips: Tip) -> list[alt.Tooltip]:
    return [alt.Tooltip(f"{c}:N", title=title) for c, title in tips]


def _height(n: int, extra: int = 30) -> int:
    return max(120, n * ROW + extra)


NA = "(không rõ)"


def _cats(df: pd.DataFrame, label: str, order: Sequence | None) -> tuple[pd.DataFrame, list[str] | None]:
    """Category labels as non-empty strings (a missing country code would otherwise break the sort list)."""
    df = df.copy()
    df[label] = df[label].map(lambda v: NA if pd.isna(v) or v == "" else str(v))
    if order is not None:
        order = [NA if pd.isna(v) or v == "" else str(v) for v in order]
    return df, order


# ---------------------------------------------------------------- horizontal bars (magnitude, one focus)
def hbar(df: pd.DataFrame, *, label: str, value: str, text: str, x_title: str, color: str = "color",
         tips: Tip = (), lo: str | None = None, hi: str | None = None, order: Sequence[str] | None = None,
         x_format: str = ",.0f", title: str | None = None, ref: tuple[float, str] | None = None):
    """One bar per row, colour pre-computed per row (focus colour vs muted); optional error bar [lo, hi]
    and a dashed reference line (value, name)."""
    df, order = _cats(df, label, order)
    order = list(order) if order is not None else list(df.sort_values(value)[label])
    end = df[hi] if hi else df[value]
    xmax = float(pd.concat([end, pd.Series([ref[0] if ref else 0])]).max()) * 1.22 or 1.0
    y = alt.Y(f"{label}:N", sort=order, title=None, axis=alt.Axis(labelFontSize=12, labelColor=t.INK, ticks=False,
                                                                     domain=False, labelPadding=8))
    x = alt.X(f"{value}:Q", title=x_title, scale=alt.Scale(domain=[0, xmax], nice=False),
              axis=alt.Axis(format=x_format, tickCount=5, grid=True))
    tooltip = _tips(tips) or [alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{text}:N", title=x_title)]
    base = alt.Chart(df)
    bars = base.mark_bar(size=BAR, cornerRadiusEnd=4).encode(y=y, x=x, color=alt.Color(f"{color}:N", scale=None),
                                                             tooltip=tooltip)
    layers = [bars]
    if lo and hi:
        layers.append(base.mark_rule(color=t.INK_2, strokeWidth=1.5).encode(y=y, x=f"{lo}:Q", x2=f"{hi}:Q",
                                                                          tooltip=tooltip))
    label_x = alt.X(f"{hi if hi else value}:Q")
    layers.append(base.mark_text(align="left", dx=6, fontSize=12, color=t.INK).encode(y=y, x=label_x, text=f"{text}:N",
                                                                                      tooltip=tooltip))
    if ref:
        layers.append(_ref_rule_x(*ref, len(df)))
    chart = alt.layer(*layers).properties(height=_height(len(df)))
    if title:
        chart = chart.properties(title=title)
    return t.configure(chart)


def _ref_rule_x(value: float, name: str, n_rows: int):
    ref = pd.DataFrame({"v": [value], "name": [name]})
    rule = alt.Chart(ref).mark_rule(color=t.INK_2, strokeDash=[6, 4], strokeWidth=1.5).encode(
        x="v:Q", tooltip=[alt.Tooltip("name:N", title="Mốc")])
    text = alt.Chart(ref).mark_text(align="left", dx=4, dy=-4, baseline="bottom", fontSize=11, color=t.INK_2).encode(
        x="v:Q", y=alt.value(0), text="name:N")
    return alt.layer(rule, text)


# ---------------------------------------------------------------- vertical columns (ordered categories)
def vbar(df: pd.DataFrame, *, label: str, value: str, text: str, y_title: str, order: Sequence[str],
         color: str = t.BLUE, tips: Tip = (), x_title: str | None = None, y_format: str = ",.0f", height: int = 300):
    """Columns in a natural order (year groups, mileage groups), single series = single colour, value on the cap."""
    df, order = _cats(df, label, order)
    ymax = float(df[value].max()) * 1.15 or 1.0
    x = alt.X(f"{label}:N", sort=list(order), title=x_title, axis=alt.Axis(labelAngle=0, labelColor=t.INK, ticks=False))
    y = alt.Y(f"{value}:Q", title=y_title, scale=alt.Scale(domain=[0, ymax], nice=False),
              axis=alt.Axis(format=y_format, tickCount=5))
    tooltip = _tips(tips) or [alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{text}:N", title=y_title)]
    base = alt.Chart(df)
    bars = base.mark_bar(size=28, cornerRadiusEnd=4, color=color).encode(x=x, y=y, tooltip=tooltip)
    labels = base.mark_text(dy=-7, fontSize=12, color=t.INK).encode(x=x, y=y, text=f"{text}:N", tooltip=tooltip)
    return t.configure(alt.layer(bars, labels).properties(height=height))


# ---------------------------------------------------------------- price percentiles on a log axis
def percentile_strip(stats: dict[str, float]):
    """Distribution summary from saved percentiles: whisker p5–p95, box p25–p75, dot at the median (log scale)."""
    rows = pd.DataFrame([{"y": "Giá", "p1": stats["p1"], "p5": stats["p5"], "p25": stats["p25"], "p50": stats["p50"],
                          "p75": stats["p75"], "p95": stats["p95"], "p99": stats["p99"]}])
    scale = alt.Scale(type="log", domain=[1000, 400000], nice=False)
    x_axis = alt.Axis(values=[1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000], format=",.0f", grid=True,
                      title="Giá rao bán (EUR, thang log)")
    base = alt.Chart(rows).encode(y=alt.Y("y:N", title=None, axis=None))
    whisk_outer = base.mark_rule(color=t.MUTED, strokeWidth=2).encode(x=alt.X("p1:Q", scale=scale, axis=x_axis), x2="p99:Q")
    whisk = base.mark_rule(color=t.INK_2, strokeWidth=2).encode(x=alt.X("p5:Q", scale=scale), x2="p95:Q")
    box = base.mark_bar(size=26, color="#b6d5f8", cornerRadius=4).encode(x=alt.X("p25:Q", scale=scale), x2="p75:Q")
    med = base.mark_point(filled=True, size=220, color=t.BLUE, stroke=t.SURFACE, strokeWidth=2, opacity=1).encode(
        x=alt.X("p50:Q", scale=scale))
    marks = pd.DataFrame([
        {"name": "1%", "v": stats["p1"]}, {"name": "5%", "v": stats["p5"]}, {"name": "25%", "v": stats["p25"]},
        {"name": "Trung vị", "v": stats["p50"]}, {"name": "75%", "v": stats["p75"]}, {"name": "95%", "v": stats["p95"]},
        {"name": "99%", "v": stats["p99"]}])
    marks["text"] = marks["v"].map(t.eur)
    marks["y"] = "Giá"
    marks["row"] = [1, 0, 1, 0, 1, 0, 1]          # alternate above/below so neighbouring labels never collide
    tip = [alt.Tooltip("name:N", title="Phân vị"), alt.Tooltip("text:N", title="Giá")]
    hit = alt.Chart(marks).mark_tick(thickness=2, size=30, color=t.INK_2, opacity=0.0).encode(
        x=alt.X("v:Q", scale=scale), y=alt.Y("y:N", axis=None), tooltip=tip)
    above = alt.Chart(marks[marks["row"] == 1]).mark_text(dy=-26, fontSize=11, color=t.INK).encode(
        x=alt.X("v:Q", scale=scale), y=alt.Y("y:N", axis=None), text=alt.Text("label:N"), tooltip=tip
    ).transform_calculate(label="datum.name + ': ' + datum.text")
    below = alt.Chart(marks[marks["row"] == 0]).mark_text(dy=28, fontSize=11, color=t.INK).encode(
        x=alt.X("v:Q", scale=scale), y=alt.Y("y:N", axis=None), text=alt.Text("label:N"), tooltip=tip
    ).transform_calculate(label="datum.name + ': ' + datum.text")
    return t.configure(alt.layer(whisk_outer, whisk, box, med, hit, above, below).properties(height=150))


# ---------------------------------------------------------------- heatmap (sequential, labelled cells)
def heatmap(df: pd.DataFrame, *, x: str, y: str, value: str, text: str, color_title: str, x_order: Sequence[str],
            y_order: Sequence[str], tips: Tip = (), x_title: str | None = None):
    """Cells coloured by `value` (one blue ramp, light = small), each cell labelled with `text`."""
    vmax = max(float(df[value].max()), 1e-9)
    scale = alt.Scale(domain=[0, vmax], range=[t.SEQUENTIAL[0], t.SEQUENTIAL[-1]])
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:N", sort=list(x_order), title=x_title, axis=alt.Axis(labelAngle=0, orient="top", ticks=False,
                                                                          domain=False, labelColor=t.INK)),
        y=alt.Y(f"{y}:N", sort=list(y_order), title=None, axis=alt.Axis(ticks=False, domain=False, labelColor=t.INK)))
    tooltip = _tips(tips)
    rect = base.mark_rect(cornerRadius=4, stroke=t.SURFACE, strokeWidth=2).encode(
        color=alt.Color(f"{value}:Q", scale=scale, title=color_title,
                        legend=alt.Legend(orient="bottom", gradientLength=240, format=".0f")), tooltip=tooltip)
    label = base.mark_text(fontSize=12).encode(
        text=f"{text}:N", tooltip=tooltip,
        color=alt.condition(f"datum['{value}'] > {vmax * 0.55}", alt.value("#ffffff"), alt.value(t.INK)))
    return t.configure(alt.layer(rect, label).properties(height=len(y_order) * 52 + 40))


# ---------------------------------------------------------------- diverging bars (better / worse)
def diverging(df: pd.DataFrame, *, label: str, value: str, text: str, x_title: str, order: Sequence[str] | None = None,
              tips: Tip = (), better_name: str = "Tốt hơn (sai số giảm)", worse_name: str = "Kém hơn (sai số tăng)",
              lower_is_better: bool = True):
    df, order = _cats(df, label, order)
    good = df[value] < 0 if lower_is_better else df[value] > 0
    df["direction"] = [better_name if g else worse_name for g in good]
    df.loc[df[value] == 0, "direction"] = "Không đổi"
    names = [n for n in (better_name, worse_name, "Không đổi") if n in set(df["direction"])]
    palette = {better_name: t.BETTER, worse_name: t.WORSE, "Không đổi": t.MUTED}
    order = list(order) if order is not None else list(df.sort_values(value)[label])
    m = float(df[value].abs().max()) * 1.35 or 1.0
    y = alt.Y(f"{label}:N", sort=order, title=None, axis=alt.Axis(ticks=False, domain=False, labelColor=t.INK,
                                                                  labelPadding=8))
    x = alt.X(f"{value}:Q", title=x_title, scale=alt.Scale(domain=[-m, m], nice=False),
              axis=alt.Axis(format=",.0f", tickCount=7, labelExpr=SIGNED))
    color = alt.Color("direction:N", title=None, scale=alt.Scale(domain=names, range=[palette[n] for n in names]))
    tooltip = _tips(tips) or [alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{text}:N", title=x_title)]
    base = alt.Chart(df)
    bars = base.mark_bar(size=BAR - 4, cornerRadiusEnd=4).encode(y=y, x=x, color=color, tooltip=tooltip)
    pos = base.transform_filter(f"datum['{value}'] >= 0").mark_text(align="left", dx=5, fontSize=11, color=t.INK).encode(
        y=y, x=x, text=f"{text}:N", tooltip=tooltip)
    neg = base.transform_filter(f"datum['{value}'] < 0").mark_text(align="right", dx=-5, fontSize=11, color=t.INK).encode(
        y=y, x=x, text=f"{text}:N", tooltip=tooltip)
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=t.AXIS, strokeWidth=1.5).encode(x="z:Q")
    return t.configure(alt.layer(bars, zero, pos, neg).properties(height=_height(len(df), 50)))


# ---------------------------------------------------------------- dumbbell (before -> after on one axis)
def dumbbell(df: pd.DataFrame, *, label: str, a: str, b: str, a_name: str, b_name: str, x_title: str,
             text: str | None = None, order: Sequence[str] | None = None, tips: Tip = (),
             colors: tuple[str, str] = (t.NEUTRAL, t.BLUE), x_format: str = ",.0f", log: bool = False):
    """Two values per row joined by a line; `text` (e.g. the change) is printed right of the row."""
    df, order = _cats(df, label, order)
    order = list(order) if order is not None else list(df.sort_values(b)[label])
    long = df.melt(id_vars=[c for c in df.columns if c not in (a, b)], value_vars=[a, b], var_name="which", value_name="v")
    long["which"] = long["which"].map({a: a_name, b: b_name})
    hi = float(df[[a, b]].max().max())
    scale = (alt.Scale(type="log", nice=False, domain=[float(df[[a, b]].min().min()) * 0.8, hi * 2.2]) if log
             else alt.Scale(domain=[0, hi * 1.3], nice=False))
    y = alt.Y(f"{label}:N", sort=order, title=None, axis=alt.Axis(ticks=False, domain=False, labelColor=t.INK,
                                                                  labelPadding=8))
    tooltip = _tips(tips)
    line = alt.Chart(df).mark_rule(color=t.AXIS, strokeWidth=3).encode(
        y=y, x=alt.X(f"{a}:Q", scale=scale, title=x_title, axis=alt.Axis(format=x_format, tickCount=6)), x2=f"{b}:Q",
        tooltip=tooltip or alt.Undefined)
    dots = alt.Chart(long).mark_point(filled=True, size=130, opacity=1, stroke=t.SURFACE, strokeWidth=2).encode(
        y=y, x=alt.X("v:Q", scale=scale),
        color=alt.Color("which:N", title=None, scale=alt.Scale(domain=[a_name, b_name], range=list(colors))),
        tooltip=tooltip or [alt.Tooltip(f"{label}:N"), alt.Tooltip("which:N", title="Giá trị"),
                            alt.Tooltip("v:Q", title=x_title, format=x_format)])
    layers = [line, dots]
    if text:
        df["_end"] = df[[a, b]].max(axis=1)
        layers.append(alt.Chart(df).mark_text(align="left", dx=10, fontSize=11, color=t.INK).encode(
            y=y, x=alt.X("_end:Q", scale=scale), text=f"{text}:N", tooltip=tooltip or alt.Undefined))
    return t.configure(alt.layer(*layers).properties(height=_height(len(df), 50)))


# ---------------------------------------------------------------- lines (change over an ordered x)
def lines(df: pd.DataFrame, *, x: str, y: str, series: str, x_title: str, y_title: str, colors: dict[str, str],
          dashes: dict[str, list[int]] | None = None, lo: str | None = None, hi: str | None = None, tips: Tip = (),
          x_format: str = ",.0f", y_format: str = ",.0f", height: int = 340, y_zero: bool = False):
    domain = list(colors)
    cscale = alt.Scale(domain=domain, range=[colors[k] for k in domain])
    # Legend symbols drawn as solid 2px strokes (the faint band layer would otherwise set the symbol look).
    color = alt.Color(f"{series}:N", title=None, scale=cscale,
                      legend=alt.Legend(symbolType="stroke", symbolStrokeWidth=2.5, symbolOpacity=1, symbolSize=320))
    xs = alt.X(f"{x}:Q", title=x_title, axis=alt.Axis(format=x_format, tickCount=6, grid=False))
    ys = alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(zero=y_zero), axis=alt.Axis(format=y_format, tickCount=6))
    tooltip = _tips(tips)
    base = alt.Chart(df)
    enc = {"x": xs, "y": ys, "color": color}
    if dashes:
        # Same field + same title as colour -> Vega-Lite merges both into ONE legend that shows colour and dash.
        enc["strokeDash"] = alt.StrokeDash(f"{series}:N", title=None, legend=alt.Legend(
            symbolType="stroke", symbolStrokeWidth=2.5, symbolOpacity=1, symbolSize=320), scale=alt.Scale(
            domain=domain, range=[dashes.get(k, [1, 0]) for k in domain]))
    layers = []
    if lo and hi:
        layers.append(base.mark_area(opacity=0.12).encode(x=xs, y=f"{lo}:Q", y2=f"{hi}:Q",
                                                          color=color))
    layers.append(base.mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round").encode(**enc))
    layers.append(base.mark_point(filled=True, size=70, opacity=1, stroke=t.SURFACE, strokeWidth=2).encode(
        x=xs, y=ys, color=color, tooltip=tooltip or alt.Undefined))
    return t.configure(alt.layer(*layers).properties(height=height))


# ---------------------------------------------------------------- interval coverage (dot plot + target line)
def coverage(df: pd.DataFrame, *, label: str, value: str, series: str, order: Sequence[str], colors: dict[str, str],
             target: float, tips: Tip = (), x_title: str = "Tỉ lệ giá thật nằm trong khoảng (%)",
             y_title: str | None = None):
    df, order = _cats(df, label, order)
    lo = min(float(df[value].min()) - 5, target - 10)
    domain = list(colors)
    y = alt.Y(f"{label}:N", sort=list(order), title=y_title, axis=alt.Axis(ticks=False, domain=False, labelColor=t.INK,
                                                                           labelPadding=8))
    xscale = alt.Scale(domain=[lo, 100], nice=False, zero=False)
    x = alt.X(f"{value}:Q", title=x_title, scale=xscale, axis=alt.Axis(tickCount=6))
    dots = alt.Chart(df).mark_point(filled=True, size=150, opacity=1, stroke=t.SURFACE, strokeWidth=2).encode(
        y=y, x=x, color=alt.Color(f"{series}:N", title=None,
                                  scale=alt.Scale(domain=domain, range=[colors[k] for k in domain])),
        yOffset=alt.YOffset(f"{series}:N", scale=alt.Scale(domain=domain, paddingOuter=0.6)),
        tooltip=_tips(tips) or alt.Undefined)
    ref = pd.DataFrame({"v": [target], "name": [f"Mục tiêu {t.num(target)}%"]})
    rule = alt.Chart(ref).mark_rule(color=t.INK_2, strokeDash=[6, 4], strokeWidth=1.5).encode(x=alt.X("v:Q", scale=xscale))
    note = alt.Chart(ref).mark_text(align="left", dx=5, baseline="top", fontSize=11, color=t.INK_2).encode(
        x=alt.X("v:Q", scale=xscale), y=alt.value(2), text="name:N")
    return t.configure(alt.layer(rule, dots, note).properties(height=len(order) * 44 + 40))


# ---------------------------------------------------------------- confidence intervals of a difference (zero = no difference)
def ci_bars(df: pd.DataFrame, *, label: str, est: str, lo: str, hi: str, state: str, text: str, x_title: str,
            states: dict[str, str], tips: Tip = ()):
    """Point estimate + 95% interval per row, coloured by the conclusion (interval left of 0 / across 0 / right of 0)."""
    df, _ = _cats(df, label, None)
    m = float(max(df[lo].abs().max(), df[hi].abs().max())) * 1.3 or 1.0
    order = list(df.sort_values(est)[label])
    y = alt.Y(f"{label}:N", sort=order, title=None, axis=alt.Axis(ticks=False, domain=False, labelColor=t.INK,
                                                                  labelPadding=8))
    x = alt.X(f"{lo}:Q", title=x_title, scale=alt.Scale(domain=[-m, m], nice=False),
              axis=alt.Axis(format=",.0f", tickCount=7, labelExpr=SIGNED))
    domain = list(states)
    color = alt.Color(f"{state}:N", title=None, scale=alt.Scale(domain=domain, range=[states[k] for k in domain]))
    tooltip = _tips(tips) or alt.Undefined
    base = alt.Chart(df)
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=t.INK_2, strokeDash=[6, 4], strokeWidth=1.5).encode(x="z:Q")
    rule = base.mark_rule(strokeWidth=3, strokeCap="round").encode(y=y, x=x, x2=f"{hi}:Q", color=color, tooltip=tooltip)
    dot = base.mark_point(filled=True, size=130, opacity=1, stroke=t.SURFACE, strokeWidth=2).encode(
        y=y, x=alt.X(f"{est}:Q"), color=color, tooltip=tooltip)
    # Label outside the interval, on the side away from zero, so it never sits on the zero line.
    right = base.transform_filter(f"datum['{hi}'] >= 0").mark_text(align="left", dx=8, fontSize=11, color=t.INK).encode(
        y=y, x=alt.X(f"{hi}:Q"), text=f"{text}:N", tooltip=tooltip)
    left = base.transform_filter(f"datum['{hi}'] < 0").mark_text(align="right", dx=-8, fontSize=11, color=t.INK).encode(
        y=y, x=alt.X(f"{lo}:Q"), text=f"{text}:N", tooltip=tooltip)
    return t.configure(alt.layer(zero, rule, dot, right, left).properties(height=_height(len(df), 50)))


# ---------------------------------------------------------------- one estimate with its 90 % interval
def price_interval(price: float, low: float, high: float, ref: tuple[float, str] | None = None):
    """Band [low, high] with the estimate as a dot; optional dashed reference (e.g. the brand's median)."""
    pts = [low, high, price] + ([ref[0]] if ref else [])
    span = max(pts) - min(pts)
    domain = [max(0.0, min(pts) - span * 0.12), max(pts) + span * 0.12]
    scale = alt.Scale(domain=domain, nice=False)
    d = pd.DataFrame({"y": ["x"], "low": [low], "high": [high], "price": [price], "low_t": [t.eur(low)],
                      "high_t": [t.eur(high)], "price_t": [t.eur(price)]})
    tip = [alt.Tooltip("price_t:N", title="Giá ước tính"), alt.Tooltip("low_t:N", title="Cận dưới (90%)"),
           alt.Tooltip("high_t:N", title="Cận trên (90%)")]
    y = alt.Y("y:N", axis=None)
    axis = alt.Axis(format=",.0f", tickCount=6, title="EUR", grid=False)
    band = alt.Chart(d).mark_bar(size=22, cornerRadius=11, color="#b6d5f8").encode(
        x=alt.X("low:Q", scale=scale, axis=axis), x2="high:Q", y=y, tooltip=tip)
    dot = alt.Chart(d).mark_point(filled=True, size=420, color=t.BLUE, stroke=t.SURFACE, strokeWidth=3, opacity=1).encode(
        x=alt.X("price:Q", scale=scale), y=y, tooltip=tip)
    lo_t = alt.Chart(d).mark_text(dy=26, fontSize=12, color=t.INK_2).encode(x=alt.X("low:Q", scale=scale), y=y,
                                                                            text="low_t:N")
    hi_t = alt.Chart(d).mark_text(dy=26, fontSize=12, color=t.INK_2).encode(x=alt.X("high:Q", scale=scale), y=y,
                                                                            text="high_t:N")
    pr_t = alt.Chart(d).mark_text(dy=-26, fontSize=14, fontWeight=600, color=t.INK).encode(
        x=alt.X("price:Q", scale=scale), y=y, text="price_t:N")
    layers = [band, dot, lo_t, hi_t, pr_t]
    if ref:
        r = pd.DataFrame({"v": [ref[0]], "name": [ref[1]], "y": ["x"]})
        layers.insert(0, alt.Chart(r).mark_rule(color=t.INK_2, strokeDash=[6, 4], strokeWidth=1.5).encode(
            x=alt.X("v:Q", scale=scale), tooltip=[alt.Tooltip("name:N", title="Mốc so sánh")]))
    return t.configure(alt.layer(*layers).properties(height=130))
