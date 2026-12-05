from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dms_analysis import style
from dms_analysis.temperatures.views import load_range
from dms_analysis.temperatures.windows import KERNELS, REFERENCE, PeriodSeries, local_moments, plain, slope

PAIRS = [(KERNELS[index], KERNELS[index + 1]) for index in range(0, len(KERNELS), 2)]
PLAIN_COLOR = style.TEXT
GAUSS_COLOR = style.RED
MARGIN = pd.Timedelta(minutes=5)
STEP_C = 0.0625
WOBBLE = "wahania w nocy [°C/min]"
ROUGHNESS = "ząbkowanie w nocy [°C/min]"
PEAK = "zachowany szczyt"
FEATURE_NAMES = {"spread": "rozrzutu", "mean": "średniej temperatur"}
PLOT_STEP_S = 5


def step_figure() -> go.Figure:
    seconds = np.arange(-150, 151)
    values = np.where(seconds >= 0, STEP_C, 0.0)

    figure = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=["temperatura: jeden schodek czujnika o 0,0625 °C w chwili 0",
                        "pochodna: prosta 30 s i gauss σ 7 s", "pochodna: prosta 60 s i gauss σ 14 s"],
    )
    figure.update_layout(height=720, hovermode="x unified")
    figure.add_trace(go.Scatter(x=seconds, y=values, name="temperatura", line={"color": style.BLUE, "shape": "hv"}), row=1, col=1)
    for row, (straight, bell) in enumerate(PAIRS[:2], start=2):
        for kernel, color in ((straight, PLAIN_COLOR), (bell, GAUSS_COLOR)):
            figure.add_trace(
                go.Scatter(x=seconds, y=slope(values, kernel), name=kernel.name, line={"color": color, "width": 1.6}),
                row=row, col=1,
            )
        figure.update_yaxes(title_text="°C/min", matches="y2", row=row, col=1)
    figure.update_yaxes(title_text="°C", row=1, col=1)
    figure.update_xaxes(title_text="sekundy względem schodka", row=3, col=1)
    return figure


def fragment_figure(full_id: str, sensor: int, start: str, end: str) -> go.Figure:
    begin, finish = pd.Timestamp(start), pd.Timestamp(end)
    frame = load_range(full_id, str(begin - MARGIN), str(finish + MARGIN))
    values = frame[f"t{sensor}"].to_numpy()
    shown = (frame["local"] >= begin) & (frame["local"] < finish)
    part = frame[shown]

    titles = [f"{full_id}, czujnik {sensor} — temperatura", *(f"{straight.name} i {bell.name}" for straight, bell in PAIRS)]
    figure = make_subplots(rows=len(PAIRS) + 1, cols=1, shared_xaxes=True, vertical_spacing=0.05, subplot_titles=titles)
    figure.update_layout(height=260 + 210 * len(PAIRS), hovermode="x unified")
    figure.add_trace(_line(part, part[f"t{sensor}"], "temperatura", style.BLUE, "°C", legend=True), row=1, col=1)
    figure.update_yaxes(title_text="°C", row=1, col=1)

    for row, (straight, bell) in enumerate(PAIRS, start=2):
        figure.add_trace(_line(part, slope(values, straight)[shown], "prosta", PLAIN_COLOR, "°C/min", row == 2), row=row, col=1)
        figure.add_trace(_line(part, slope(values, bell)[shown], "gauss", GAUSS_COLOR, "°C/min", row == 2), row=row, col=1)
        figure.update_yaxes(title_text="°C/min", matches="y2", row=row, col=1)
    figure.update_xaxes(title_text="czas lokalny", row=len(PAIRS) + 1, col=1)
    return figure


def _line(frame: pd.DataFrame, values: object, name: str, color: str, unit: str, legend: bool) -> go.Scatter:
    return go.Scatter(
        x=frame["local"], y=values, name=name, legendgroup=name, showlegend=legend,
        line={"color": color, "width": 1.3}, customdata=frame["utc"], hovertemplate=f"%{{y:.3f}} {unit} (%{{customdata}})",
    )


def summary_table(nights: pd.DataFrame, episodes: pd.DataFrame) -> pd.DataFrame:
    names = [kernel.name for kernel in KERNELS]
    night = nights.groupby("kernel")[["noise", "jump_p99"]].median().reindex(names)
    retention = episodes[names].div(episodes[REFERENCE.name], axis=0).median()
    return pd.DataFrame({
        "zasięg okna [s]": [2 * kernel.reach + 1 for kernel in KERNELS],
        WOBBLE: night["noise"].to_numpy(),
        ROUGHNESS: night["jump_p99"].to_numpy(),
        PEAK: retention.to_numpy(),
    }, index=names)


def tradeoff_figure(table: pd.DataFrame) -> go.Figure:
    figure = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.12,
        subplot_titles=["wahania (w górę = bardziej się waha)", "ząbkowanie (w górę = mniej gładka krzywa)"],
    )
    figure.update_layout(height=500)
    for column, metric in enumerate([WOBBLE, ROUGHNESS], start=1):
        for family, color in (("prosta", PLAIN_COLOR), ("gauss", GAUSS_COLOR)):
            rows = table[table.index.str.startswith(family)]
            figure.add_trace(
                go.Scatter(
                    x=rows[PEAK], y=rows[metric], mode="markers+lines+text", text=rows.index,
                    textposition="top center", name=family, legendgroup=family, showlegend=column == 1,
                    marker={"color": color, "size": 9}, line={"color": color, "width": 1},
                ),
                row=1, col=column,
            )
        figure.update_yaxes(title_text="°C/min", rangemode="tozero", row=1, col=column)
        figure.update_xaxes(title_text="zachowany szczyt (w prawo = mniej spłaszcza)", row=1, col=column)
    return figure


def weight_rate_figure(series: PeriodSeries, day: date, kernel_window_s: int = 60) -> go.Figure:
    inside = np.flatnonzero(series.dates == day)
    inside = inside[:: PLOT_STEP_S]
    local = local_moments(series.seconds[inside].astype(float)).tz_localize(None)
    kernel = plain(kernel_window_s)

    panels = [
        ("wskazanie (tylko fragmenty bez zdarzeń)", "kg", series.weight[inside], style.WEIGHT),
        (f"pochodna wskazania, okno proste {kernel_window_s} s", "kg/min", slope(series.weight, kernel)[inside], style.WEIGHT),
        (f"pochodna rozrzutu, okno proste {kernel_window_s} s", "°C/min",
         slope(series.temperatures["spread"].to_numpy(), kernel)[inside], style.RED),
        (f"pochodna średniej temperatur, okno proste {kernel_window_s} s", "°C/min",
         slope(series.temperatures["mean"].to_numpy(), kernel)[inside], style.BLUE),
    ]
    figure = make_subplots(
        rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.05,
        subplot_titles=[f"{series.full_id}, {day} — {panels[0][0]}", *(panel[0] for panel in panels[1:])],
    )
    figure.update_layout(height=900, hovermode="x unified", showlegend=False)
    for row, (_, unit, values, color) in enumerate(panels, start=1):
        figure.add_trace(go.Scatter(x=local, y=values, line={"color": color, "width": 1.1}, name=unit), row=row, col=1)
        figure.update_yaxes(title_text=unit, row=row, col=1)
    figure.update_xaxes(title_text="czas lokalny", row=len(panels), col=1)
    return figure


def agreement_figure(agreement: pd.DataFrame) -> go.Figure:
    names = [kernel.name for kernel in KERNELS]
    median = agreement.groupby(["feature", "weight_window_s", "kernel"])["r"].median()
    figure = go.Figure()
    figure.update_layout(height=440, title="mediana korelacji po dobach (dzień 5–22, bez zdarzeń)")
    colors = {"spread": style.RED, "mean": style.BLUE}
    for (feature, window), values in median.groupby(level=[0, 1]):
        figure.add_trace(go.Scatter(
            x=names, y=values.droplevel([0, 1]).reindex(names), mode="lines+markers",
            name=f"pochodna {FEATURE_NAMES[feature]} a pochodna wskazania (okno {window} s)",
            line={"color": colors[feature], "dash": "solid" if window == 60 else "dot"},
        ))
    figure.update_yaxes(title_text="korelacja r", range=[-1, 0.2])
    figure.update_xaxes(title_text="okno pochodnej temperatur")
    return figure


def agreement_heatmap(agreement: pd.DataFrame, weight_window_s: int, feature: str) -> go.Figure:
    rows = agreement[(agreement["weight_window_s"] == weight_window_s) & (agreement["feature"] == feature)]
    table = rows.pivot_table(index="date", columns="kernel", values="r")[[kernel.name for kernel in KERNELS]]
    labels = [str(day) for day in table.index]

    figure = go.Figure(go.Heatmap(
        z=table.to_numpy(), x=list(table.columns), y=labels, zmin=-1, zmax=1, colorscale=list(style.DIVERGING),
        text=np.round(table.to_numpy(), 2), texttemplate="%{text}", colorbar={"title": "r"},
    ))
    figure.update_layout(
        height=140 + 26 * len(labels),
        title=f"korelacja po dobach: pochodna wskazania (okno {weight_window_s} s) a pochodna {FEATURE_NAMES[feature]}",
    )
    figure.update_yaxes(autorange="reversed", type="category")
    figure.update_xaxes(title_text="okno pochodnej temperatur")
    return figure
