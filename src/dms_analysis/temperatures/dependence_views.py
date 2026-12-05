from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dms_analysis import style
from dms_analysis.temperatures.dependence import RATE_WINDOWS_S, SPREAD_ONLY, fitted

WINDOW_LABELS = {30: "30 s", 60: "60 s", 120: "2 min", 300: "5 min", 600: "10 min", 1200: "20 min", 1800: "30 min", 3600: "60 min"}


def day_label(frame: pd.DataFrame) -> pd.Series:
    return frame["date"].astype(str) + " (" + frame["period"].str.split("/").str[1].str[:4] + ")"


def spread_table(fits: pd.DataFrame) -> pd.DataFrame:
    rows = fits[fits["window_s"] == SPREAD_ONLY]
    return pd.DataFrame({
        "doba (okres)": day_label(rows),
        "minut": rows["minutes"],
        "odch. std wskazania [kg]": rows["weight_std_kg"].round(0),
        "współczynnik rozrzutu [kg/°C]": rows["spread_kg_per_c"].round(0),
        "odch. std reszty [kg]": rows["residual_std_kg"].round(0),
        "R²": rows["r2"].round(2),
    }).set_index("doba (okres)")


def heatmap(fits: pd.DataFrame, column: str, title: str, zmin: float, zmax: float, colorscale: list) -> go.Figure:
    rows = fits[fits["window_s"] != SPREAD_ONLY].assign(day=day_label)
    table = rows.pivot_table(index="day", columns="window_s", values=column)[list(RATE_WINDOWS_S)]
    figure = go.Figure(go.Heatmap(
        z=table.to_numpy(), x=[WINDOW_LABELS[window] for window in table.columns], y=list(table.index),
        zmin=zmin, zmax=zmax, colorscale=colorscale, text=np.round(table.to_numpy(), 2), texttemplate="%{text}",
    ))
    figure.update_layout(height=160 + 26 * len(table), title=title)
    figure.update_yaxes(autorange="reversed", type="category")
    figure.update_xaxes(title_text="okno szybkości zmian średniej temperatury", type="category")
    return figure


def partial_heatmap(fits: pd.DataFrame) -> go.Figure:
    return heatmap(
        fits, "partial_r", "korelacja cząstkowa: wskazanie a szybkość zmian średniej, po odjęciu rozrzutu",
        -1, 1, list(style.DIVERGING),
    )


def residual_ratio_heatmap(fits: pd.DataFrame) -> go.Figure:
    base = fits[fits["window_s"] == SPREAD_ONLY].set_index(["period", "date"])["residual_std_kg"]
    ratio = fits.join(base.rename("base"), on=["period", "date"])
    ratio = ratio.assign(ratio=ratio["residual_std_kg"] / ratio["base"])
    return heatmap(
        ratio, "ratio", "reszta z rozrzutem i szybkością / reszta z samym rozrzutem (mniej = szybkość więcej wyjaśnia)",
        0.5, 1, [[0, style.BLUE], [1, "#f2f1ed"]],
    )


def window_summary_figure(fits: pd.DataFrame, placebo: pd.DataFrame) -> go.Figure:
    labels = [WINDOW_LABELS[window] for window in RATE_WINDOWS_S]
    real = fits[fits["window_s"] != SPREAD_ONLY].groupby("window_s")["partial_r"].median().reindex(RATE_WINDOWS_S)
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=labels, y=real, name="prawdziwa szybkość", mode="lines+markers", line={"color": style.BLUE, "width": 2.5}))
    for shift, dash in ((-1440, "dot"), (1440, "dash")):
        moved = placebo[placebo["shift_min"] == shift].groupby("window_s")["partial_r"].median().reindex(RATE_WINDOWS_S)
        name = f"placebo: szybkość z doby {'następnej' if shift < 0 else 'poprzedniej'}"
        figure.add_trace(go.Scatter(x=labels, y=moved, name=name, mode="lines+markers", line={"color": style.EXCLUDED, "dash": dash}))
    figure.update_layout(height=440, title="mediana korelacji cząstkowej po dobach")
    figure.update_yaxes(title_text="korelacja cząstkowa", range=[-1, 0.1])
    figure.update_xaxes(title_text="okno szybkości zmian średniej temperatury", type="category")
    return figure


def day_figure(minutes: pd.DataFrame, day: date, title: str, window_s: int = 1800) -> go.Figure:
    part = minutes[minutes["date"] == day]
    spread_only = fitted(part, SPREAD_ONLY)
    with_rate = fitted(part, window_s)
    rate_name = f"rozrzut + szybkość ({WINDOW_LABELS[window_s]})"

    figure = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        subplot_titles=[f"{title}, {day} — wskazanie (mediany minutowe, fragmenty bez zdarzeń) i dopasowania",
                        "reszta (wskazanie − dopasowanie)", "rozrzut temperatur",
                        f"szybkość zmian średniej temperatury, okno {WINDOW_LABELS[window_s]}"],
    )
    figure.update_layout(height=1000, hovermode="x unified")
    shown: set[str] = set()
    for _, piece in part.groupby("fragment"):
        rows = [
            (1, piece["weight"], "wskazanie", style.WEIGHT, 2.2),
            (1, spread_only.loc[piece.index, "model"], "sam rozrzut", style.RED, 1.4),
            (1, with_rate.loc[piece.index, "model"], rate_name, style.AQUA, 1.4),
            (2, spread_only.loc[piece.index, "residual"], "sam rozrzut", style.RED, 1.2),
            (2, with_rate.loc[piece.index, "residual"], rate_name, style.AQUA, 1.2),
            (3, piece["spread"], "rozrzut", style.RED, 1.2),
            (4, piece[f"rate_{window_s}"], "szybkość", style.BLUE, 1.2),
        ]
        for row, values, name, color, width in rows:
            figure.add_trace(
                go.Scatter(x=piece["local"], y=values, name=name, legendgroup=name, showlegend=name not in shown,
                           line={"color": color, "width": width}),
                row=row, col=1,
            )
            shown.add(name)
    for row, unit in enumerate(["kg", "kg", "°C", "°C/min"], start=1):
        figure.update_yaxes(title_text=unit, row=row, col=1)
    figure.update_xaxes(title_text="czas lokalny", row=4, col=1)
    return figure
