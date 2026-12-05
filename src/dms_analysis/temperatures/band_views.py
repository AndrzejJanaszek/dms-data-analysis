from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dms_analysis import style
from dms_analysis.temperatures.bands import BOUNDARIES_MIN, C4, D2, REFERENCES, SPREAD_ONLY, BandSet, solve
from dms_analysis.temperatures.phase_views import day_label

SHOWN = BandSet((5, 30, 120))
SUMMARY_COLUMNS = {
    "residual_std_kg": "odch. std reszty [kg]",
    "loo_residual_std_kg": "odch. std reszty na pominiętej dobie [kg]",
    "gain": "zysk R² względem samego rozrzutu",
    "over_placebo": "R² ponad placebo",
    "asymmetry_kg": "reszta po południu − rano [kg]",
}
LOWER_IS_BETTER = {"residual_std_kg", "loo_residual_std_kg", "asymmetry_kg"}
BAND_COLORS = (style.RED, style.ORANGE, style.YELLOW, style.BLUE)
MODEL_COLORS = {SPREAD_ONLY.name: style.RED, SHOWN.name: style.VIOLET, C4: style.AQUA}


def summary_figure(summary: pd.DataFrame, chosen: list[str]) -> go.Figure:
    rows = summary.set_index("model").loc[chosen, list(SUMMARY_COLUMNS)]
    values = rows.to_numpy(dtype=float)
    shade = np.zeros_like(values)
    for index, column in enumerate(SUMMARY_COLUMNS):
        column_values = values[:, index]
        low, high = np.nanmin(column_values), np.nanmax(column_values)
        share = (column_values - low) / (high - low) if high > low else np.zeros_like(column_values)
        shade[:, index] = 1 - share if column in LOWER_IS_BETTER else share

    figure = go.Figure(go.Heatmap(
        z=shade, x=list(SUMMARY_COLUMNS.values()), y=list(rows.index), colorscale=[[0, "#f2f1ed"], [1, style.BLUE]],
        showscale=False, text=np.round(values, 3), texttemplate="%{text}",
    ))
    figure.update_layout(height=160 + 46 * len(rows), title="Zestawienie (mediany w 8 dobach słonecznych; ciemniej = lepiej w danej kolumnie)")
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(side="top")
    return figure


def grid_figure(summary: pd.DataFrame) -> go.Figure:
    labels = [str(boundary) for boundary in BOUNDARIES_MIN]
    titles = ["odch. std reszty [kg], dopasowanie na każdej dobie", "odch. std reszty [kg] na pominiętej dobie"]
    figure = make_subplots(rows=1, cols=2, subplot_titles=titles, horizontal_spacing=0.12)
    figure.update_layout(height=520, title="3 pasma: granice pasm [min] (wiersz = pierwsza granica, kolumna = druga; przekątna = 2 pasma z jedną granicą)")
    indexed = summary.set_index("model")
    for col, column in enumerate(("residual_std_kg", "loo_residual_std_kg"), start=1):
        grid = np.full((len(labels), len(labels)), np.nan)
        for row_index, first in enumerate(BOUNDARIES_MIN):
            for col_index, second in enumerate(BOUNDARIES_MIN):
                if first == second:
                    grid[row_index, col_index] = indexed.loc[BandSet((first,)).name, column]
                elif first < second:
                    grid[row_index, col_index] = indexed.loc[BandSet((first, second)).name, column]
        spread = indexed.loc[SPREAD_ONLY.name, column]
        figure.add_trace(go.Heatmap(
            z=grid, x=labels, y=labels, colorscale=[list(point) for point in style.DIVERGING], zmid=spread,
            text=np.round(grid), texttemplate="%{text}", colorbar={"title": "kg", "x": 0.44 if col == 1 else 1.0},
        ), row=1, col=col)
        figure.update_xaxes(type="category", title_text="druga granica [min]", row=1, col=col)
        figure.update_yaxes(type="category", title_text="pierwsza granica [min]", autorange="reversed", row=1, col=col)
    return figure


def band_heatmap(results: pd.DataFrame, band_set: BandSet, prefix: str, title: str, limit: float | None = None) -> go.Figure:
    rows = results[results["model"] == band_set.name]
    labels = band_set.band_labels()
    table = rows[[f"{prefix}|{label}" for label in labels]].to_numpy(dtype=float)
    days = [day_label(period, day) for period, day in zip(rows["period"], rows["date"], strict=True)]
    bound = limit if limit is not None else float(np.nanmax(np.abs(table)))
    figure = go.Figure(go.Heatmap(
        z=table, x=labels, y=days, colorscale=[list(point) for point in style.DIVERGING], zmin=-bound, zmax=bound,
        text=np.round(table, 2 if limit else 0), texttemplate="%{text}",
    ))
    figure.update_layout(height=160 + 42 * len(days), title=title)
    figure.update_xaxes(type="category", title_text="pasmo (okres zmian)")
    figure.update_yaxes(autorange="reversed")
    return figure


def fitted(day: pd.DataFrame, columns: list[str]) -> pd.Series:
    coefficients, target, features = solve(day, columns)
    return day["weight"] - (target - features @ coefficients)


def day_figure(table: pd.DataFrame, day: date, models: dict[str, list[str]], title: str, show_bands: bool) -> go.Figure:
    part = table[table["date"] == day]
    curves = {name: fitted(part, columns) for name, columns in models.items()}
    second = f"pasma rozrzutu wg {SHOWN.name} [°C]" if show_bands else "rozrzut [°C] i średnia − średnia z inercją, τ 90 min [°C]"
    figure = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=[f"{day_label(part['period'].iloc[0], day)}, {day}: {title}", second, "reszta (wskazanie − dopasowanie)"],
    )
    figure.update_layout(height=980, hovermode="x unified")
    shown: set[str] = set()
    for _, piece in part.groupby("fragment"):
        traces = [(1, piece["weight"], "wskazanie", style.WEIGHT, 2.4)]
        for name in models:
            curve = curves[name].loc[piece.index]
            residual = (part["weight"] - curves[name]).std()
            label = f"{name} (odch. std reszty {residual:.0f} kg)"
            traces += [(1, curve, label, MODEL_COLORS[name], 1.3), (3, piece["weight"] - curve, label, MODEL_COLORS[name], 1.1)]
        for row, values, name, color, width in traces:
            figure.add_trace(go.Scatter(x=piece["local"], y=values, name=name, legendgroup=name, showlegend=name not in shown,
                                        line={"color": color, "width": width}), row=row, col=1)
            shown.add(name)
    if show_bands:
        bands = SHOWN.bands(part)
        for color, label in zip(BAND_COLORS, bands.columns, strict=True):
            figure.add_trace(go.Scatter(x=part["local"], y=bands[label], mode="markers", marker={"size": 2.5, "color": color},
                                        name=f"pasmo {label}"), row=2, col=1)
    else:
        for column, name, color in (("spread", "rozrzut", style.RED), ("lag_mean", "średnia − średnia z inercją", style.AQUA)):
            figure.add_trace(go.Scatter(x=part["local"], y=part[column], mode="markers", marker={"size": 2.5, "color": color},
                                        name=name), row=2, col=1)
    for row, unit in enumerate(["kg", "°C", "kg"], start=1):
        figure.update_yaxes(title_text=unit, row=row, col=1)
    figure.update_xaxes(title_text="czas lokalny", row=3, col=1)
    return figure


def band_models() -> dict[str, list[str]]:
    return {SPREAD_ONLY.name: SPREAD_ONLY.columns, SHOWN.name: SHOWN.columns}


def reference_models() -> dict[str, list[str]]:
    return band_models() | {C4: REFERENCES[C4]}


SUMMARY_MODELS = [SPREAD_ONLY.name, BandSet((120,)).name, BandSet((30, 120)).name, BandSet((10, 240)).name, SHOWN.name, C4, D2]
