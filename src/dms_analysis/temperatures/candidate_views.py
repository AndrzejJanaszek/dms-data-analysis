from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dms_analysis import style
from dms_analysis.temperatures.candidates import (
    DAYTIME,
    WHOLE_DAY,
    Candidate,
    candidates,
    model_curve,
    sunny_days,
)

COLUMNS = {
    "r2": "R²",
    "gain": "zysk R² względem rozrzutu",
    "over_placebo": "R² ponad placebo",
    "residual_std_kg": "odch. std reszty [kg]",
    "asymmetry_kg": "reszta po południu − rano [kg]",
    "regressor_r": "korelacja dwóch zmiennych modelu",
}
DAY_COLUMNS = {
    "parameter": "najlepszy parametr tej doby",
    "residual_std_kg": "odch. std reszty [kg]",
    "spread_residual_kg": "odch. std reszty samego rozrzutu [kg]",
    "coef_base": "współczynnik rozrzutu [kg/°C]",
    "coef_added": "współczynnik drugiej zmiennej [kg/°C]",
    "regressor_r": "korelacja dwóch zmiennych modelu",
}
MODEL_COLORS = {"rozrzut": style.RED, "C3": style.VIOLET, "C4": style.AQUA, "D1": style.YELLOW, "D2": style.BLUE}
CURVE_GROUPS = ("C2", "C3", "C4", "D4")
CURVE_COLORS = {"C2": style.YELLOW, "C3": style.VIOLET, "C4": style.AQUA, "D4": style.ORANGE}


def best_parameters(summary: pd.DataFrame) -> pd.DataFrame:
    whole = summary[summary["subset"] == WHOLE_DAY]
    best = whole.loc[whole.groupby(["group", "name"], sort=False)["residual_std_kg"].idxmin()]
    return best[["group", "name", "parameter"]]


def summary_table(summary: pd.DataFrame) -> pd.DataFrame:
    chosen = best_parameters(summary)
    rows = summary.merge(chosen, on=["group", "name", "parameter"])
    whole = rows[rows["subset"] == WHOLE_DAY].set_index(["group", "name", "parameter"])
    daytime = rows[rows["subset"] == DAYTIME].set_index(["group", "name", "parameter"])

    table = whole[list(COLUMNS)].rename(columns=COLUMNS)
    table["R² ponad placebo, dzień 5–22"] = daytime["over_placebo"]
    table["odch. std reszty [kg], dzień 5–22"] = daytime["residual_std_kg"]
    return table.round(3)


def grid_heatmap(summary: pd.DataFrame, group: str, column: str, title: str) -> go.Figure:
    rows = summary[(summary["group"] == group) & (summary["subset"] == WHOLE_DAY)]
    table = rows.pivot_table(index="name", columns="parameter", values=column, sort=False)
    table = table[list(dict.fromkeys(rows["parameter"]))]

    figure = go.Figure(go.Heatmap(
        z=table.to_numpy(), x=list(table.columns), y=list(table.index), colorscale=[[0, "#f2f1ed"], [1, style.BLUE]],
        zmin=0, zmax=max(float(np.nanmax(table.to_numpy())), 0.01), text=np.round(table.to_numpy(), 3),
        texttemplate="%{text}",
    ))
    figure.update_layout(height=180 + 45 * len(table), title=title)
    figure.update_xaxes(type="category")
    figure.update_yaxes(autorange="reversed")
    return figure


def parameter_curves(summary: pd.DataFrame) -> go.Figure:
    whole = summary[summary["subset"] == WHOLE_DAY]
    spread = float(whole[(whole["group"] == "A") & (whole["name"] == "rozrzut")]["residual_std_kg"].iloc[0])

    figure = make_subplots(rows=1, cols=2, subplot_titles=["opóźnienie rozrzutu (C1)", "inercja (C2, C3, C4, D4)"])
    figure.update_layout(height=460, title="mediana odch. std reszty w dobach słonecznych [kg] (mniej = lepiej)")
    lag = whole[whole["group"] == "C1"]
    figure.add_trace(go.Scatter(x=lag["parameter"], y=lag["residual_std_kg"], name="C1 rozrzut opóźniony", line={"color": style.BLUE}), row=1, col=1)
    for group in CURVE_GROUPS:
        rows = whole[whole["group"] == group]
        figure.add_trace(
            go.Scatter(x=rows["parameter"], y=rows["residual_std_kg"], name=f"{group} {rows['name'].iloc[0]}", line={"color": CURVE_COLORS[group]}),
            row=1, col=2,
        )
    for column in (1, 2):
        figure.add_hline(y=spread, line={"color": style.RED, "dash": "dot"}, annotation_text="sam rozrzut", row=1, col=column)
        figure.update_xaxes(type="category", row=1, col=column)
    figure.update_yaxes(title_text="kg", row=1, col=1)
    return figure


def day_curves(results: pd.DataFrame, group: str) -> go.Figure:
    sunny = sunny_days(results)
    rows = sunny[(sunny["group"] == group) & (sunny["subset"] == WHOLE_DAY)]
    figure = go.Figure()
    figure.update_layout(height=440, title=f"{group}: odch. std reszty / to samo dla samego rozrzutu, każda doba słoneczna (mniej = lepiej)")
    for day, part in rows.groupby("date"):
        figure.add_trace(go.Scatter(
            x=part["parameter"], y=part["residual_std_kg"] / part["spread_residual_kg"], name=str(day), mode="lines+markers",
        ))
    figure.add_hline(y=1, line={"color": style.RED, "dash": "dot"})
    figure.update_xaxes(type="category")
    figure.update_yaxes(title_text="względem samego rozrzutu")
    return figure


def per_day_best(results: pd.DataFrame, group: str) -> pd.DataFrame:
    sunny = sunny_days(results)
    rows = sunny[(sunny["group"] == group) & (sunny["subset"] == WHOLE_DAY)]
    best = rows.loc[rows.groupby("date")["residual_std_kg"].idxmin()]
    table = best.set_index("date")[list(DAY_COLUMNS)].rename(columns=DAY_COLUMNS).round(2)
    return table.rename_axis("doba")


def pair_heatmap(summary: pd.DataFrame, group: str, name: str, column: str = "residual_std_kg") -> go.Figure:
    rows = summary[(summary["group"] == group) & (summary["name"] == name) & (summary["subset"] == WHOLE_DAY)]
    table = rows.pivot_table(index="first", columns="second", values=column, sort=False)
    table = table.loc[list(dict.fromkeys(rows["first"])), list(dict.fromkeys(rows["second"]))]

    figure = go.Figure(go.Heatmap(
        z=table.to_numpy(), x=list(table.columns), y=list(table.index), colorscale=[[0, style.BLUE], [1, "#f2f1ed"]],
        text=np.round(table.to_numpy()), texttemplate="%{text}", colorbar={"title": "kg"},
    ))
    figure.update_layout(height=200 + 34 * len(table), title=f"{group} {name}: mediana odch. std reszty w dobach słonecznych [kg] (ciemniej = mniej = lepiej)")
    figure.update_xaxes(type="category")
    figure.update_yaxes(type="category", autorange="reversed")
    return figure


def find(group: str, parameter: str, name: str | None = None) -> Candidate:
    return next(
        candidate for candidate in candidates()
        if candidate.group == group and candidate.parameter == parameter and (name is None or candidate.name == name)
    )


SPREAD_ONLY_MODEL = ("A", "—", "rozrzut")
C3_MODEL = ("C3", "τ 240 min", None)
C4_MODEL = ("C4", "τ 90 min", None)
OLD_MODELS = {"sam rozrzut": SPREAD_ONLY_MODEL, "C3 pojemnik na rozrzucie, τ 240 min": C3_MODEL, "C4 pojemnik na średniej, τ 90 min": C4_MODEL}
COMBINED_MODELS = {
    "C3 pojemnik na rozrzucie, τ 240 min": C3_MODEL,
    "C4 pojemnik na średniej, τ 90 min": C4_MODEL,
    "D1 C3 + C4, τ₁ 240, τ₂ 90 min": ("D1", "τ₁ 240 min, τ₂ 90 min", None),
    "D2 C4 + tempo zmian, τ 90, okno 60 min": ("D2", "τ 90 min, okno 60 min", None),
}
DYNAMICS_MODELS = {
    "C3 pojemnik na rozrzucie, τ 240 min": C3_MODEL,
    "C4 pojemnik na średniej, τ 90 min": C4_MODEL,
    "D3 sprężyna na rozrzucie, okres 480 min, tłumienie 1,0": ("D3", "okres 480 min, tłumienie 1.0", "rozrzut + rozrzut z pędem"),
    "D3 sprężyna na średniej, okres 360 min, tłumienie 1,0": ("D3", "okres 360 min, tłumienie 1.0", "rozrzut + (średnia − średnia z pędem)"),
    "D4 dwa pojemniki na średniej, τ 60 min": ("D4", "τ 60 min", None),
}
MODEL_LINE_COLORS = {
    "sam rozrzut": style.RED,
    "C3 pojemnik na rozrzucie, τ 240 min": style.VIOLET,
    "C4 pojemnik na średniej, τ 90 min": style.AQUA,
    "D1 C3 + C4, τ₁ 240, τ₂ 90 min": style.YELLOW,
    "D2 C4 + tempo zmian, τ 90, okno 60 min": style.BLUE,
    "D3 sprężyna na rozrzucie, okres 480 min, tłumienie 1,0": style.ORANGE,
    "D3 sprężyna na średniej, okres 360 min, tłumienie 1,0": style.BLUE,
    "D4 dwa pojemniki na średniej, τ 60 min": style.YELLOW,
}


def day_figure(table: pd.DataFrame, day: date, chosen: dict[str, tuple[str, str, str | None]], title: str) -> go.Figure:
    part = table[table["date"] == day]
    models = {label: find(group, parameter, name) for label, (group, parameter, name) in chosen.items()}
    colors = {label: MODEL_LINE_COLORS[label] for label in models}
    curves = {label: model_curve(part, candidate) for label, candidate in models.items()}

    figure = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=[f"{part['period'].iloc[0]}, {day} — {title}",
                        "rozrzut [°C] i średnia − średnia z inercją (τ 90 min) [°C]", "reszta (wskazanie − dopasowanie)"],
    )
    figure.update_layout(height=980, hovermode="x unified")
    shown: set[str] = set()
    for _, piece in part.groupby("fragment"):
        traces = [(1, piece["weight"], "wskazanie", style.WEIGHT, 2.4)]
        for label in models:
            curve = curves[label].loc[piece.index]
            traces += [(1, curve, label, colors[label], 1.3), (3, piece["weight"] - curve, label, colors[label], 1.1)]
        traces += [
            (2, piece["spread"], "rozrzut", style.RED, 1.1),
            (2, piece["lag_mean_90"], "średnia − średnia z inercją", style.BLUE, 1.1),
        ]
        for row, values, name, color, width in traces:
            figure.add_trace(
                go.Scatter(x=piece["local"], y=values, name=name, legendgroup=name, showlegend=name not in shown,
                           line={"color": color, "width": width}),
                row=row, col=1,
            )
            shown.add(name)
    for row, unit in enumerate(["kg", "°C", "kg"], start=1):
        figure.update_yaxes(title_text=unit, row=row, col=1)
    figure.update_xaxes(title_text="czas lokalny", row=3, col=1)
    return figure
