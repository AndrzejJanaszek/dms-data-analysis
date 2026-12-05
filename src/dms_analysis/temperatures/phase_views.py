import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dms_analysis import style
from dms_analysis.temperatures.phases import (
    AFTERNOON,
    CLOCK_FULL,
    CLOCK_SLOPES,
    COOLING,
    HEATING,
    MEASURED_FULL,
    MEASURED_SLOPES,
    MODELS,
    MORNING,
    NIGHT,
    SINGLE,
    PhaseModel,
    aligned_weight,
    fit,
    model_curve,
    sunny_days,
)

SPLIT_HOURS = (10, 11, 12, 13, 14, 15, 16)
HOUR_SCALE = [[0.0, "#1a2a6c"], [0.25, style.BLUE], [0.5, style.YELLOW], [0.75, style.RED], [1.0, "#1a2a6c"]]
PHASE_COLORS = {HEATING: style.RED, COOLING: style.BLUE, NIGHT: "#b8b6ae"}
MODEL_COLORS = {SINGLE.name: style.VIOLET, CLOCK_FULL.name: style.AQUA, MEASURED_FULL.name: style.ORANGE}
COEFFICIENT_COLUMNS = {
    ("spread", SINGLE.name): "jeden współczynnik",
    (f"slope|{MORNING}", CLOCK_SLOPES.name): "zegar: rano 5–13",
    (f"slope|{AFTERNOON}", CLOCK_SLOPES.name): "zegar: po południu 13–22",
    (f"slope|{HEATING}", MEASURED_SLOPES.name): "pomiar: przed szczytem rozrzutu",
    (f"slope|{COOLING}", MEASURED_SLOPES.name): "pomiar: po szczycie rozrzutu",
}


def day_label(full_id: str, date: object) -> str:
    return f"{pd.Timestamp(date):%d.%m} ({full_id.split('/')[1][:4]})"


def loops(tables: dict[str, pd.DataFrame]) -> go.Figure:
    days = sunny_days(tables)
    rows = math.ceil(len(days) / 2)
    figure = make_subplots(rows=rows, cols=2, subplot_titles=[day_label(*day) for day in days],
                           vertical_spacing=0.06, horizontal_spacing=0.08)
    figure.update_layout(height=330 * rows, showlegend=False,
                         title="Pętle: wskazanie (poziomy fragmentów wyrównane) a rozrzut, kolor = godzina")
    for index, (full_id, date) in enumerate(days):
        table = tables[full_id]
        day = table[table["date"] == date]
        weight = aligned_weight(day) / 1000
        row, col = index // 2 + 1, index % 2 + 1
        for _, piece in day.groupby("fragment"):
            figure.add_trace(go.Scatter(x=piece["spread"], y=weight.loc[piece.index], mode="lines",
                                        line={"color": "#d6d4cd", "width": 1}, hoverinfo="skip"), row=row, col=col)
        figure.add_trace(go.Scatter(
            x=day["spread"], y=weight, mode="markers",
            marker={"size": 4, "color": day["hour"], "coloraxis": "coloraxis"},
            customdata=day["local"].dt.strftime("%H:%M"),
            hovertemplate="%{customdata}<br>rozrzut %{x:.2f} °C<br>wskazanie %{y:.2f} t<extra></extra>",
        ), row=row, col=col)
        figure.update_xaxes(title_text="rozrzut [°C]", row=row, col=col)
        figure.update_yaxes(title_text="t", row=row, col=col)
    figure.update_layout(coloraxis={"colorscale": HOUR_SCALE, "cmin": 0, "cmax": 24,
                                    "colorbar": {"title": "godzina", "tickvals": [0, 6, 12, 18, 24]}})
    return figure


def day_rows(results: pd.DataFrame) -> pd.DataFrame:
    return results.assign(day=[day_label(full_id, date) for full_id, date in zip(results["period"], results["date"], strict=True)])


def coefficient_heatmap(results: pd.DataFrame) -> go.Figure:
    rows = day_rows(results)
    table = pd.DataFrame(index=list(dict.fromkeys(rows["day"])))
    for (column, model), label in COEFFICIENT_COLUMNS.items():
        part = rows[rows["model"] == model].set_index("day")
        table[label] = part[column] if column in part else np.nan
    values = table.to_numpy(dtype=float)
    limit = float(np.nanmax(np.abs(values)))

    figure = go.Figure(go.Heatmap(
        z=values, x=list(table.columns), y=list(table.index), colorscale=[list(point) for point in style.DIVERGING],
        zmin=-limit, zmax=limit, text=np.round(values), texttemplate="%{text}", colorbar={"title": "kg/°C"},
    ))
    figure.update_layout(height=160 + 42 * len(table), title="Współczynnik rozrzutu w fazach dnia [kg/°C] (bez osobnych poziomów)")
    figure.update_yaxes(autorange="reversed")
    return figure


def residual_heatmap(results: pd.DataFrame, column: str, title: str) -> go.Figure:
    rows = day_rows(results)
    table = rows.pivot_table(index="day", columns="model", values=column, sort=False)[[model.name for model in MODELS]]
    values = table.to_numpy(dtype=float)
    figure = go.Figure(go.Heatmap(
        z=values / values[:, :1], x=list(table.columns), y=list(table.index), colorscale=[[0, style.BLUE], [1, "#f2f1ed"]],
        zmin=0, zmax=1, text=np.round(values), texttemplate="%{text}", colorbar={"title": "względem<br>jednego<br>współczynnika"},
    ))
    figure.update_layout(height=160 + 42 * len(table), title=title)
    figure.update_yaxes(autorange="reversed")
    return figure


def split_scan(tables: dict[str, pd.DataFrame]) -> go.Figure:
    figure = make_subplots(rows=1, cols=2, subplot_titles=["osobne współczynniki", "osobne współczynniki i poziomy"])
    figure.update_layout(height=460, title="Granica rano / po południu: odch. std reszty względem jednego współczynnika (mniej = lepiej)")
    for full_id, date in sunny_days(tables):
        table = tables[full_id]
        day = table[table["date"] == date]
        single = fit(day, SINGLE)[0]["residual_std_kg"]
        for col, levels in ((1, False), (2, True)):
            ratios = []
            for split in SPLIT_HOURS:
                daytime = (day["hour"] >= 5) & (day["hour"] < 22)
                phase = np.where(~daytime, "noc", np.where(day["hour"] < split, "rano", "po południu"))
                model = PhaseModel("granica", "split_phase", ("rano", "po południu", "noc"), levels)
                ratios.append(fit(day.assign(split_phase=phase), model)[0]["residual_std_kg"] / single)
            figure.add_trace(go.Scatter(x=[f"{hour}:00" for hour in SPLIT_HOURS], y=ratios, mode="lines+markers",
                                        name=day_label(full_id, date), legendgroup=str(date), showlegend=col == 1), row=1, col=col)
        figure.update_xaxes(title_text="granica (czas lokalny)", type="category", row=1, col=col)
    figure.update_yaxes(title_text="względem jednego współczynnika", row=1, col=1)
    return figure


def day_figure(table: pd.DataFrame, date: object) -> go.Figure:
    day = table[table["date"] == date]
    models = (SINGLE, CLOCK_FULL, MEASURED_FULL)
    curves = {model.name: model_curve(day, model) for model in models}
    titles = {model.name: f"{model.name} (odch. std reszty {fit(day, model)[0]['residual_std_kg']:.0f} kg)" for model in models}

    figure = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=[f"{day['period'].iloc[0]}, {date}: wskazanie i dopasowania",
                        "rozrzut [°C], kolor = faza wg pomiaru", "reszta (wskazanie − dopasowanie)"],
    )
    figure.update_layout(height=980, hovermode="x unified")
    shown: set[str] = set()
    for _, piece in day.groupby("fragment"):
        traces = [(1, piece["weight"], "wskazanie", style.WEIGHT, 2.4)]
        for model in models:
            curve = curves[model.name].loc[piece.index]
            label = titles[model.name]
            traces += [(1, curve, label, MODEL_COLORS[model.name], 1.3),
                       (3, piece["weight"] - curve, label, MODEL_COLORS[model.name], 1.1)]
        for row, values, name, color, width in traces:
            figure.add_trace(go.Scatter(x=piece["local"], y=values, name=name, legendgroup=name, showlegend=name not in shown,
                                        line={"color": color, "width": width}), row=row, col=1)
            shown.add(name)
    for phase, color in PHASE_COLORS.items():
        part = day[day["measured_phase"] == phase]
        figure.add_trace(go.Scatter(x=part["local"], y=part["spread"], mode="markers", name=f"faza: {phase}",
                                    marker={"color": color, "size": 3}), row=2, col=1)
    split = pd.Timestamp(date) + pd.Timedelta(hours=13)
    for row in (1, 2, 3):
        figure.add_vline(x=split, line={"color": style.TEXT_SECONDARY, "dash": "dot", "width": 1}, row=row, col=1)
    for row, unit in enumerate(["kg", "°C", "kg"], start=1):
        figure.update_yaxes(title_text=unit, row=row, col=1)
    figure.update_xaxes(title_text="czas lokalny (kropkowana linia = 13:00, granica faz wg zegara)", row=3, col=1)
    return figure


def binned(day: pd.DataFrame, weight: pd.Series, minutes: int) -> pd.DataFrame:
    frame = day[["fragment", "minute", "spread", "hour", "local"]].assign(weight=weight)
    if minutes == 1:
        return frame
    frame["bin"] = frame["minute"] // minutes
    grouped = frame.groupby(["fragment", "bin"])
    result = grouped[["spread", "weight", "hour"]].mean().join(grouped["local"].first())
    result = result[grouped.size() >= minutes // 2]
    return result.reset_index()


def loop_comparison(tables: dict[str, pd.DataFrame], windows: tuple[int, int] = (1, 10)) -> go.Figure:
    days = sunny_days(tables)
    titles = [f"{day_label(*day)}, {'minuta' if window == 1 else f'średnia {window} min'}" for day in days for window in windows]
    figure = make_subplots(rows=len(days), cols=len(windows), subplot_titles=titles,
                           vertical_spacing=0.025, horizontal_spacing=0.08)
    figure.update_layout(height=380 * len(days), showlegend=False,
                         title="Pętle wskazanie a rozrzut: dane minutowe (lewa) i średnie 10-minutowe (prawa), kolor = godzina")
    for row, (full_id, date) in enumerate(days, start=1):
        table = tables[full_id]
        day = table[table["date"] == date]
        weight = aligned_weight(day) / 1000
        for col, window in enumerate(windows, start=1):
            points = binned(day, weight, window)
            for _, piece in points.groupby("fragment"):
                figure.add_trace(go.Scatter(x=piece["spread"], y=piece["weight"], mode="lines",
                                            line={"color": "#d6d4cd", "width": 1}, hoverinfo="skip"), row=row, col=col)
            figure.add_trace(go.Scatter(
                x=points["spread"], y=points["weight"], mode="markers",
                marker={"size": 4 if window == 1 else 7, "color": points["hour"], "coloraxis": "coloraxis"},
                customdata=points["local"].dt.strftime("%H:%M"),
                hovertemplate="%{customdata}<br>rozrzut %{x:.2f} °C<br>wskazanie %{y:.2f} t<extra></extra>",
            ), row=row, col=col)
            figure.update_xaxes(title_text="rozrzut [°C]", row=row, col=col)
            figure.update_yaxes(title_text="t", row=row, col=col)
            if col > 1:
                figure.update_xaxes(matches=f"x{(row - 1) * len(windows) + 1}" if row > 1 else "x", row=row, col=col)
                figure.update_yaxes(matches=f"y{(row - 1) * len(windows) + 1}" if row > 1 else "y", row=row, col=col)
    figure.update_layout(coloraxis={"colorscale": HOUR_SCALE, "cmin": 0, "cmax": 24,
                                    "colorbar": {"title": "godzina", "tickvals": [0, 6, 12, 18, 24], "len": 0.2, "y": 1, "yanchor": "top"}})
    return figure
