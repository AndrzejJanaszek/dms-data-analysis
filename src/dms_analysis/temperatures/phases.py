import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dms_analysis.data.catalog import Period
from dms_analysis.data.paths import temperatures_path
from dms_analysis.temperatures.candidates import MIN_DAY_MINUTES, SUNNY_SPREAD_C, centered, weight_minutes
from dms_analysis.temperatures.windows import local_moments

SMOOTHING_MIN = 31
CLOCK_SPLIT_HOUR = 13
DAYTIME_HOURS = (5, 22)
MORNING_HOURS = (8, 12)
AFTERNOON_HOURS = (13, 17)

NIGHT = "noc"
MORNING = "rano 5–13"
AFTERNOON = "po południu 13–22"
HEATING = "przed szczytem rozrzutu"
COOLING = "po szczycie rozrzutu"
CLOCK_PHASES = (MORNING, AFTERNOON, NIGHT)
MEASURED_PHASES = (HEATING, COOLING, NIGHT)


@dataclass(frozen=True)
class PhaseModel:
    name: str
    phase_column: str | None
    phases: tuple[str, ...]
    levels: bool


SINGLE = PhaseModel("jeden współczynnik", None, (), False)
CLOCK_SLOPES = PhaseModel("zegar: osobne współczynniki", "clock_phase", CLOCK_PHASES, False)
CLOCK_FULL = PhaseModel("zegar: osobne współczynniki i poziomy", "clock_phase", CLOCK_PHASES, True)
MEASURED_SLOPES = PhaseModel("pomiar: osobne współczynniki", "measured_phase", MEASURED_PHASES, False)
MEASURED_FULL = PhaseModel("pomiar: osobne współczynniki i poziomy", "measured_phase", MEASURED_PHASES, True)
MODELS = (SINGLE, CLOCK_SLOPES, CLOCK_FULL, MEASURED_SLOPES, MEASURED_FULL)


def spread_minutes(full_id: str) -> pd.DataFrame:
    connection = sqlite3.connect(f"file:{temperatures_path(full_id)}?mode=ro", uri=True)
    try:
        seconds = pd.read_sql_query("SELECT timestamp, mean, spread FROM temperatures", connection)
    finally:
        connection.close()

    seconds["minute"] = seconds["timestamp"].astype(np.int64) // 60
    minutes = seconds.drop(columns="timestamp").groupby("minute").mean()
    minutes = minutes.reindex(np.arange(minutes.index.min(), minutes.index.max() + 1)).interpolate(limit_area="inside")
    smooth = minutes["spread"].rolling(SMOOTHING_MIN, center=True, min_periods=SMOOTHING_MIN // 2).mean()
    minutes["spread_smooth"] = smooth
    return minutes


def daytime(hours: pd.Series) -> pd.Series:
    return (hours >= DAYTIME_HOURS[0]) & (hours < DAYTIME_HOURS[1])


def clock_phase(hours: pd.Series) -> np.ndarray:
    return np.where(~daytime(hours), NIGHT, np.where(hours < CLOCK_SPLIT_HOUR, MORNING, AFTERNOON))


def measured_phase(table: pd.DataFrame) -> np.ndarray:
    smooth = table["spread_smooth"].where(daytime(table["hour"]))
    peak_rows = smooth.groupby(table["date"]).idxmax().dropna()
    peak_hour = table["date"].map(pd.Series(table["hour"].loc[peak_rows].to_numpy(), index=peak_rows.index))
    return np.where(~daytime(table["hour"]), NIGHT, np.where(table["hour"] < peak_hour, HEATING, COOLING))


def period_table(period: Period) -> pd.DataFrame:
    temperatures = spread_minutes(period.full_id)
    table = weight_minutes(period).join(temperatures, on="minute", how="inner").dropna()

    moments = local_moments(table["minute"].to_numpy(dtype=float) * 60)
    table["local"] = moments.tz_localize(None)
    table["date"] = moments.date
    table["hour"] = moments.hour + moments.minute / 60
    table["period"] = period.full_id
    table["clock_phase"] = clock_phase(table["hour"])
    table = table.reset_index(drop=True)
    table["measured_phase"] = measured_phase(table)
    return table


def design(day: pd.DataFrame, model: PhaseModel) -> tuple[pd.DataFrame, list[str]]:
    columns = day[["fragment", "date", "weight", "spread"]].copy()
    if model.phase_column is None:
        return columns, ["spread"]

    names = []
    phase = day[model.phase_column]
    for name in model.phases:
        inside = (phase == name).to_numpy(dtype=float)
        if not inside.any():
            continue
        columns[f"slope|{name}"] = day["spread"] * inside
        names.append(f"slope|{name}")
        if model.levels and name != model.phases[-1]:
            columns[f"level|{name}"] = inside
            names.append(f"level|{name}")
    return columns, names


def fit(day: pd.DataFrame, model: PhaseModel) -> tuple[dict[str, float], np.ndarray]:
    columns, names = design(day, model)
    values = centered(columns, ["weight", *names])
    target, features = values[:, 0], values[:, 1:]
    coefficients, *_ = np.linalg.lstsq(features, target, rcond=None)
    residual = target - features @ coefficients

    hours = day["hour"].to_numpy()
    morning = (hours >= MORNING_HOURS[0]) & (hours < MORNING_HOURS[1])
    afternoon = (hours >= AFTERNOON_HOURS[0]) & (hours < AFTERNOON_HOURS[1])
    result = {
        "residual_std_kg": residual.std(),
        "r2": 1 - (residual**2).sum() / (target**2).sum(),
        "asymmetry_kg": residual[afternoon].mean() - residual[morning].mean() if morning.any() and afternoon.any() else np.nan,
        "parameters": len(names),
    }
    result |= dict(zip(names, coefficients, strict=True))
    return result, residual


def model_curve(day: pd.DataFrame, model: PhaseModel) -> pd.Series:
    _, residual = fit(day, model)
    return day["weight"] - residual


def aligned_weight(day: pd.DataFrame) -> pd.Series:
    result, residual = fit(day, SINGLE)
    return pd.Series(residual, index=day.index) + result["spread"] * day["spread"]


def sunny_dates(table: pd.DataFrame) -> list[object]:
    days = table.groupby("date").agg(minutes=("minute", "size"), spread_max=("spread", "max"))
    chosen = days[(days["minutes"] >= MIN_DAY_MINUTES) & (days["spread_max"] >= SUNNY_SPREAD_C)]
    return list(chosen.index)


def day_results(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for date in sunny_dates(table):
        day = table[table["date"] == date]
        for model in MODELS:
            result, _ = fit(day, model)
            rows.append({"period": day["period"].iloc[0], "date": date, "minutes": len(day), "model": model.name} | result)
    return pd.DataFrame(rows)


def compute(periods: list[Period]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    tables = {period.full_id: period_table(period) for period in periods}
    results = pd.concat([day_results(table) for table in tables.values()], ignore_index=True)
    return tables, results


def sunny_days(tables: dict[str, pd.DataFrame]) -> list[tuple[str, object]]:
    return [(full_id, date) for full_id, table in tables.items() for date in sunny_dates(table)]
