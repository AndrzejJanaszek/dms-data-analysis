import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dms_analysis.data.catalog import Period
from dms_analysis.data.paths import temperatures_path
from dms_analysis.temperatures.windows import load, local_moments

RATE_WINDOWS_S = (30, 60, 120, 300, 600, 1200, 1800, 3600)
LAGS_MIN = (0, 1, 2, 5, 10, 15, 20, 30, 45, 60)
TAUS_MIN = (1, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720)
PAIR_TAUS_MIN = (10, 20, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720)
DIFFERENCE_TAUS_MIN = (30, 45, 60, 90, 120)
DIFFERENCE_WINDOWS_MIN = (10, 20, 30, 60)
MOMENTUM_PERIODS_MIN = (30, 60, 90, 120, 180, 240, 360, 480)
MOMENTUM_DAMPINGS = (0.3, 0.5, 0.7, 1.0)
MOMENTUM_SUBSTEPS = 10
RATE_SOURCES = {"mean": "średniej", "spread": "rozrzutu", "max": "max", "range": "rozstępu"}

WARM_UP_MIN = 720
INITIAL_MIN = 24 * 60
DAY_MINUTES = 24 * 60
PLACEBO_SHIFTS_MIN = (-DAY_MINUTES, DAY_MINUTES)
MIN_SECONDS_IN_MINUTE = 50
MIN_FRAGMENT_MINUTES = 60
MIN_DAY_MINUTES = 6 * 60
DAYTIME_HOURS = (5, 22)
MORNING_HOURS = (8, 12)
AFTERNOON_HOURS = (13, 17)
SUNNY_SPREAD_C = 1.0
KEEP_COLUMNS = ["fragment", "minute", "weight", "date", "hour"]

WHOLE_DAY = "doba"
DAYTIME = "dzień 5–22"


@dataclass(frozen=True)
class Candidate:
    group: str
    name: str
    first: str
    added: tuple[str, ...]
    base: str | None = "spread"
    second: str = ""

    @property
    def parameter(self) -> str:
        return f"{self.first}, {self.second}" if self.second else self.first

    @property
    def columns(self) -> list[str]:
        return list(self.added) if self.base is None else [self.base, *self.added]


def window_label(seconds: int) -> str:
    return f"{seconds} s" if seconds < 120 else f"{seconds // 60} min"


def candidates() -> list[Candidate]:
    found = [
        Candidate("A", "rozrzut", "—", ("spread",), None),
        Candidate("A", "rozstęp (max − min)", "—", ("range",), None),
        Candidate("A", "max − średnia", "—", ("maxdev",), None),
    ]
    for source, name in RATE_SOURCES.items():
        found += [
            Candidate("B", f"rozrzut + pochodna {name}", window_label(window), (f"rate_{source}_{window}",))
            for window in RATE_WINDOWS_S
        ]
    found += [Candidate("C1", "rozrzut opóźniony", f"{lag} min", (f"lag_spread_{lag}",), None) for lag in LAGS_MIN]
    found += [Candidate("C2", "rozrzut z inercją", f"τ {tau} min", (f"ema_spread_{tau}",), None) for tau in TAUS_MIN]
    found += [Candidate("C3", "rozrzut + rozrzut z inercją", f"τ {tau} min", (f"ema_spread_{tau}",)) for tau in TAUS_MIN[1:]]
    found += [
        Candidate("C4", "rozrzut + (średnia − średnia z inercją)", f"τ {tau} min", (f"lag_mean_{tau}",))
        for tau in TAUS_MIN[1:]
    ]
    found += [
        Candidate("D1", "rozrzut + rozrzut z inercją + (średnia − średnia z inercją)", f"τ₁ {first} min",
                  (f"ema_spread_{first}", f"lag_mean_{second}"), second=f"τ₂ {second} min")
        for first in PAIR_TAUS_MIN for second in PAIR_TAUS_MIN
    ]
    found += [
        Candidate("D2", "C4 + tempo zmian (średnia − średnia z inercją)", f"τ {tau} min",
                  (f"lag_mean_{tau}", f"lag_mean_rate_{tau}_{window}"), second=f"okno {window} min")
        for tau in DIFFERENCE_TAUS_MIN for window in DIFFERENCE_WINDOWS_MIN
    ]
    for period in MOMENTUM_PERIODS_MIN:
        for damping in MOMENTUM_DAMPINGS:
            suffix = f"{period}_{damping}"
            found += [
                Candidate("D3", "rozrzut + rozrzut z pędem", f"okres {period} min",
                          (f"momentum_spread_{suffix}",), second=f"tłumienie {damping}"),
                Candidate("D3", "rozrzut + (średnia − średnia z pędem)", f"okres {period} min",
                          (f"momentum_mean_{suffix}",), second=f"tłumienie {damping}"),
            ]
    found += [
        Candidate("D4", "rozrzut + (średnia − średnia przez dwa pojemniki)", f"τ {tau} min", (f"double_mean_{tau}",))
        for tau in TAUS_MIN[1:]
    ]
    return found


def running_slope(values: np.ndarray, window_s: int) -> np.ndarray:
    count = len(values)
    half = window_s // 2
    missing = np.isnan(values)
    filled = np.where(missing, 0.0, values)
    index = np.arange(count, dtype=float)

    sums = np.concatenate([[0.0], np.cumsum(filled)])
    weighted = np.concatenate([[0.0], np.cumsum(filled * index)])
    gaps = np.concatenate([[0], np.cumsum(missing)])

    result = np.full(count, np.nan)
    centers = np.arange(half, count - half)
    low, high = centers - half, centers + half + 1
    offsets = np.arange(-half, half + 1, dtype=float)
    moment = (weighted[high] - weighted[low]) - centers * (sums[high] - sums[low])
    slope = moment / (offsets**2).sum() * 60
    result[centers] = np.where(gaps[high] - gaps[low] == 0, slope, np.nan)
    return result


def container(values: np.ndarray, taus: np.ndarray) -> np.ndarray:
    state = np.full(len(taus), np.nanmean(values[:INITIAL_MIN]))
    result = np.empty((len(values), len(taus)))
    for step, value in enumerate(values):
        state = state + (value - state) / taus
        result[step] = state
    return result


def momentum(values: np.ndarray, periods: np.ndarray, dampings: np.ndarray) -> np.ndarray:
    omega = 2 * np.pi / periods
    position = np.full(len(periods), np.nanmean(values[:INITIAL_MIN]))
    velocity = np.zeros(len(periods))
    step = 1 / MOMENTUM_SUBSTEPS

    result = np.empty((len(values), len(periods)))
    for index, value in enumerate(values):
        for _ in range(MOMENTUM_SUBSTEPS):
            velocity = velocity + (omega**2 * (value - position) - 2 * dampings * omega * velocity) * step
            position = position + velocity * step
        result[index] = position
    return result


def temperature_minutes(full_id: str) -> pd.DataFrame:
    connection = sqlite3.connect(f"file:{temperatures_path(full_id)}?mode=ro", uri=True)
    try:
        seconds = pd.read_sql_query("SELECT timestamp, mean, spread, max, range FROM temperatures", connection)
    finally:
        connection.close()

    seconds["minute"] = seconds["timestamp"].astype(np.int64) // 60
    for source in RATE_SOURCES:
        values = seconds[source].to_numpy()
        for window in RATE_WINDOWS_S:
            seconds[f"rate_{source}_{window}"] = running_slope(values, window)

    minutes = seconds.drop(columns="timestamp").groupby("minute").mean()
    minutes = minutes.reindex(np.arange(minutes.index.min(), minutes.index.max() + 1)).interpolate(limit_area="inside")
    minutes["maxdev"] = minutes["max"] - minutes["mean"]
    minutes = pd.concat([minutes, pd.DataFrame(dynamic_columns(minutes), index=minutes.index)], axis=1)
    return minutes.iloc[WARM_UP_MIN:]


def dynamic_columns(minutes: pd.DataFrame) -> dict[str, np.ndarray]:
    spread = minutes["spread"].to_numpy()
    mean = minutes["mean"].to_numpy()
    taus = np.array(TAUS_MIN, dtype=float)
    spread_memory = container(spread, taus)
    mean_memory = container(mean, taus)
    twice = np.column_stack([container(mean_memory[:, index], taus[index : index + 1])[:, 0] for index in range(len(taus))])

    columns: dict[str, np.ndarray] = {f"lag_spread_{lag}": minutes["spread"].shift(lag).to_numpy() for lag in LAGS_MIN}
    for index, tau in enumerate(TAUS_MIN):
        columns[f"ema_spread_{tau}"] = spread_memory[:, index]
        columns[f"lag_mean_{tau}"] = mean - mean_memory[:, index]
        columns[f"double_mean_{tau}"] = mean - twice[:, index]
    for tau in DIFFERENCE_TAUS_MIN:
        for window in DIFFERENCE_WINDOWS_MIN:
            columns[f"lag_mean_rate_{tau}_{window}"] = running_slope(columns[f"lag_mean_{tau}"], window) / 60

    grid = [(period, damping) for period in MOMENTUM_PERIODS_MIN for damping in MOMENTUM_DAMPINGS]
    periods = np.array([period for period, _ in grid], dtype=float)
    dampings = np.array([damping for _, damping in grid])
    spread_moved = momentum(spread, periods, dampings)
    mean_moved = momentum(mean, periods, dampings)
    for index, (period, damping) in enumerate(grid):
        columns[f"momentum_spread_{period}_{damping}"] = spread_moved[:, index]
        columns[f"momentum_mean_{period}_{damping}"] = mean - mean_moved[:, index]
    return columns


def weight_minutes(period: Period) -> pd.DataFrame:
    series = load(period)
    present = ~np.isnan(series.weight)
    fragment = np.cumsum(present & ~np.r_[False, present[:-1]])
    seconds = pd.DataFrame({"fragment": fragment, "minute": series.seconds // 60, "weight": series.weight})[present]

    grouped = seconds.groupby(["fragment", "minute"])["weight"]
    minutes = pd.DataFrame({"weight": grouped.median(), "count": grouped.size()}).reset_index()
    minutes = minutes[minutes["count"] >= MIN_SECONDS_IN_MINUTE].drop(columns="count")
    length = minutes.groupby("fragment")["minute"].transform("size")
    return minutes[length >= MIN_FRAGMENT_MINUTES]


def period_table(period: Period) -> tuple[pd.DataFrame, pd.DataFrame]:
    temperatures = temperature_minutes(period.full_id)
    feature_columns = sorted({column for candidate in candidates() for column in candidate.columns})
    table = weight_minutes(period).join(temperatures[feature_columns], on="minute", how="inner").dropna()

    moments = local_moments(table["minute"].to_numpy(dtype=float) * 60)
    table["local"] = moments.tz_localize(None)
    table["date"] = moments.date
    table["hour"] = moments.hour
    table["period"] = period.full_id
    return table.reset_index(drop=True), temperatures


def placebo_table(table: pd.DataFrame, temperatures: pd.DataFrame, shift: int, candidate: Candidate) -> pd.DataFrame:
    moved = temperatures[list(candidate.added)].reindex(table["minute"] - shift).to_numpy()
    placebo = table[KEEP_COLUMNS + candidate.columns].copy()
    for index, column in enumerate(candidate.added):
        placebo[column] = moved[:, index]
    return placebo.dropna(subset=list(candidate.added))


def centered(day: pd.DataFrame, columns: list[str]) -> np.ndarray:
    codes = day.groupby(["fragment", "date"], sort=False).ngroup().to_numpy()
    values = day[columns].to_numpy(dtype=float)
    counts = np.bincount(codes)
    means = np.column_stack([np.bincount(codes, weights=values[:, index]) / counts for index in range(len(columns))])
    return values - means[codes]


def fit(day: pd.DataFrame, candidate: Candidate) -> tuple[dict[str, float], np.ndarray]:
    values = centered(day, ["weight", *candidate.columns])
    target, features = values[:, 0], values[:, 1:]

    coefficients, *_ = np.linalg.lstsq(features, target, rcond=None)
    residual = target - features @ coefficients
    hours = day["hour"].to_numpy()
    afternoon = (hours >= AFTERNOON_HOURS[0]) & (hours < AFTERNOON_HOURS[1])
    morning = (hours >= MORNING_HOURS[0]) & (hours < MORNING_HOURS[1])
    two_or_more = features.shape[1] > 1

    result = {
        "r2": 1 - (residual**2).sum() / (target**2).sum(),
        "residual_std_kg": residual.std(),
        "coef_base": coefficients[0] if candidate.base else np.nan,
        "coef_added": coefficients[1] if candidate.base and two_or_more else coefficients[0],
        "coef_third": coefficients[2] if len(coefficients) > 2 else np.nan,
        "regressor_r": max_correlation(features) if two_or_more else np.nan,
        "partial_r": partial_correlation(target, features[:, 0], features[:, 1]) if candidate.base and features.shape[1] == 2 else np.nan,
        "asymmetry_kg": residual[afternoon].mean() - residual[morning].mean() if afternoon.any() and morning.any() else np.nan,
    }
    return result, residual


def max_correlation(features: np.ndarray) -> float:
    matrix = np.corrcoef(features.T)
    upper = matrix[np.triu_indices_from(matrix, k=1)]
    return float(upper[np.argmax(np.abs(upper))])


def partial_correlation(target: np.ndarray, control: np.ndarray, candidate: np.ndarray) -> float:
    def without_control(values: np.ndarray) -> np.ndarray:
        return values - control * (control @ values) / (control @ control)

    return float(np.corrcoef(without_control(target), without_control(candidate))[0, 1])


def model_curve(day: pd.DataFrame, candidate: Candidate) -> pd.Series:
    _, residual = fit(day, candidate)
    return day["weight"] - residual


def subsets(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    daytime = (table["hour"] >= DAYTIME_HOURS[0]) & (table["hour"] < DAYTIME_HOURS[1])
    return {WHOLE_DAY: table, DAYTIME: table[daytime]}


def day_results(table: pd.DataFrame, temperatures: pd.DataFrame) -> pd.DataFrame:
    counts = table.groupby("date").size()
    dates = set(counts[counts >= MIN_DAY_MINUTES].index)
    days = {
        (subset, date): day for subset, part in subsets(table).items() for date, day in part.groupby("date") if date in dates
    }

    rows = []
    for candidate in candidates():
        moved = [placebo_table(table, temperatures, shift, candidate) for shift in PLACEBO_SHIFTS_MIN]
        moved_days = [
            {(subset, date): day for subset, part in subsets(placebo).items() for date, day in part.groupby("date")}
            for placebo in moved
        ]
        for (subset, date), day in days.items():
            result, _ = fit(day, candidate)
            placebo = [fit(other[(subset, date)], candidate)[0]["r2"] for other in moved_days
                       if (subset, date) in other and len(other[(subset, date)]) >= MIN_DAY_MINUTES / 2]
            info = {
                "period": day["period"].iloc[0], "date": date, "subset": subset, "minutes": len(day),
                "spread_max_c": day["spread"].max(), "group": candidate.group, "name": candidate.name,
                "parameter": candidate.parameter, "first": candidate.first, "second": candidate.second,
            }
            rows.append(info | result | {"placebo_r2": float(np.mean(placebo)) if placebo else np.nan})
    return pd.DataFrame(rows)


def compute(periods: list[Period]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    tables, results = {}, []
    for period in periods:
        table, temperatures = period_table(period)
        tables[period.full_id] = table
        results.append(day_results(table, temperatures))
    return tables, pd.concat(results, ignore_index=True)


def with_gains(results: pd.DataFrame) -> pd.DataFrame:
    keys = ["period", "date", "subset"]
    base = results[(results["group"] == "A") & (results["name"] == "rozrzut")].set_index(keys)
    joined = results.join(base["r2"].rename("spread_r2"), on=keys).join(base["residual_std_kg"].rename("spread_residual_kg"), on=keys)
    return joined.assign(gain=joined["r2"] - joined["spread_r2"], over_placebo=joined["r2"] - joined["placebo_r2"])


def sunny_days(results: pd.DataFrame) -> pd.DataFrame:
    return with_gains(results[results["spread_max_c"] >= SUNNY_SPREAD_C])


def summary(results: pd.DataFrame) -> pd.DataFrame:
    sunny = sunny_days(results)
    keys = ["group", "name", "parameter", "first", "second", "subset"]
    medians = sunny.groupby(keys, sort=False)[
        ["r2", "gain", "over_placebo", "residual_std_kg", "asymmetry_kg", "regressor_r", "coef_base", "coef_added", "coef_third"]
    ].median()
    medians["days"] = sunny.groupby(keys, sort=False).size()
    return medians.reset_index()
