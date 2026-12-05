from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from dms_analysis.data.catalog import Period
from dms_analysis.temperatures.candidates import (
    AFTERNOON_HOURS,
    MORNING_HOURS,
    PLACEBO_SHIFTS_MIN,
    WARM_UP_MIN,
    centered,
    container,
    running_slope,
    weight_minutes,
)
from dms_analysis.temperatures.phases import spread_minutes, sunny_dates
from dms_analysis.temperatures.windows import local_moments

BOUNDARIES_MIN = (5, 10, 30, 60, 120, 240)
EXTRA_SETS = ((5, 30, 120), (10, 60, 240))
C4_TAU_MIN = 90
D2_WINDOW_MIN = 60


@dataclass(frozen=True)
class BandSet:
    boundaries: tuple[int, ...]

    @property
    def name(self) -> str:
        if not self.boundaries:
            return "sam rozrzut"
        return f"{len(self.boundaries) + 1} pasma, granice {', '.join(str(boundary) for boundary in self.boundaries)} min"

    @property
    def columns(self) -> list[str]:
        return ["spread", *[f"smooth_{boundary}" for boundary in self.boundaries]]

    @property
    def added(self) -> list[str]:
        return self.columns[1:]

    def band_labels(self) -> list[str]:
        edges = ["1", *[str(boundary) for boundary in self.boundaries]]
        labels = [f"{low}–{high} min" for low, high in zip(edges, edges[1:], strict=False)]
        return [*labels, f"> {edges[-1]} min" if self.boundaries else "cały rozrzut"]

    def bands(self, table: pd.DataFrame) -> pd.DataFrame:
        smooth = [table[column] for column in self.columns]
        values = {label: smooth[index] - smooth[index + 1] for index, label in enumerate(self.band_labels()[:-1])}
        values[self.band_labels()[-1]] = smooth[-1]
        return pd.DataFrame(values, index=table.index)


SPREAD_ONLY = BandSet(())
C4 = "C4: rozrzut + (średnia − średnia z inercją), τ 90 min"
D2 = "D2: C4 + tempo zmian, τ 90 min, okno 60 min"
REFERENCES = {C4: ["spread", "lag_mean"], D2: ["spread", "lag_mean", "lag_mean_rate"]}


def band_sets() -> list[BandSet]:
    found = [SPREAD_ONLY]
    found += [BandSet((boundary,)) for boundary in BOUNDARIES_MIN]
    found += [BandSet(pair) for pair in combinations(BOUNDARIES_MIN, 2)]
    found += [BandSet(triple) for triple in EXTRA_SETS]
    return found


def temperature_table(full_id: str) -> pd.DataFrame:
    minutes = spread_minutes(full_id)
    for boundary in BOUNDARIES_MIN:
        minutes[f"smooth_{boundary}"] = minutes["spread"].rolling(boundary, center=True, min_periods=boundary // 2 + 1).mean()
    mean = minutes["mean"].to_numpy()
    minutes["lag_mean"] = mean - container(mean, np.array([C4_TAU_MIN], dtype=float))[:, 0]
    minutes["lag_mean_rate"] = running_slope(minutes["lag_mean"].to_numpy(), D2_WINDOW_MIN) / 60
    return minutes.iloc[WARM_UP_MIN:]


def period_table(period: Period) -> tuple[pd.DataFrame, pd.DataFrame]:
    temperatures = temperature_table(period.full_id)
    table = weight_minutes(period).join(temperatures, on="minute", how="inner").dropna()
    moments = local_moments(table["minute"].to_numpy(dtype=float) * 60)
    table["local"] = moments.tz_localize(None)
    table["date"] = moments.date
    table["hour"] = moments.hour + moments.minute / 60
    table["period"] = period.full_id
    table["fragment"] = period.full_id + "#" + table["fragment"].astype(str)
    return table.reset_index(drop=True), temperatures


def solve(frame: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = centered(frame, ["weight", *columns])
    target, features = values[:, 0], values[:, 1:]
    coefficients, *_ = np.linalg.lstsq(features, target, rcond=None)
    return coefficients, target, features


def asymmetry(day: pd.DataFrame, residual: np.ndarray) -> float:
    hours = day["hour"].to_numpy()
    morning = (hours >= MORNING_HOURS[0]) & (hours < MORNING_HOURS[1])
    afternoon = (hours >= AFTERNOON_HOURS[0]) & (hours < AFTERNOON_HOURS[1])
    return residual[afternoon].mean() - residual[morning].mean() if morning.any() and afternoon.any() else np.nan


def partial_correlations(target: np.ndarray, bands: np.ndarray) -> list[float]:
    result = []
    for index in range(bands.shape[1]):
        others = np.delete(bands, index, axis=1)
        if others.shape[1] == 0:
            result.append(float(np.corrcoef(target, bands[:, index])[0, 1]))
            continue
        projection = others @ np.linalg.lstsq(others, np.column_stack([target, bands[:, index]]), rcond=None)[0]
        rest = np.column_stack([target, bands[:, index]]) - projection
        result.append(float(np.corrcoef(rest[:, 0], rest[:, 1])[0, 1]))
    return result


def day_fit(day: pd.DataFrame, band_set: BandSet) -> dict[str, object]:
    bands = band_set.bands(day)
    frame = pd.concat([day[["fragment", "date", "weight"]], bands], axis=1)
    labels = list(bands.columns)
    coefficients, target, features = solve(frame, labels)
    residual = target - features @ coefficients
    result: dict[str, object] = {
        "residual_std_kg": residual.std(),
        "r2": 1 - (residual**2).sum() / (target**2).sum(),
        "asymmetry_kg": asymmetry(day, residual),
        "max_band_r": max_band_correlation(features),
    }
    for label, coefficient, partial in zip(labels, coefficients, partial_correlations(target, features), strict=True):
        result[f"coef|{label}"] = coefficient
        result[f"partial|{label}"] = partial
    return result


def max_band_correlation(features: np.ndarray) -> float:
    if features.shape[1] < 2:
        return np.nan
    matrix = np.corrcoef(features.T)
    upper = matrix[np.triu_indices_from(matrix, k=1)]
    return float(upper[np.argmax(np.abs(upper))])


def residual_fit(day: pd.DataFrame, columns: list[str]) -> tuple[float, float, np.ndarray]:
    coefficients, target, features = solve(day, columns)
    residual = target - features @ coefficients
    return 1 - (residual**2).sum() / (target**2).sum(), residual.std(), residual


def placebo_r2(table: pd.DataFrame, temperatures: pd.DataFrame, day: pd.DataFrame, added: list[str], base: list[str]) -> float:
    values = []
    for shift in PLACEBO_SHIFTS_MIN:
        moved = day.copy()
        moved[added] = temperatures[added].reindex(day["minute"] - shift).to_numpy()
        moved = moved.dropna(subset=added)
        if len(moved) >= len(day) / 2:
            values.append(residual_fit(moved, base + added)[0])
    return float(np.mean(values)) if values else np.nan


def models() -> dict[str, list[str]]:
    found = {band_set.name: band_set.columns for band_set in band_sets()}
    return found | REFERENCES


def day_results(table: pd.DataFrame, temperatures: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for date in sunny_dates(table):
        day = table[table["date"] == date]
        info = {"period": day["period"].iloc[0], "date": date, "minutes": len(day)}
        for band_set in band_sets():
            row = info | {"model": band_set.name, "kind": len(band_set.boundaries) + 1} | day_fit(day, band_set)
            if band_set.added:
                row["placebo_r2"] = placebo_r2(table, temperatures, day, band_set.added, ["spread"])
            rows.append(row)
        for name, columns in REFERENCES.items():
            r2, residual_std, residual = residual_fit(day, columns)
            rows.append(info | {
                "model": name, "kind": 0, "r2": r2, "residual_std_kg": residual_std, "asymmetry_kg": asymmetry(day, residual),
                "placebo_r2": placebo_r2(table, temperatures, day, columns[1:], ["spread"]),
            })
    return pd.DataFrame(rows)


def leave_one_day_out(days: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for (period, date), held in days.groupby(["period", "date"]):
        rest = days[(days["date"] != date)]
        coefficients, _, _ = solve(rest, columns)
        values = centered(held, ["weight", *columns])
        residual = values[:, 0] - values[:, 1:] @ coefficients
        rows.append({"period": period, "date": date, "loo_residual_std_kg": residual.std()})
    return pd.DataFrame(rows)


def compute(periods: list[Period]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    tables, results, sunny = {}, [], []
    for period in periods:
        table, temperatures = period_table(period)
        tables[period.full_id] = table
        results.append(day_results(table, temperatures))
        sunny.append(table[table["date"].isin(sunny_dates(table))])
    days = pd.concat(sunny, ignore_index=True)
    loo = pd.concat([leave_one_day_out(days, columns).assign(model=name) for name, columns in models().items()], ignore_index=True)
    return tables, pd.concat(results, ignore_index=True), loo


def summary(results: pd.DataFrame, loo: pd.DataFrame) -> pd.DataFrame:
    spread = results[results["model"] == SPREAD_ONLY.name].set_index(["period", "date"])["r2"]
    joined = results.join(spread.rename("spread_r2"), on=["period", "date"])
    joined["gain"] = joined["r2"] - joined["spread_r2"]
    joined["over_placebo"] = joined["r2"] - joined["placebo_r2"]
    medians = joined.groupby("model", sort=False)[["residual_std_kg", "r2", "gain", "over_placebo", "asymmetry_kg"]].median()
    medians["loo_residual_std_kg"] = loo.groupby("model", sort=False)["loo_residual_std_kg"].median()
    medians["kind"] = joined.groupby("model", sort=False)["kind"].first()
    return medians.reset_index()
