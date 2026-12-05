import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from dms_analysis.data.catalog import Period
from dms_analysis.data.paths import temperatures_path
from dms_analysis.errors.fragments import free_intervals, local_moments, real_events
from dms_analysis.events.values import load_period_data

SENSORS = (1, 2, 3, 4)
GAUSS_REACH = 4
NIGHT_HOURS = (0, 4)
DAY_HOURS = (5, 22)
DETREND_WINDOW_S = 600
PEAK_SEPARATION_S = 600
PEAK_SEARCH_S = 60
PEAKS_PER_SENSOR = 20
WEIGHT_WINDOWS_S = (30, 60)
MAX_FILLED_WEIGHT_S = 2
MIN_DAY_SECONDS = 2 * 3600


@dataclass(frozen=True)
class Kernel:
    name: str
    offsets: np.ndarray
    weights: np.ndarray

    @property
    def reach(self) -> int:
        return int(np.abs(self.offsets).max())

    @property
    def white_noise_gain(self) -> float:
        return float(np.sqrt((self.weights**2).sum()) * 60)


def plain(window_s: int) -> Kernel:
    offsets = np.arange(window_s + 1) - window_s / 2
    return Kernel(f"prosta {window_s} s", offsets, offsets / (offsets**2).sum())


def gauss(sigma_s: float) -> Kernel:
    reach = int(np.ceil(GAUSS_REACH * sigma_s))
    offsets = np.arange(-reach, reach + 1, dtype=float)
    bell = np.exp(-(offsets**2) / (2 * sigma_s**2))
    return Kernel(f"gauss σ {sigma_s:g} s", offsets, offsets * bell / (offsets**2 * bell).sum())


KERNELS = (plain(30), gauss(7), plain(60), gauss(14), plain(90), gauss(20), plain(120), gauss(27))
REFERENCE = KERNELS[0]


def slope(values: np.ndarray, kernel: Kernel) -> np.ndarray:
    result = np.full(len(values), np.nan)
    size = len(kernel.weights)
    if len(values) >= size:
        windows = sliding_window_view(np.asarray(values, dtype=float), size)
        result[kernel.reach : kernel.reach + len(windows)] = windows @ kernel.weights * 60
    return result


@dataclass(frozen=True)
class PeriodSeries:
    full_id: str
    seconds: np.ndarray
    hours: np.ndarray
    dates: np.ndarray
    temperatures: pd.DataFrame
    weight: np.ndarray


def load(period: Period) -> PeriodSeries:
    connection = sqlite3.connect(f"file:{temperatures_path(period.full_id)}?mode=ro", uri=True)
    try:
        frame = pd.read_sql_query("SELECT timestamp, t1, t2, t3, t4, mean, spread FROM temperatures", connection)
    finally:
        connection.close()

    seconds = frame["timestamp"].to_numpy(dtype=np.int64)
    moments = local_moments(seconds.astype(float))
    return PeriodSeries(
        full_id=period.full_id,
        seconds=seconds,
        hours=moments.hour.to_numpy(),
        dates=np.array(moments.date),
        temperatures=frame.drop(columns="timestamp"),
        weight=free_weight(period, seconds),
    )


def free_weight(period: Period, seconds: np.ndarray) -> np.ndarray:
    data = load_period_data(period)
    rounded = np.round(data.weight.seconds).astype(np.int64)
    position = np.clip(np.searchsorted(seconds, rounded), 0, len(seconds) - 1)
    hit = seconds[position] == rounded

    grid = pd.Series(np.nan, index=np.arange(len(seconds)))
    grid.iloc[position[hit]] = data.weight.values[hit]
    grid = grid.interpolate(limit=MAX_FILLED_WEIGHT_S, limit_area="inside")

    free = np.zeros(len(seconds), dtype=bool)
    for start, end in free_intervals(data, real_events(data)):
        low, high = np.searchsorted(seconds, [start, end])
        free[low:high] = True
    return np.where(free, grid.to_numpy(), np.nan)


def night_metrics(series: PeriodSeries) -> pd.DataFrame:
    night = (series.hours >= NIGHT_HOURS[0]) & (series.hours < NIGHT_HOURS[1])
    rows = []
    for sensor in SENSORS:
        values = series.temperatures[f"t{sensor}"].to_numpy()
        trend = slope(values, plain(DETREND_WINDOW_S))
        rates = {kernel.name: slope(values, kernel) for kernel in KERNELS}
        valid = night & ~np.isnan(trend) & np.all([~np.isnan(rate) for rate in rates.values()], axis=0)
        consecutive = valid[1:] & valid[:-1]
        steps = int((np.diff(values)[consecutive] != 0).sum())

        for kernel in KERNELS:
            rate = rates[kernel.name]
            rows.append({
                "period": series.full_id,
                "sensor": sensor,
                "kernel": kernel.name,
                "seconds": int(valid.sum()),
                "steps": steps,
                "noise": float(np.std((rate - trend)[valid])),
                "jump_p99": float(np.percentile(np.abs(np.diff(rate))[consecutive], 99)),
            })
    return pd.DataFrame(rows)


def peaks(series: PeriodSeries) -> pd.DataFrame:
    day = (series.hours >= DAY_HOURS[0]) & (series.hours < DAY_HOURS[1])
    rows = []
    for sensor in SENSORS:
        values = series.temperatures[f"t{sensor}"].to_numpy()
        rates = {kernel.name: np.abs(slope(values, kernel)) for kernel in KERNELS}
        reference = np.where(day, rates[REFERENCE.name], np.nan)

        for rank, center in enumerate(top_peaks(reference), start=1):
            around = slice(max(center - PEAK_SEARCH_S, 0), center + PEAK_SEARCH_S + 1)
            if any(np.isnan(rates[kernel.name][around]).all() for kernel in KERNELS):
                continue

            row = {"period": series.full_id, "sensor": sensor, "rank": rank, "timestamp": int(series.seconds[center])}
            rows.append(row | {kernel.name: float(np.nanmax(rates[kernel.name][around])) for kernel in KERNELS})
    return pd.DataFrame(rows)


def top_peaks(values: np.ndarray) -> list[int]:
    order = np.argsort(np.nan_to_num(values, nan=-1.0))[::-1]
    chosen: list[int] = []
    for index in order:
        if np.isnan(values[index]) or len(chosen) == PEAKS_PER_SENSOR:
            break
        if all(abs(index - other) >= PEAK_SEPARATION_S for other in chosen):
            chosen.append(int(index))
    return chosen


def weight_agreement(series: PeriodSeries) -> pd.DataFrame:
    day = (series.hours >= DAY_HOURS[0]) & (series.hours < DAY_HOURS[1])
    features = {
        name: {kernel.name: slope(series.temperatures[name].to_numpy(), kernel) for kernel in KERNELS}
        for name in ("spread", "mean")
    }
    all_valid = np.all([~np.isnan(rate) for rates in features.values() for rate in rates.values()], axis=0)

    rows = []
    for window in WEIGHT_WINDOWS_S:
        weight_rate = slope(series.weight, plain(window))
        valid = day & all_valid & ~np.isnan(weight_rate)
        for date in np.unique(series.dates[valid]):
            inside = valid & (series.dates == date)
            if inside.sum() < MIN_DAY_SECONDS:
                continue
            for name, rates in features.items():
                for kernel in KERNELS:
                    rows.append({
                        "period": series.full_id,
                        "date": date,
                        "weight_window_s": window,
                        "feature": name,
                        "kernel": kernel.name,
                        "seconds": int(inside.sum()),
                        "r": float(np.corrcoef(weight_rate[inside], rates[kernel.name][inside])[0, 1]),
                    })
    return pd.DataFrame(rows)


def compare(periods: list[Period]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    nights, episodes, agreement = [], [], []
    for period in periods:
        series = load(period)
        nights.append(night_metrics(series))
        episodes.append(peaks(series))
        agreement.append(weight_agreement(series))
    return pd.concat(nights), pd.concat(episodes), pd.concat(agreement)
