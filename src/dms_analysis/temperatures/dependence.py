import numpy as np
import pandas as pd

from dms_analysis.data.catalog import Period
from dms_analysis.temperatures.windows import PeriodSeries, load, local_moments, plain, slope

RATE_WINDOWS_S = (30, 60, 120, 300, 600, 1200, 1800, 3600)
MIN_SECONDS_IN_MINUTE = 50
MIN_FRAGMENT_MINUTES = 60
MIN_DAY_MINUTES = 6 * 60
SPREAD_ONLY = 0
DAY_MINUTES = 24 * 60
PLACEBO_SHIFTS_MIN = (-DAY_MINUTES, DAY_MINUTES)


def minute_table(series: PeriodSeries) -> pd.DataFrame:
    weight = series.weight
    present = ~np.isnan(weight)
    fragment = np.cumsum(present & ~np.r_[False, present[:-1]])

    seconds = pd.DataFrame({
        "minute": series.seconds // 60,
        "fragment": np.where(present, fragment, 0),
        "weight": weight,
        "spread": series.temperatures["spread"].to_numpy(),
    })
    mean = series.temperatures["mean"].to_numpy()
    for window in RATE_WINDOWS_S:
        seconds[f"rate_{window}"] = slope(mean, plain(window))

    seconds = seconds[present]
    grouped = seconds.groupby(["fragment", "minute"])
    minutes = grouped.median()[["weight"]].join(grouped.mean().drop(columns="weight")).join(grouped.size().rename("count"))
    minutes = minutes[minutes["count"] >= MIN_SECONDS_IN_MINUTE].dropna().reset_index()

    length = minutes.groupby("fragment")["minute"].transform("size")
    minutes = minutes[length >= MIN_FRAGMENT_MINUTES].copy()
    moments = local_moments(minutes["minute"].to_numpy(dtype=float) * 60)
    minutes["local"] = moments.tz_localize(None)
    minutes["date"] = moments.date
    return minutes.drop(columns="count").reset_index(drop=True)


def demeaned(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    groups = frame.groupby(["fragment", "date"])[columns]
    return frame[columns] - groups.transform("mean")


def fit(day: pd.DataFrame, window_s: int) -> dict[str, object]:
    names = ["spread"] if window_s == SPREAD_ONLY else ["spread", f"rate_{window_s}"]
    centered = demeaned(day, ["weight", *names])
    target = centered["weight"].to_numpy()
    features = centered[names].to_numpy()

    coefficients, *_ = np.linalg.lstsq(features, target, rcond=None)
    residual = target - features @ coefficients
    result: dict[str, object] = {
        "window_s": window_s,
        "spread_kg_per_c": coefficients[0],
        "rate_kg_per_c_min": coefficients[1] if len(coefficients) > 1 else np.nan,
        "residual_std_kg": residual.std(),
        "r2": 1 - (residual**2).sum() / (target**2).sum(),
        "partial_r": np.nan,
    }
    if window_s != SPREAD_ONLY:
        result["partial_r"] = partial_correlation(target, features[:, 0], features[:, 1])
    return result


def partial_correlation(target: np.ndarray, control: np.ndarray, candidate: np.ndarray) -> float:
    def without_control(values: np.ndarray) -> np.ndarray:
        return values - control * (control @ values) / (control @ control)

    return float(np.corrcoef(without_control(target), without_control(candidate))[0, 1])


def fitted(day: pd.DataFrame, window_s: int) -> pd.DataFrame:
    names = ["spread"] if window_s == SPREAD_ONLY else ["spread", f"rate_{window_s}"]
    centered = demeaned(day, ["weight", *names])
    coefficients, *_ = np.linalg.lstsq(centered[names].to_numpy(), centered["weight"].to_numpy(), rcond=None)
    level = day["weight"] - centered["weight"]
    model = level + centered[names].to_numpy() @ coefficients
    return day.assign(model=model, residual=day["weight"] - model)


def day_fits(minutes: pd.DataFrame, full_id: str) -> pd.DataFrame:
    rows = []
    for date, day in minutes.groupby("date"):
        if len(day) < MIN_DAY_MINUTES:
            continue
        weight_std = demeaned(day, ["weight"])["weight"].std(ddof=0)
        for window in (SPREAD_ONLY, *RATE_WINDOWS_S):
            rows.append({"period": full_id, "date": date, "minutes": len(day), "weight_std_kg": weight_std} | fit(day, window))
    return pd.DataFrame(rows)


def shifted_rates(minutes: pd.DataFrame, shift_minutes: int) -> pd.DataFrame:
    rates = [f"rate_{window}" for window in RATE_WINDOWS_S]
    source = minutes[["minute", *rates]].drop_duplicates("minute").assign(minute=lambda frame: frame["minute"] - shift_minutes)
    return minutes.drop(columns=rates).merge(source, on="minute", how="inner")


def placebo_fits(minutes: pd.DataFrame, full_id: str) -> pd.DataFrame:
    fits = []
    for shift in PLACEBO_SHIFTS_MIN:
        moved = day_fits(shifted_rates(minutes, shift), full_id)
        fits.append(moved[moved["window_s"] != SPREAD_ONLY].assign(shift_min=shift))
    return pd.concat(fits, ignore_index=True)


def compute(periods: list[Period]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    tables, fits, placebos = {}, [], []
    for period in periods:
        minutes = minute_table(load(period))
        tables[period.full_id] = minutes
        fits.append(day_fits(minutes, period.full_id))
        placebos.append(placebo_fits(minutes, period.full_id))
    return tables, pd.concat(fits, ignore_index=True), pd.concat(placebos, ignore_index=True)
