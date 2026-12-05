import numpy as np
import pytest

from dms_analysis.temperatures.candidates import running_slope
from dms_analysis.temperatures.windows import KERNELS, gauss, plain, slope


@pytest.mark.parametrize("kernel", KERNELS, ids=lambda kernel: kernel.name)
def test_kernel_gives_exact_slope_of_line_and_zero_for_constant(kernel) -> None:
    seconds = np.arange(600, dtype=float)

    line = slope(5.0 + 0.01 * seconds, kernel)
    constant = slope(np.full(600, 7.0), kernel)

    inside = ~np.isnan(line)
    assert np.allclose(line[inside], 0.6)
    assert np.allclose(constant[inside], 0.0)


def test_slope_is_centered_on_its_second() -> None:
    values = np.zeros(400)
    values[200:] = 1.0

    rate = slope(values, gauss(14))

    assert np.nanargmax(rate) in (199, 200)
    assert np.isnan(rate[: gauss(14).reach]).all()


def test_matched_gaussian_has_plain_window_white_noise() -> None:
    for window, sigma in ((30, 7), (60, 14), (90, 20), (120, 27)):
        assert gauss(sigma).white_noise_gain == pytest.approx(plain(window).white_noise_gain, rel=0.06)


def test_running_slope_matches_window_slope_and_skips_gaps() -> None:
    values = np.cumsum(np.random.default_rng(1).normal(size=3000))
    values[1000] = np.nan

    for window in (30, 120, 600):
        assert np.allclose(running_slope(values, window), slope(values, plain(window)), equal_nan=True, atol=1e-6)
