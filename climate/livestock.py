"""Heat stress of farm animals: the temperature-humidity index (THI) and its limits for each species.

The index and the limits belong together. They are those of Thornton and others (2021, Global Change Biology 27, 5762-5772,
doi:10.1111/gcb.15825): equation 1 (after Thom 1959) with the DAILY MEAN temperature and relative humidity, and the limits of their table 1,
which name the study behind each row. Limits of other formulas, or limits for the hottest hour, can not be mixed with them.
"""
from __future__ import annotations

import numpy as np

SOURCE = "Thornton and others 2021, table 1"
LEVELS = ("moderate", "high", "extreme")
# species: THI from which the stress is moderate, high and extreme
LIMITS = {"Dairy cattle": (72, 79, 89), "Beef cattle": (72, 82, 94), "Goats": (70, 79, 89), "Sheep": (72, 78, 90), "Pigs": (75, 79, 84), "Poultry": (73, 81, 85)}
NOT_COVERED = "camels, donkeys and horses"


def thi(t, rh):
    """Temperature-humidity index from the temperature (degC) and the relative humidity (%)."""
    return 0.8 * t + rh / 100 * (t - 14.3) + 46.4


def daily(tasmax, tasmin, vp):
    """The index of a day. Mean temperature: middle of the highest and the lowest. Humidity: mean vapour pressure over saturation at that temperature."""
    from .methods import saturation
    t = (tasmax + tasmin) / 2
    return thi(t, np.clip(100 * vp / saturation(t), 0, 100))


def index_of(limit: int) -> str:
    """The indicator that counts the days from a limit on."""
    return f"THI{limit}"


def species_of(limit: int, level: str) -> list[str]:
    return [s for s, q in LIMITS.items() if q[LEVELS.index(level)] == limit]
