"""Median and interquartile spread.

Percentiles use the linear method (Hyndman-Fan type 7): the same rule NumPy
uses by default. For an even count the median is the mean of the two central
values. Spread is the 75th percentile minus the 25th percentile. One sample
has a spread of zero.
"""

from __future__ import annotations

import math


def percentile(values: list[float], pct: float) -> float:
    if not values:
        raise ValueError("percentile of an empty sample")
    if pct < 0 or pct > 100:
        raise ValueError("percentile must be between 0 and 100")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def median(values: list[float]) -> float:
    return percentile(values, 50)


def summarize(values: list[float | None]) -> dict | None:
    """Summarize a metric. None if every value is missing."""
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return None
    q1 = percentile(numbers, 25)
    q3 = percentile(numbers, 75)
    return {
        "n": len(numbers),
        "median": _round(median(numbers)),
        "spread": _round(q3 - q1),
        "min": _round(min(numbers)),
        "max": _round(max(numbers)),
        "q1": _round(q1),
        "q3": _round(q3),
    }


def _round(value: float) -> float | int:
    rounded = round(float(value), 6)
    if rounded == 0:
        return 0.0
    if float(rounded).is_integer():
        return int(rounded)
    return rounded
