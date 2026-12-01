"""Bootstrap intervals over evaluation tasks, as reported in the paper."""

import math
import random
from collections.abc import Callable, Sequence
from decimal import ROUND_HALF_UP, Decimal
from statistics import fmean

BOOTSTRAP_SAMPLES = 10_000
SEED = 42


def round1(value: float) -> float:
    """Round half up to one decimal, as in the paper tables."""
    return float(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def percentile(sorted_values: Sequence[float], probability: float) -> float:
    position = probability * (len(sorted_values) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    fraction = position - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def half_width(rows: Sequence, statistic: Callable[[Sequence], float]) -> float:
    """Half-width of the 95% percentile bootstrap interval of a statistic over tasks."""
    rng = random.Random(SEED)
    n = len(rows)
    values = sorted(statistic([rows[rng.randrange(n)] for _ in range(n)]) for _ in range(BOOTSTRAP_SAMPLES))
    return round1(round((percentile(values, 0.975) - percentile(values, 0.025)) / 2, 9))


def paired_difference(pairs: Sequence[tuple[float, float]]) -> tuple[float, tuple[float, float]]:
    """Mean of (second - first) over tasks with a paired 95% bootstrap interval."""
    rng = random.Random(SEED)
    n = len(pairs)
    observed = fmean(b - a for a, b in pairs)
    samples = sorted(
        fmean(pairs[i][1] - pairs[i][0] for i in (rng.randrange(n) for _ in range(n)))
        for _ in range(BOOTSTRAP_SAMPLES)
    )
    return observed, (percentile(samples, 0.025), percentile(samples, 0.975))
