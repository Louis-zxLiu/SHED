"""Paired bootstrap intervals and within-task randomization tests."""

import math
from collections import Counter

import numpy as np


def _sum_distribution(differences, *, randomize):
    """Return the minimum sum and its discrete probability mass on an integer grid."""
    if randomize:
        # All sign assignments within one absolute difference give a binomial law.
        mass = np.array([1.0])
        low = 0
        for step, n in Counter(abs(int(x)) for x in differences if x).items():
            kernel = np.zeros(2 * step * n + 1)
            kernel[:: 2 * step] = [math.comb(n, i) / 2**n for i in range(n + 1)]
            mass = np.convolve(mass, kernel)
            low -= step * n
        return low, mass

    # A bootstrap sum is the n-fold convolution of the empirical distribution.
    low = int(min(differences))
    n = len(differences)
    draw = np.bincount(differences - low) / n
    mass = np.array([1.0])
    for _ in range(n):
        mass = np.convolve(mass, draw)
    return n * low, mass


def _cdf(strata, weights, *, randomize):
    # Domains with the same size have the same weight. Combine their *sums*
    # after resampling separately so that every domain retains its sample size.
    grouped = {}
    for values, weight in zip(strata, weights, strict=True):
        low, pmf = _sum_distribution(values, randomize=randomize)
        offset, previous = grouped.get(weight, (0, [1.0]))
        grouped[weight] = offset + low, np.convolve(previous, pmf)

    # Integrate the widest distribution via prefix sums. The other two grids
    # are small even when the least common denominator of the rates is large.
    last = max(grouped, key=lambda k: len(grouped[k][1]))
    start, pmf = grouped.pop(last)
    cumulative = np.concatenate(([0.0], pmf.cumsum()))
    points = np.array([0])
    probabilities = np.array([1.0])
    for weight, (offset, mass) in grouped.items():
        points = (points[:, None] + weight * (offset + np.arange(len(mass)))).ravel()
        probabilities = (probabilities[:, None] * mass).ravel()

    def cdf(bound):
        count = (bound - points) // last - start + 1
        return float(np.sum(probabilities * cumulative[count.clip(0, len(pmf))]))

    return cdf


def estimate(*strata, trials=1):
    """Compare aligned task success counts, weighting each stratum equally.

    Return the difference in percentage points, the 95% bootstrap percentile
    limits and the two-sided probability under within-task label swaps.
    """
    if type(trials) is not int or trials <= 0 or not strata:
        raise ValueError("Provide paired differences and a positive trial count")
    strata = tuple(np.asarray(x) for x in strata)
    for d in strata:
        if d.ndim != 1 or not d.size or d.dtype.kind not in "iu":
            raise ValueError("Expected one nonempty integer vector per stratum")
        if int(d.min()) < -trials or int(d.max()) > trials:
            raise ValueError("A success-count difference exceeds the number of trials")
    strata = tuple(d.astype(np.int64, copy=False) for d in strata)
    common = math.lcm(*(len(x) for x in strata))
    weights = [common // len(x) for x in strata]
    total = sum(w * int(d.sum()) for w, d in zip(weights, strata, strict=True))
    scale = 100 / (common * len(strata) * trials)
    bootstrap = _cdf(strata, weights, randomize=False)
    null = _cdf(strata, weights, randomize=True)

    def percentile(q):
        lower = sum(w * len(d) * int(d.min()) for w, d in zip(weights, strata, strict=True))
        upper = sum(w * len(d) * int(d.max()) for w, d in zip(weights, strata, strict=True))
        while lower < upper:
            mid = (lower + upper) // 2
            if bootstrap(mid) >= q:
                upper = mid
            else:
                lower = mid + 1
        return lower * scale

    p = min(1.0, 2 * null(-abs(total)))
    return [scale * total, percentile(0.025), percentile(0.975), p]


def adjust(group):
    """Append a Holm-adjusted p-value to each estimate in a mapping."""
    ceiling = 0.0
    for rank, row in enumerate(sorted(group.values(), key=lambda x: x[3])):
        ceiling = max(ceiling, (len(group) - rank) * row[3])
        row.append(min(1.0, ceiling))
