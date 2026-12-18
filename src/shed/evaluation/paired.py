"""Exact task-level paired bootstrap intervals and swap tests from the paper."""

import math

import numpy as np


def null_or_boot(v, flip):
    if flip:
        p = np.ones(1)
        for a in abs(v):
            if a:
                p = (np.pad(p, (2 * a, 0)) + np.pad(p, (0, 2 * a))) * 0.5
        return np.arange(len(p)) - abs(v).sum(), p
    # n independent draws with replacement of the whole paired task difference.
    m = v.min()
    unit = np.bincount(v - m) / len(v)
    p = np.ones(1)
    for _ in range(len(v)):
        p = np.convolve(p, unit)
    return np.arange(len(p)) + m * len(v), p


def estimate(v, den=1):
    s = 100 / (len(v) * den)
    x, p = null_or_boot(v, False)
    bounds = x[np.searchsorted(p.cumsum(), [0.025, 0.975])] * s
    u, q = null_or_boot(v, True)
    prob = q[abs(u) >= abs(v.sum())].sum()
    return [v.sum() * s, *bounds, min(1.0, prob)]


def tau_est(tau, j):
    # Domains have unequal weights per task. Combine the two 114-task domains
    # after resampling each separately, and use an integer grid for all means.
    delta = [r[j] - r[0] for r in tau]
    lcm = math.lcm(*(len(r) for r in delta))
    wt = [lcm // len(r) for r in delta]
    num = sum(r.sum() * f for r, f in zip(delta, wt))
    scale = 100 / (16 * lcm)

    def cdf(flip):
        (a, p), (b, q), (c, r), (f, w) = [null_or_boot(v, flip) for v in delta]
        x = np.arange(b[0] + c[0], b[-1] + c[-1] + 1) * wt[1]
        u = np.add.outer(a * wt[0], x).ravel()
        v = np.outer(p, np.convolve(q, r)).ravel()
        cum = np.r_[0, w.cumsum()]
        return lambda t: np.sum(v * cum[np.searchsorted(f * wt[3], t - u, side="right")])

    F = cdf(False)

    def quantile(prob):
        a, b = -16 * lcm - 1, 16 * lcm
        while b - a > 1:
            t = (a + b) // 2
            if F(t) < prob:
                a = t
            else:
                b = t
        return b * scale

    return [
        num * scale,
        quantile(0.025),
        quantile(0.975),
        min(1.0, 2 * cdf(True)(-abs(num))),
    ]


def adjust(group):
    p = np.array([r[-1] for r in group.values()])
    idx = p.argsort()
    adj = np.empty_like(p)
    adj[idx] = np.minimum(1.0, np.maximum.accumulate(p[idx] * np.arange(len(p), 0, -1)))
    for a, v in zip(group.values(), adj):
        a.append(v)


def comparisons(tau, bf, tb):
    suite, backend = {}, {}
    for j, keep in enumerate((192, 128, 96), 1):
        suite[f"tau3_{keep}"] = tau_est(tau, j)
        suite[f"memory_{keep}"] = estimate(bf[:, j].sum(0) - bf[:, 0].sum(0), 3)
        suite[f"terminal_{keep}"] = estimate(tb[j] - tb[0], 5)
        delta = bf[:, j] - bf[:, 0]
        for a, b in [(2, 0), (2, 1), (0, 1)]:
            backend[f"{keep}_{a}-{b}"] = estimate(delta[a] - delta[b])
    adjust(suite)
    adjust(backend)
    return dict(
        fields=["difference_pp", "low95", "high95", "p", "holm_p"],
        suites=suite,
        memory_contrasts=backend,
    )
