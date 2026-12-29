"""Return levels and return periods of annual maxima and minima: generalised extreme value distribution fitted by L-moments (Hosking and Wallis 1997)."""
from __future__ import annotations

import numpy as np
from scipy.special import gamma

PERIODS = (2, 5, 10, 20, 50)        # years; beyond about twice the length of the record a level is guesswork
LEAST_YEARS = 30
MAXIMA, MINIMA = ("Rx1day", "Rx5day", "TXx", "TNx", "HIx", "WBx"), ("TXn", "TNn")


def fit(x):
    """GEV of each column (years, cells ...): location, scale, shape k (Hosking's sign: k < 0 has the heavy upper tail)."""
    s, n = np.sort(np.asarray(x, "float64"), 0), len(x)
    i = np.arange(n).reshape(-1, *[1] * (s.ndim - 1))
    b0, b1, b2 = s.mean(0), (i / (n - 1) * s).mean(0), (i * (i - 1) / ((n - 1) * (n - 2)) * s).mean(0)
    l2 = 2 * b1 - b0
    ok = l2 > 1e-9 * np.maximum(np.abs(b0), 1)
    with np.errstate(all="ignore"):
        t3 = (6 * b2 - 6 * b1 + b0) / np.where(ok, l2, 1)
        c = 2 / (3 + t3) - np.log(2) / np.log(3)
        k = 7.8590 * c + 2.9554 * c * c
        k = np.where(np.abs(k) < 1e-6, 1e-6, k)
        scale = l2 * k / ((1 - 2.0 ** -k) * gamma(1 + k))
        loc = b0 - scale * (1 - gamma(1 + k)) / k
    ok = ok & (np.abs(t3) < 1) & (k > -1) & (scale > 0)
    return tuple(np.where(ok, q, np.nan) for q in (loc, scale, k))


def level(par, years: float):
    """Value reached or passed on average once in `years` years."""
    loc, scale, k = par
    return loc + scale / k * (1 - (-np.log(1 - 1 / years)) ** k)


def period(par, x):
    """Return period in years of the value x."""
    loc, scale, k = par
    with np.errstate(all="ignore"):
        y = 1 - k * (x - loc) / scale
        p = np.where(y > 0, np.exp(-np.maximum(y, 1e-300) ** (1 / k)), np.where(k > 0, 1.0, 0.0))     # beyond the end of the distribution
        return np.where(np.isfinite(loc), 1 / np.maximum(1 - p, 1e-12), np.nan)


def analyse(x, periods=PERIODS, boot: int = 200, seed: int = 0, block: int = 1500, progress=None) -> dict:
    """Levels with 90 % limits from a parametric bootstrap, shape, and the correlation of the sorted data with the fitted quantiles. x: (year, cell)."""
    n, m = x.shape
    out = {k: np.full(m, np.nan) for k in ["shape", "fit_r"] + [f"level_{t}{s}" for t in periods for s in ("", "_low", "_high")]}
    par = fit(x)
    out["shape"] = par[2]
    quant = lambda p, u: p[0] + p[1] / p[2] * (1 - (-np.log(u)) ** p[2])
    u = ((np.arange(1, n + 1) - 0.44) / (n + 0.12))[:, None]
    s, q = np.sort(x, 0), quant(par, u)
    s, q = s - s.mean(0), q - q.mean(0)
    with np.errstate(all="ignore"):
        out["fit_r"] = (s * q).sum(0) / np.sqrt((s ** 2).sum(0) * (q ** 2).sum(0))
    for t in periods:
        out[f"level_{t}"] = level(par, t)
    rng, good = np.random.default_rng(seed), np.nonzero(np.isfinite(par[0]))[0]
    for a in range(0, len(good), block):
        c = good[a:a + block]
        some = fit(quant([p[c] for p in par], rng.uniform(1e-9, 1 - 1e-9, (n, boot, len(c)))))
        for t in periods:
            lo, hi = np.nanquantile(level(some, t), [0.05, 0.95], axis=0)
            out[f"level_{t}_low"][c], out[f"level_{t}_high"][c] = lo, hi
        if progress:
            progress(min(a + block, len(good)), len(good))
    return out
