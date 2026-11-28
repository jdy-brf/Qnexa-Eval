"""채점·지표 — AUC, 순위 상관, 부트스트랩 신뢰구간, Krippendorff α(순서형), ECE·Brier, 부분 상관."""
from __future__ import annotations

import numpy as np
from scipy import stats


def auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if len(set(y.tolist())) < 2:
        return float("nan")
    r = stats.rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(a, b):
    if len(a) < 3:
        return float("nan")
    return float(stats.spearmanr(a, b).statistic)


def bootstrap_ci(fn, *arrays, n=1000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    N = len(arrays[0])
    vals = []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        try:
            v = fn(*[a[idx] for a in arrays])
        except Exception:
            continue
        if v == v:
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))


def krippendorff_alpha_ordinal(ratings):
    """ratings: (평가자 수, 항목 수) 배열, 결측은 np.nan. 순서형 거리."""
    R = np.asarray(ratings, dtype=float)
    vals = np.unique(R[~np.isnan(R)])
    if len(vals) < 2:
        return float("nan")
    idx = {v: i for i, v in enumerate(vals)}
    K = len(vals)
    o = np.zeros((K, K))
    for j in range(R.shape[1]):
        col = R[:, j][~np.isnan(R[:, j])]
        m = len(col)
        if m < 2:
            continue
        for a in range(m):
            for b in range(m):
                if a != b:
                    o[idx[col[a]], idx[col[b]]] += 1.0 / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")
    d = np.zeros((K, K))
    for c in range(K):
        for k in range(K):
            lo, hi = min(c, k), max(c, k)
            d[c, k] = (n_c[lo:hi + 1].sum() - (n_c[c] + n_c[k]) / 2) ** 2
    Do = (o * d).sum() / n
    De = (np.outer(n_c, n_c) * d).sum() / (n * (n - 1))
    return float(1 - Do / De) if De > 0 else float("nan")


def ece(y, p, bins=10):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def brier(y, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def partial_spearman(x, y, groups):
    """그룹(도메인·기관) 효과를 통제한 순위 상관 — 그룹 안에서 순위를 표준화한 뒤 상관."""
    x, y, g = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    xr, yr = np.zeros_like(x), np.zeros_like(y)
    for gg in np.unique(g):
        m = g == gg
        if m.sum() < 3:
            continue
        a, b = stats.rankdata(x[m]), stats.rankdata(y[m])
        xr[m] = (a - a.mean()) / (a.std() + 1e-9)
        yr[m] = (b - b.mean()) / (b.std() + 1e-9)
    return float(np.corrcoef(xr, yr)[0, 1])


def within_group_auc(y, s, groups):
    """그룹별 AUC의 표본 가중 평균(도메인 효과 통제)."""
    y, s, g = np.asarray(y), np.asarray(s, float), np.asarray(groups)
    tot, w = 0.0, 0
    for gg in np.unique(g):
        m = g == gg
        if len(set(y[m].tolist())) < 2:
            continue
        tot += auc(y[m], s[m]) * m.sum()
        w += m.sum()
    return float(tot / w) if w else float("nan")
