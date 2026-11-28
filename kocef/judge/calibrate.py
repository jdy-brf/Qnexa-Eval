"""P5.2 — 보정: 원 점수(4차원 집계)는 순서 정보다. 앵커로 도메인별 isotonic/Platt 보정을 학습한다.
보정은 순서(AUC)를 바꾸지 않는다. 도메인 간 절대 점수를 직접 비교하지 않는다.

보정 파라미터(JSON)는 공개 패키지에 들어간다: {domain: {"method": "platt", "a":..., "b":...} | {"method": "isotonic", "x":[...], "y":[...]}}
"""
from __future__ import annotations

import numpy as np


def fit_platt(s, y):
    from sklearn.linear_model import LogisticRegression
    s = np.asarray(s, float).reshape(-1, 1)
    lr = LogisticRegression(C=1e4, max_iter=1000).fit(s, np.asarray(y))
    return {"method": "platt", "a": float(lr.coef_[0][0]), "b": float(lr.intercept_[0]), "n": int(len(y))}


def fit_isotonic(s, y):
    from sklearn.isotonic import IsotonicRegression
    ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(np.asarray(s, float), np.asarray(y, float))
    return {"method": "isotonic", "x": [float(v) for v in ir.X_thresholds_], "y": [float(v) for v in ir.y_thresholds_], "n": int(len(y))}


def fit(s, y, method="auto"):
    if method == "auto":
        method = "isotonic" if len(y) >= 300 else "platt"
    return fit_isotonic(s, y) if method == "isotonic" else fit_platt(s, y)


def apply(params, s):
    s = np.asarray(s, float)
    if params is None:
        return np.clip((s - 1) / 4, 0, 1)  # 미보정: 1~5 → 0~1 선형
    if params["method"] == "platt":
        return 1 / (1 + np.exp(-(params["a"] * s + params["b"])))
    return np.interp(s, params["x"], params["y"])
