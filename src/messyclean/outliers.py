"""Tek değişkenli ve çok değişkenli aykırı değer tespiti."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

METHODS = ("iqr", "zscore", "robust_z", "log_robust_z", "isolation_forest")


def detect_outliers(data: pd.Series | pd.DataFrame, method: str = "robust_z", threshold: float | None = None,
                    contamination: float | str = "auto", seed: int = 0) -> pd.Series:
    """True = aykırı. NaN değerler aykırı sayılmaz.

    * ``iqr``: Tukey çitleri, Q1 − k·IQR / Q3 + k·IQR (k varsayılan 1,5)
    * ``zscore``: |x − ort| / std > t (varsayılan 3). Aykırı değerler ortalama ve std'yi kendileri şişirdiği için
      büyük hatalarda kör kalabilir ("maskeleme")
    * ``robust_z``: |x − medyan| / (1,4826·MAD) > t (varsayılan 3,5; Iglewicz–Hoaglin)
    * ``log_robust_z``: robust_z'nin log ölçeğinde hali; sağa çarpık pozitif değişkenler (fiyat, ağırlık) için
    * ``isolation_forest``: çok değişkenli; DataFrame verilirse tüm sayısal sütunlar birlikte kullanılır
    """
    if method == "isolation_forest":
        X = data.to_frame() if isinstance(data, pd.Series) else data
        X = X.select_dtypes("number")
        ok = X.notna().all(axis=1)
        flag = pd.Series(False, index=X.index)
        if ok.sum() > 10:
            m = IsolationForest(contamination=contamination, random_state=seed, n_estimators=200)
            flag[ok] = m.fit_predict(X[ok]) == -1
        return flag
    if isinstance(data, pd.DataFrame):
        return pd.concat([detect_outliers(data[c], method, threshold) for c in data.select_dtypes("number")], axis=1).any(axis=1)
    x = data.astype(float)
    if method == "log_robust_z":
        x = np.log(x.where(x > 0))
        method = "robust_z"
    if method == "iqr":
        k = threshold or 1.5
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        flag = (x < q1 - k * iqr) | (x > q3 + k * iqr)
    elif method == "zscore":
        flag = ((x - x.mean()) / x.std()).abs() > (threshold or 3)
    elif method == "robust_z":
        med = x.median()
        mad = 1.4826 * (x - med).abs().median()
        flag = ((x - med) / mad).abs() > (threshold or 3.5) if mad > 0 else pd.Series(False, index=x.index)
    else:
        raise ValueError(f"bilinmeyen yöntem: {method}")
    return flag.fillna(False).astype(bool) if hasattr(flag, "fillna") else flag


def winsorize(s: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    lo, hi = s.quantile([lower, upper])
    return s.clip(lo, hi)
