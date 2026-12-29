"""Temiz veriye bilinen hatalar enjekte etme (kıyaslama deneyleri için).

Her fonksiyon bozulmuş veriyi ve hangi hücrelerin bozulduğunu gösteren maskeyi döndürür; böylece temizlik
yöntemlerinin başarısı gerçek değerlerle ölçülebilir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _logistic_prob(score: np.ndarray, rate: float) -> np.ndarray:
    """Skora göre artan eksiklik olasılığı; ortalaması tam ``rate`` olacak şekilde kaydırılmış lojistik."""
    z = (score - score.mean()) / score.std()
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        p = 1 / (1 + np.exp(-(2.0 * z + mid)))
        lo, hi = (mid, hi) if p.mean() < rate else (lo, mid)
    return 1 / (1 + np.exp(-(2.0 * z + (lo + hi) / 2)))


def make_missing(df: pd.DataFrame, column: str, rate: float, mechanism: str, driver: str | None = None,
                 seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """* MCAR: her hücre eşit olasılıkla eksik
    * MAR: eksik olma olasılığı *gözlenen* başka bir sütuna (``driver``) bağlı
    * MNAR: eksik olma olasılığı sütunun *kendi* değerine bağlı (pahalı ürünün fiyatı yazılmamış)
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    if mechanism == "MCAR":
        p = np.full(n, rate)
    elif mechanism == "MAR":
        p = _logistic_prob(np.log(df[driver].to_numpy(float)), rate)
    elif mechanism == "MNAR":
        p = _logistic_prob(np.log(df[column].to_numpy(float)), rate)
    else:
        raise ValueError(mechanism)
    mask = pd.Series(rng.random(n) < p, index=df.index)
    out = df.copy()
    out.loc[mask, column] = np.nan
    return out, mask


def unit_errors(s: pd.Series, rate: float, factors=(10, 100, 0.01), seed: int = 0) -> tuple[pd.Series, pd.Series]:
    """Birim/ölçek hataları: bir basamak kayması (×10), kuruş–lira karışıklığı (×100, ×0,01)."""
    rng = np.random.default_rng(seed)
    m = pd.Series(rng.random(len(s)) < rate, index=s.index)
    f = rng.choice(factors, m.sum())
    out = s.astype(float).copy()
    out[m] = out[m] * f
    return out, m


def typos(s: pd.Series, rate: float, seed: int = 0) -> tuple[pd.Series, pd.Series]:
    """Kategori değerlerine insan kaynaklı bozulmalar: harf değişimi, yer değiştirme, eksik harf, büyük/küçük
    harf ve fazladan boşluk."""
    rng = np.random.default_rng(seed)
    m = pd.Series(rng.random(len(s)) < rate, index=s.index)

    def corrupt(x: str) -> str:
        k = rng.integers(0, 5)
        if k == 0 and len(x) > 3:                              # bitişik iki harf yer değiştirir
            i = rng.integers(1, len(x) - 2)
            return x[:i] + x[i + 1] + x[i] + x[i + 2:]
        if k == 1 and len(x) > 4:                              # bir harf eksik
            i = rng.integers(1, len(x) - 1)
            return x[:i] + x[i + 1:]
        if k == 2:
            return x.upper()
        if k == 3:
            return f"  {x.lower()} "
        i = rng.integers(1, len(x) + 1)                        # bir harf iki kez
        return x[:i] + x[i - 1] + x[i:]
    out = s.astype(object).copy()
    out[m] = [corrupt(str(x)) for x in s[m]]
    return out, m


def format_chaos(s: pd.Series, seed: int = 0, share: float = 0.6) -> pd.Series:
    """Sayıları farklı yazım biçimleriyle metne çevirir: '$1,234.50', '1.234,50', '1234.5', '1,2k' ..."""
    rng = np.random.default_rng(seed)
    styles = rng.integers(0, 6, len(s))
    keep = rng.random(len(s)) > share

    def fmt(v, k):
        if pd.isna(v):
            return np.nan
        if k == 0:
            return f"${v:,.2f}"
        if k == 1:
            return f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")      # Avrupa biçimi
        if k == 2:
            return f" {v:.1f} USD"
        if k == 3:
            return f"{v / 1000:.3f}k".replace(".000k", "k")
        if k == 4:
            return f"{v:.2f}".replace(".", ",")
        return f"{v:g}"
    return pd.Series([str(v) if kp and pd.notna(v) else fmt(v, k) for v, k, kp in zip(s, styles, keep)], index=s.index)


def null_tokens(s: pd.Series, rate: float, seed: int = 0,
                tokens=("", "N/A", "?", "NULL", "-", "unknown")) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    m = pd.Series(rng.random(len(s)) < rate, index=s.index)
    out = s.astype(object).copy()
    out[m] = rng.choice(tokens, m.sum())
    return out, m


def duplicates(df: pd.DataFrame, rate: float, near_share: float = 0.5, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Satırların bir kısmını kopyalar; yarısı birebir, yarısı küçük farklarla (boşluk, büyük harf)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(df.index, int(rate * len(df)), replace=False)
    dup = df.loc[idx].copy()
    near = rng.random(len(dup)) < near_share
    for c in dup.select_dtypes(exclude="number").columns:
        dup.loc[near, c] = dup.loc[near, c].astype(str).str.upper() + " "
    out = pd.concat([df, dup])
    is_dup = pd.Series([False] * len(df) + [True] * len(dup), index=out.index)
    out = out.reset_index(drop=True)
    is_dup = is_dup.reset_index(drop=True)
    order = rng.permutation(len(out))
    return out.iloc[order].reset_index(drop=True), is_dup.iloc[order].reset_index(drop=True)
