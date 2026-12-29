"""Hızlı veri profili: tip çıkarımı, eksiklik, tekil değer ve 'şüpheli' değerler."""
from __future__ import annotations

import pandas as pd

from .nulls import NULL_TOKENS, null_mask
from .parse import parse_date, parse_number


def infer_kind(s: pd.Series, sample: int = 2000) -> str:
    x = s.dropna()
    x = x[~null_mask(x)]
    if x.empty:
        return "boş"
    if pd.api.types.is_bool_dtype(x):
        return "mantıksal"
    if pd.api.types.is_numeric_dtype(x):
        return "sayısal"
    x = x.astype(str).sample(min(sample, len(x)), random_state=0)
    if parse_number(x).notna().mean() > 0.9:
        return "sayısal (metin)"
    if parse_date(x).notna().mean() > 0.9:
        return "tarih (metin)"
    if x.nunique() <= max(30, 0.05 * len(x)):
        return "kategorik"
    return "metin"


def profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c]
        tok = null_mask(s) & s.notna()
        rows.append({"column": c, "dtype": str(s.dtype), "kind": infer_kind(s), "rows": len(s),
                     "nan": int(s.isna().sum()), "null_tokens": int(tok.sum()),
                     "missing_share": float((s.isna() | tok).mean()), "unique": int(s.nunique(dropna=True)),
                     "example": ", ".join(map(str, s.dropna().astype(str).unique()[:3]))})
    return pd.DataFrame(rows)


__all__ = ["NULL_TOKENS", "infer_kind", "profile"]
