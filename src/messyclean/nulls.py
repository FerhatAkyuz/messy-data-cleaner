"""Eksik değer işaretlerini (sentinel) tek tip NaN'a çevirme."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .log import CleaningLog

# Gerçek veri setlerinde eksik değer yerine yazılan en yaygın işaretler (küçük harfe çevrilerek karşılaştırılır)
NULL_TOKENS = frozenset({
    "", "na", "n/a", "n.a.", "nan", "null", "none", "nil", "-", "--", "?", "unknown", "error", "#n/a", "#value!",
    "#ref!", "#div/0!", "missing", "not available", "undefined", "bilinmiyor", "yok", "-1",
})


def null_mask(s: pd.Series, tokens=NULL_TOKENS, numeric_sentinels: tuple = ()) -> pd.Series:
    m = s.isna()
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        m |= s.astype(str).str.strip().str.lower().isin(tokens) & s.notna()
    if numeric_sentinels:
        m |= pd.to_numeric(s, errors="coerce").isin(numeric_sentinels)
    return m


def null_token_counts(df: pd.DataFrame, tokens=NULL_TOKENS) -> pd.DataFrame:
    """Hangi sütunda hangi işaret kaç kez geçiyor? (temizlik öncesi teşhis)"""
    rows = []
    for c in df.columns:
        s = df[c]
        if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
            rows.append({"column": c, "token": "<NaN>", "count": int(s.isna().sum())})
            continue
        norm = s.astype(str).str.strip().str.lower().where(s.notna(), "<NaN>")
        vc = norm[norm.isin(tokens) | (norm == "<NaN>")].value_counts()
        for tok, n in vc.items():
            rows.append({"column": c, "token": "<boş>" if tok == "" else tok, "count": int(n)})
    out = pd.DataFrame(rows, columns=["column", "token", "count"])
    return out[out["count"] > 0].reset_index(drop=True)


def normalize_nulls(df: pd.DataFrame, tokens=NULL_TOKENS, columns=None, log: CleaningLog | None = None,
                    numeric_sentinels: dict | None = None) -> pd.DataFrame:
    """İşaretleri NaN yapar. ``numeric_sentinels`` sütuna özgü sayısal işaretler içindir (ör. {"rating": (-1,)})."""
    out = df.copy()
    numeric_sentinels = numeric_sentinels or {}
    for c in columns or out.columns:
        m = null_mask(out[c], tokens, tuple(numeric_sentinels.get(c, ()))) & out[c].notna()
        if m.any():
            out[c] = out[c].astype(object).where(~m, np.nan)
            if log is not None:
                log.add("eksik işaretleri", c, "işaret → NaN", int(m.sum()))
    return out
