"""Tam ve yakın (normalize edildiğinde aynı) kopya satırlar."""
from __future__ import annotations

import pandas as pd

from .text import normalize_text


def find_duplicates(df: pd.DataFrame, subset=None, normalize: bool = True, round_numeric: int | None = 2) -> pd.DataFrame:
    """Her satır için kopya grubu ve türü döndürür.

    * ``exact``: tüm (seçili) sütunlar birebir aynı
    * ``near``: metinler normalize edildiğinde (boşluk, büyük/küçük harf) ve sayılar yuvarlandığında aynı
    İlk görülen satır ``keep=True`` olarak işaretlenir; diğerleri silinmeye adaydır.
    """
    cols = list(subset or df.columns)
    exact = df.duplicated(cols, keep=False)
    key = df[cols].copy()
    if normalize:
        for c in cols:
            if pd.api.types.is_numeric_dtype(key[c]):
                if round_numeric is not None:
                    key[c] = key[c].round(round_numeric)
            else:
                key[c] = normalize_text(key[c].astype("string"), case="lower")
    near = key.duplicated(keep=False)
    group = pd.util.hash_pandas_object(key.astype(object), index=False)
    out = pd.DataFrame({"group": pd.factorize(group)[0], "kind": "unique"}, index=df.index)
    out.loc[near, "kind"] = "near"
    out.loc[exact, "kind"] = "exact"
    out["keep"] = ~key.duplicated(keep="first")
    return out
