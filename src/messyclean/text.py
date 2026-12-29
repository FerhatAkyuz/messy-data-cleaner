"""Sütun adları, metin normalizasyonu ve yazım hatalı kategorilerin birleştirilmesi."""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

_TR = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def clean_column_names(cols) -> list[str]:
    """'Transaction ID' → 'transaction_id', 'Fiyat (₺)' → 'fiyat', 'priceUSD' → 'price_usd'; çakışmalar numaralanır."""
    out, seen = [], {}
    for c in cols:
        t = re.sub(r"\(.*?\)", "", str(c))
        t = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", t).translate(_TR)
        t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
        t = re.sub(r"[^0-9a-zA-Z]+", "_", t).strip("_").lower() or "column"
        if t[0].isdigit():
            t = f"c_{t}"
        n = seen.get(t, 0)
        seen[t] = n + 1
        out.append(t if n == 0 else f"{t}_{n + 1}")
    return out


def normalize_text(s: pd.Series, case: str = "title") -> pd.Series:
    """Unicode NFKC, baş/son boşluk, çoklu boşluk ve büyük/küçük harf standardizasyonu."""
    def f(x):
        if pd.isna(x):
            return np.nan
        t = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(x))).strip()
        return {"title": t.title(), "lower": t.lower(), "upper": t.upper()}.get(case, t)
    return s.map(f)


def levenshtein(a: str, b: str) -> int:
    """Damerau–Levenshtein (optimal string alignment) uzaklığı: ekleme, silme, değiştirme ve yan yana iki
    harfin yer değiştirmesi ('Idael' ↔ 'Ideal') birer işlem sayılır."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[la][lb]


def similarity(a: str, b: str) -> float:
    a, b = a.lower(), b.lower()
    return 1 - levenshtein(a, b) / max(len(a), len(b), 1)


def consolidate_categories(s: pd.Series, vocabulary=None, threshold: float = 0.75,
                           min_count: int = 5) -> tuple[pd.Series, pd.DataFrame]:
    """Yazım hatalı/biçimi bozuk kategorileri kanonik değerlere eşler.

    ``vocabulary`` verilmezse, sık geçen (``min_count`` ve üstü) değerler kanonik kabul edilir. Her değer önce
    büyük/küçük harf ve boşluktan arındırılarak, sonra Levenshtein benzerliğiyle (``threshold``) eşleştirilir.
    Hiçbir kanonik değere yeterince benzemeyenler olduğu gibi bırakılır. Eşleme tablosu da döndürülür.
    """
    norm = normalize_text(s, case="lower")
    raw_clean = normalize_text(s, case="none")
    if vocabulary is None:
        vc = norm.value_counts()
        frequent = vc[vc >= min_count].index
        # Kanonik yazım: o kategorinin en sık görülen ham biçimi ('Very Good', 'very good' değil)
        vocabulary = [raw_clean[norm == v].value_counts().index[0] for v in frequent]
    canon = {v.lower(): v for v in vocabulary}
    mapping = {}
    for raw in norm.dropna().unique():
        key = re.sub(r"[^a-z0-9]", "", raw)
        exact = [c for c in canon if re.sub(r"[^a-z0-9]", "", c) == key]
        if exact:
            mapping[raw] = (canon[exact[0]], 1.0)
            continue
        best, score = max(((c, similarity(raw, c)) for c in canon), key=lambda t: t[1], default=(None, 0))
        mapping[raw] = (canon[best], score) if best is not None and score >= threshold else (raw, score)
    out = norm.map(lambda x: mapping[x][0] if pd.notna(x) else np.nan)
    orig = s.groupby(norm.fillna("<NaN>")).agg(lambda x: x.value_counts().index[0])
    table = pd.DataFrame([{"value": orig.get(k, k), "normalized": k, "mapped_to": v, "similarity": round(sc, 3)}
                          for k, (v, sc) in mapping.items()]).sort_values("mapped_to").reset_index(drop=True)
    return out, table
