"""Alan bilgisine dayalı doğrulama ve onarım kuralları.

Eksik bir değer bazen tahmin edilmek zorunda değildir: başka sütunlardan *kesin* olarak hesaplanabilir.
Örneğin toplam = adet × birim fiyat ise üçünden herhangi ikisi bilindiğinde üçüncüsü bulunur.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ArithmeticRule:
    """``total = a × b`` ilişkisi. Eksik olanı hesaplar, tutarsız satırları işaretler."""
    total: str
    a: str
    b: str
    tol: float = 1e-6
    integer_a: bool = False

    def violations(self, df: pd.DataFrame) -> pd.Series:
        ok = df[[self.total, self.a, self.b]].notna().all(axis=1)
        return ok & ((df[self.a] * df[self.b] - df[self.total]).abs() > self.tol)

    def repair(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        out = df.copy()
        t, a, b = out[self.total], out[self.a], out[self.b]
        fill_t = t.isna() & a.notna() & b.notna()
        fill_a = a.isna() & t.notna() & b.notna() & (b != 0)
        fill_b = b.isna() & t.notna() & a.notna() & (a != 0)
        out.loc[fill_t, self.total] = a[fill_t] * b[fill_t]
        va = t[fill_a] / b[fill_a]
        if self.integer_a:
            va = va.where(np.isclose(va, va.round()), np.nan).round()
        out.loc[fill_a, self.a] = va
        out.loc[fill_b, self.b] = t[fill_b] / a[fill_b]
        return out, {self.total: int(fill_t.sum()), self.a: int(out.loc[fill_a, self.a].notna().sum()),
                     self.b: int(fill_b.sum())}


@dataclass
class LookupRule:
    """Bir sütun diğerini tek başına belirliyorsa (ör. ürün → birim fiyat), eşlemeyi veriden öğrenir.

    Yalnızca *tutarlı* eşlemeler kullanılır: anahtarın gözlenen değerlerinin en az ``purity`` oranı aynıysa.
    Ters yönde (fiyat → ürün) eşleme ancak fiyat tek bir ürüne aitse yapılır.
    """
    key: str
    value: str
    purity: float = 0.99

    def learn(self, df: pd.DataFrame) -> dict:
        d = df[[self.key, self.value]].dropna()
        m = {}
        for k, g in d.groupby(self.key)[self.value]:
            vc = g.value_counts(normalize=True)
            if vc.iloc[0] >= self.purity:
                v = vc.index[0]
                m[k] = v.item() if hasattr(v, "item") else v
        return m

    def repair(self, df: pd.DataFrame, mapping: dict | None = None) -> tuple[pd.DataFrame, int]:
        out = df.copy()
        mapping = mapping if mapping is not None else self.learn(df)
        todo = out[self.value].isna() & out[self.key].isin(list(mapping))
        out.loc[todo, self.value] = out.loc[todo, self.key].map(mapping)
        return out, int(todo.sum())

    def inverse(self, df: pd.DataFrame) -> dict:
        """value → key eşlemesi, yalnızca değer tek bir anahtara aitse."""
        fwd = self.learn(df)
        inv: dict = {}
        for k, v in fwd.items():
            inv.setdefault(v, []).append(k)
        return {v: ks[0] for v, ks in inv.items() if len(ks) == 1}
