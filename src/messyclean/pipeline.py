"""Adımları sırayla uygulayan ve her adımı denetim günlüğüne yazan temizlik hattı."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from .log import CleaningLog


@dataclass
class Pipeline:
    """``Pipeline().add("ad", fonksiyon)`` ile kurulur. Her fonksiyon DataFrame alır, DataFrame döndürür.

    Fonksiyon ``log`` parametresi alıyorsa günlük ona da verilir; almıyorsa hat, adımın öncesi ve sonrası
    arasındaki hücre farklarını kendisi kaydeder.
    """
    steps: list[tuple[str, Callable]] = field(default_factory=list)
    log: CleaningLog = field(default_factory=CleaningLog)
    snapshots: dict[str, pd.DataFrame] = field(default_factory=dict)

    def add(self, name: str, fn: Callable) -> Pipeline:
        self.steps.append((name, fn))
        return self

    def run(self, df: pd.DataFrame, keep_snapshots: bool = False) -> pd.DataFrame:
        cur = df
        for name, fn in self.steps:
            before = cur
            try:
                cur = fn(cur, log=self.log)
            except TypeError as e:
                if "log" not in str(e):
                    raise
                cur = fn(cur)
                if cur.shape[1] == before.shape[1] and len(cur) == len(before):
                    self.log.record_diff(name, before.reset_index(drop=True), cur.reset_index(drop=True), "değişti")
            if len(cur) != len(before):
                self.log.add(name, "*", "satır silindi", len(before) - len(cur))
            if keep_snapshots:
                self.snapshots[name] = cur.copy()
        return cur
