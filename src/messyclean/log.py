"""Denetim günlüğü: her temizlik adımı ne yaptı, kaç hücreyi değiştirdi?"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Entry:
    step: str
    column: str
    action: str
    cells: int
    detail: str = ""


@dataclass
class CleaningLog:
    entries: list[Entry] = field(default_factory=list)

    def add(self, step: str, column: str, action: str, cells: int, detail: str = "") -> None:
        if cells:
            self.entries.append(Entry(step, column, action, int(cells), detail))

    def record_diff(self, step: str, before: pd.DataFrame, after: pd.DataFrame, action: str, detail: str = "") -> None:
        """İki tablo arasında değişen hücreleri sütun bazında kaydeder (NaN → NaN değişim sayılmaz)."""
        for c in after.columns.intersection(before.columns):
            a, b = before[c], after[c]
            changed = ~((a == b) | (a.isna() & b.isna()))
            self.add(step, c, action, int(changed.sum()), detail)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([e.__dict__ for e in self.entries], columns=["step", "column", "action", "cells", "detail"])

    def summary(self) -> pd.DataFrame:
        f = self.to_frame()
        return f.groupby(["step", "action"], sort=False)["cells"].sum().reset_index() if len(f) else f

    def __len__(self) -> int:
        return len(self.entries)
