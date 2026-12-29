"""Veri dosyalarını okuma ve (gerekirse) indirip doğrulama."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

from .config import RAW_DIR, SOURCES


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ensure(name: str, raw: Path = RAW_DIR) -> Path:
    url, digest = SOURCES[name]
    p = raw / name
    if not p.exists():
        raw.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, p)
    if sha256(p) != digest:
        raise ValueError(f"{name}: SHA-256 uyuşmuyor")
    return p


def read_cafe(raw: Path = RAW_DIR) -> pd.DataFrame:
    """Ham kafe verisi, hiçbir dönüşüm yapılmadan: her hücre metin, boş hücre ''."""
    return pd.read_csv(ensure("dirty_cafe_sales.csv", raw), dtype=str, keep_default_na=False)


def read_diamonds(raw: Path = RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(ensure("diamonds.csv", raw))
