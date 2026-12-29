"""Yollar, veri kaynakları ve deney ayarları."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"
SEED = 2024

# Veri setleri küçük ve açık lisanslı olduğu için repoda da duruyor; indirme fonksiyonu SHA-256 ile doğrular.
SOURCES = {
    "dirty_cafe_sales.csv": (
        "https://raw.githubusercontent.com/S3rg1t0/dirtyCafeSales/bbe7010f6994dfaa3fc79a6749cc786c30793ba2/data/dirty_cafe_sales.csv",
        "502f0cc5a042e036ab31927e13756b79c4c19e89e3f0c45843bf4ea10a70d332"),
    "diamonds.csv": (
        "https://raw.githubusercontent.com/mwaskom/seaborn-data/71e2436a092d714350de0fc409ca8a8714e7e78f/diamonds.csv",
        "9574730b03aba241d899c4a97511c5061b19358fab89510774fb6c24168345c4"),
}

# Deney ayarları
MECHANISMS = ("MCAR", "MAR", "MNAR")
RATES = (0.1, 0.3, 0.5)
IMPUTE_METHODS = ("listwise", "mean", "median", "group_median", "knn", "iterative")
REPS = 10
BENCH_ROWS = 6000
OUTLIER_REPS = 20
