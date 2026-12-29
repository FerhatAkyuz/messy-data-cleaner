"""Komut satırı: python -m messyclean {profile,clean,run,summary}"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .config import REPORTS
from .fmt import tr_num, tr_pct


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="messyclean", description="Kirli tablo verisi için temizlik araçları")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile", help="herhangi bir CSV'nin hızlı profili: tip, eksik işaretleri, tekil değerler")
    p.add_argument("csv", type=Path)
    c = sub.add_parser("clean", help="genel temizlik: sütun adları, eksik işaretleri, sayı/tarih çözümleme, kopyalar")
    c.add_argument("csv", type=Path)
    c.add_argument("-o", "--output", type=Path, required=True)
    r = sub.add_parser("run", help="iki vaka çalışması, deneyler, grafikler ve rapor")
    r.add_argument("--no-figures", action="store_true")
    r.add_argument("--fast", action="store_true", help="az tekrarla hızlı deney (CI için)")
    sub.add_parser("summary", help="son çalıştırmanın özeti")
    a = ap.parse_args(argv)

    if a.cmd == "profile":
        from .profile import profile
        df = pd.read_csv(a.csv, dtype=str, keep_default_na=False)
        print(profile(df).to_string(index=False))
    elif a.cmd == "clean":
        out = clean_generic(pd.read_csv(a.csv, dtype=str, keep_default_na=False))
        out["data"].to_csv(a.output, index=False)
        print(out["log"].summary().to_string(index=False))
        print(f"\n✓ {a.output} ({tr_num(len(out['data']))} satır)")
    elif a.cmd == "run":
        from .run import run
        run(with_figures=not a.no_figures, fast=a.fast)
        print(f"✓ rapor: {REPORTS / 'rapor.md'}")
        _summary()
    else:
        _summary()
    return 0


def clean_generic(df: pd.DataFrame) -> dict:
    """Herhangi bir CSV için güvenli varsayılan adımlar; alan bilgisi gerektiren kurallar uygulanmaz."""
    from .duplicates import find_duplicates
    from .log import CleaningLog
    from .nulls import normalize_nulls
    from .parse import parse_date, parse_number
    from .profile import infer_kind
    from .text import clean_column_names, normalize_text
    log = CleaningLog()
    d = df.copy()
    d.columns = clean_column_names(d.columns)
    d = normalize_nulls(d, log=log)
    for col in d.columns:
        kind = infer_kind(d[col])
        before = d[col]
        if kind == "sayısal (metin)":
            d[col] = parse_number(d[col])
        elif kind == "tarih (metin)":
            d[col] = parse_date(d[col])
        elif kind in ("kategorik", "metin"):
            d[col] = normalize_text(d[col], case="none")
        changed = (before.astype(str) != d[col].astype(str)) & before.notna()
        log.add("tip ve biçim", col, kind, int(changed.sum()))
    dup = find_duplicates(d)
    n = int((~dup["keep"]).sum())
    d = d[dup["keep"].to_numpy()].reset_index(drop=True)
    log.add("kopyalar", "*", "satır silindi", n)
    return {"data": d, "log": log}


def _summary() -> None:
    p = REPORTS / "results.json"
    if not p.exists():
        print("Önce 'python -m messyclean run' çalıştırın.", file=sys.stderr)
        return
    res = json.loads(p.read_text(encoding="utf-8"))
    c, b = res["cafe"], res["benchmark"]
    print(f"\nKafe: tam satır {tr_pct(c['complete_rows_before'], 1)} → {tr_pct(c['complete_rows_after'], 1)} · "
          f"geri kazanım doğruluğu {tr_pct(c['validation']['precision'], 1)}")
    best = min((x for x in b["imputation"] if x["rmse_log"] is not None), key=lambda x: x["rmse_log"])
    print(f"Doldurma: en düşük hata {best['method']} ({best['mechanism']}, {tr_pct(best['rate'])}) RMSE {tr_num(best['rmse_log'], 3)}")
    top = max(b["outliers"], key=lambda x: x["f1"])
    print(f"Aykırı değer: en iyi dedektör {top['detector']} (F1 {tr_num(top['f1'], 2)})")
    for e in b["end_to_end"]:
        print(f"  {e['column']:<8} {tr_pct(e['before'], 1):>7} → {tr_pct(e['after'], 1)}")


if __name__ == "__main__":
    raise SystemExit(main())
