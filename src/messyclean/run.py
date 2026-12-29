"""Uçtan uca akış: iki vaka çalışması → grafikler → rapor → temizlenmiş veri."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import viz as V
from .config import CLEAN_DIR, FIGURES, REPORTS
from .data import read_cafe, read_diamonds
from .studies import benchmark, cafe


def compute(fast: bool = False) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = read_cafe()
        dia = read_diamonds()
        return {"raw": raw, "diamonds": dia, "cafe": cafe.run(raw), "bench": benchmark.run(dia, fast=fast)}


def figures(r: dict, out: Path = FIGURES) -> list[Path]:
    V.setup_style()
    c, b = r["cafe"], r["bench"]
    jobs = [
        ("00_ozet", lambda: V.summary_card(c, b)),
        ("01_kirlilik_haritasi", lambda: V.dirt_map(r["raw"], c["tokens"])),
        ("02_kural_tabanli_geri_kazanim", lambda: V.recovery(c)),
        ("03_eksiklik_mekanizmasi", lambda: V.mechanism(c["mechanism"])),
        ("04_temizligin_analize_etkisi", lambda: V.analysis_impact(c["comparison"])),
        ("05_doldurma_hatasi", lambda: V.imputation_error(b["imputation_summary"])),
        ("06_sessiz_hasar", lambda: V.silent_damage(b["imputation_summary"])),
        ("07_doldurulan_degerler", lambda: V.imputation_scatter(r["diamonds"])),
        ("08_aykiri_deger_dedektorleri", lambda: V.outlier_detectors(b["outlier_summary"])),
        ("09_aykiri_deger_ornegi", lambda: V.outlier_scatter(r["diamonds"])),
        ("10_uctan_uca_temizlik", lambda: V.end_to_end(b["end_to_end"], b["example"])),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [V.save(fn(), name, out) for name, fn in jobs]


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, pd.Timestamp):
        return o.strftime("%Y-%m-%d")
    return o


def results_json(r: dict) -> dict:
    c, b = r["cafe"], r["bench"]
    comp = c["comparison"]
    return _clean({
        "cafe": {
            "complete_rows_before": c["complete_rows_before"], "complete_rows_after": c["complete_rows_after"],
            "missing_before": c["missing_before"].to_dict(), "missing_after": c["missing_after"].to_dict(),
            "rounds": c["rounds"].to_dict("records"), "ambiguous_items": int(len(c["ambiguous"])),
            "validation": c["validation"], "arithmetic_violations": c["violations"],
            "mechanism_tests": c["mechanism"].to_dict("records"),
            "comparison": {"rows": comp["rows"], "revenue": comp["revenue"],
                           "by_item": comp["by_item"].reset_index().to_dict("records")},
            "log": c["log"].summary().to_dict("records"),
        },
        "benchmark": {
            "imputation": b["imputation_summary"].drop(columns="mean_bias_ci").to_dict("records"),
            "imputation_tests": b["imputation_tests"].to_dict("records"),
            "outliers": b["outlier_summary"].reset_index().to_dict("records"),
            "end_to_end": b["end_to_end"]["summary"].reset_index().to_dict("records"),
            "duplicates": b["end_to_end"]["duplicates"].mean().to_dict(),
            "rescaling": b["end_to_end"]["extras"].sum().to_dict(),
        },
    })


def run(with_figures: bool = True, fast: bool = False) -> dict:
    r = compute(fast=fast)
    REPORTS.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    res = results_json(r)
    (REPORTS / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    final = r["cafe"]["final"].drop(columns="month")
    final.to_csv(CLEAN_DIR / "cafe_sales_clean.csv", index=False, date_format="%Y-%m-%d")
    r["cafe"]["log"].to_frame().to_csv(REPORTS / "kafe_denetim_gunlugu.csv", index=False)
    r["cafe"]["raw_profile"].to_csv(REPORTS / "kafe_ham_profil.csv", index=False)
    r["bench"]["imputation"].to_csv(REPORTS / "deney_doldurma_tum_tekrarlar.csv", index=False)
    r["bench"]["outliers"].to_csv(REPORTS / "deney_aykiri_deger_tum_tekrarlar.csv", index=False)
    from .report import write_report
    write_report(res)
    if with_figures:
        figures(r)
    return res
