"""results.json'dan Markdown rapor (reports/rapor.md)."""
from __future__ import annotations

from .config import REPORTS
from .fmt import tr_num, tr_pct

M_TR = {"listwise": "Satır silme", "mean": "Ortalama", "median": "Medyan", "group_median": "Grup medyanı", "knn": "KNN",
        "iterative": "İteratif (MICE)"}


def _p(p) -> str:
    return "< 0,001" if p < 0.001 else tr_num(p, 3)


def write_report(res: dict) -> str:
    c, b = res["cafe"], res["benchmark"]
    L = ["# Messy Data Cleaner — Sonuç Raporu", "", "> `python -m messyclean run` ile otomatik üretilir.", "",
         "## 1. Vaka: Dirty Cafe Sales", "",
         f"İşlem alanları (ürün, adet, fiyat, toplam) tam olan satır oranı: {tr_pct(c['complete_rows_before'], 1)} → "
         f"{tr_pct(c['complete_rows_after'], 1)}. Aritmetik kural ihlali: {c['arithmetic_violations']}.", "",
         "| Sütun | Eksik (önce) | Eksik (sonra) |", "|---|---:|---:|"]
    for k, v in c["missing_before"].items():
        L.append(f"| {k} | {tr_pct(v, 1)} | {tr_pct(c['missing_after'][k], 1)} |")
    v = c["validation"]
    L += ["", f"**Doğrulama:** {tr_num(v['hidden'])} gizlenen değerin {tr_pct(v['recovery_rate'], 1)}'i geri bulundu, "
          f"doğruluk {tr_pct(v['precision'], 1)}.", "", "### Denetim günlüğü", "", "| Adım | İşlem | Hücre |", "|---|---|---:|"]
    L += [f"| {e['step']} | {e['action']} | {tr_num(e['cells'])} |" for e in c["log"]]
    L += ["", "### Eksiklik mekanizması testleri", "", "| Eksik sütun | Değişken | Test | Cramér's V | p (Holm) |", "|---|---|---|---:|---:|"]
    L += [f"| {m['missing_column']} | {m['column']} | {m['test']} | {tr_num(m['effect'], 3)} | {_p(m['p_holm'])} |"
          for m in c["mechanism_tests"]]
    cr = c["comparison"]
    L += ["", "### Analize etkisi", "", "| Yaklaşım | Satır | Toplam ciro |", "|---|---:|---:|",
          f"| Eksik içeren satırı sil | {tr_num(cr['rows']['listwise'])} | {tr_num(cr['revenue']['listwise'], 1)} |",
          f"| Gerekli sütunu eksik olanı sil | {tr_num(cr['rows']['column'])} | {tr_num(cr['revenue']['column'], 1)} |",
          f"| Temizlenmiş | {tr_num(cr['rows']['raw'])} | {tr_num(cr['revenue']['clean'], 1)} |", "",
          "## 2. Kontrollü deneyler (diamonds)", "", "### Doldurma hatası (log fiyatta RMSE)", "",
          "| Mekanizma | Oran | " + " | ".join(M_TR[m] for m in ["mean", "median", "group_median", "knn", "iterative"]) + " |",
          "|---|---|" + "---:|" * 5]
    imp = b["imputation"]
    for mech in ["MCAR", "MAR", "MNAR"]:
        for rate in [0.1, 0.3, 0.5]:
            vals = {r["method"]: r["rmse_log"] for r in imp if r["mechanism"] == mech and r["rate"] == rate}
            L.append(f"| {mech} | {tr_pct(rate)} | " + " | ".join(tr_num(vals[m], 3) for m in ["mean", "median", "group_median", "knn", "iterative"]) + " |")
    L += ["", "### Friedman ve Wilcoxon testleri", "", "| Senaryo | Friedman χ² | p (Holm) | En iyi | İkinci | Wilcoxon p (Holm) |",
          "|---|---:|---:|---|---|---:|"]
    for t in b["imputation_tests"]:
        L.append(f"| {t['mechanism']} {tr_pct(t['rate'])} | {tr_num(t['friedman'], 1)} | {_p(t['p_friedman_holm'])} | "
                 f"{M_TR[t['best']]} | {M_TR[t['second']]} | {_p(t['p_wilcoxon_holm'])} |")
    L += ["", "### Aykırı değer dedektörleri", "", "| Dedektör | Kesinlik | Duyarlılık | F1 | ×10 | ×100 | ×0,01 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for o in b["outliers"]:
        L.append(f"| {o['detector']} | {tr_pct(o['precision'])} | {tr_pct(o['recall'])} | {tr_num(o['f1'], 2)} | "
                 f"{tr_pct(o['recall_x10'])} | {tr_pct(o['recall_x100'])} | {tr_pct(o['recall_x0.01'])} |")
    L += ["", "### Uçtan uca hücre doğruluğu", "", "| Sütun | Ham okuma | Temizlik sonrası |", "|---|---:|---:|"]
    L += [f"| {e['column']} | {tr_pct(e['before'], 1)} | {tr_pct(e['after'], 1)} |" for e in b["end_to_end"]]
    text = "\n".join(L) + "\n"
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "rapor.md").write_text(text, encoding="utf-8")
    return text
