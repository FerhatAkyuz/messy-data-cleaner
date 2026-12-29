"""Vaka 1: Dirty Cafe Sales — gerçek kirli veriyi adım adım temizleme.

Akış: teşhis → eksik işaretlerini birleştir → tipleri çözümle → kurallarla *kesin* geri kazanım
(ürün ↔ fiyat, toplam = adet × fiyat) → eksiklik mekanizması testleri → kalan eksiklerin bilinçli yönetimi
→ doğrulama. Her adım denetim günlüğüne yazılır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..log import CleaningLog
from ..missing import missingness_association
from ..nulls import normalize_nulls, null_token_counts
from ..parse import parse_date, parse_number
from ..profile import profile
from ..rules import ArithmeticRule, LookupRule
from ..text import clean_column_names

NUM = ["quantity", "price_per_unit", "total_spent"]
CAT = ["item", "payment_method", "location"]
ARITH = ArithmeticRule("total_spent", "quantity", "price_per_unit", integer_a=True)
PRICE = LookupRule("item", "price_per_unit")


def standardize(raw: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = raw.copy()
    df.columns = clean_column_names(df.columns)
    log.add("sütun adları", "*", "snake_case", len(df.columns))
    df = normalize_nulls(df, log=log)
    for c in NUM:
        before = df[c].notna().sum()
        df[c] = parse_number(df[c], decimal=".")
        log.add("tip dönüşümü", c, "metin → sayı", int(before), f"çözümlenemeyen {int(before - df[c].notna().sum())}")
    df["quantity"] = df["quantity"].astype("Int64").astype(float)
    df["transaction_date"] = parse_date(df["transaction_date"])
    log.add("tip dönüşümü", "transaction_date", "metin → tarih", int(df["transaction_date"].notna().sum()))
    return df


def recover(df: pd.DataFrame, log: CleaningLog, max_rounds: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kurallar birbirini besler: fiyat bulununca toplam hesaplanır, toplamdan adet çıkar... Değişiklik
    kalmayana kadar döngü. Her turun katkısı ayrı kaydedilir."""
    price_map = PRICE.learn(df)
    item_map = PRICE.inverse(df)                    # yalnızca tek ürüne ait fiyatlar
    rounds = []
    cur = df.copy()
    for r in range(1, max_rounds + 1):
        n0 = int(cur[["item"] + NUM].isna().sum().sum())
        cur, n_price = PRICE.repair(cur, price_map)
        todo = cur["item"].isna() & cur["price_per_unit"].isin(list(item_map))
        cur.loc[todo, "item"] = cur.loc[todo, "price_per_unit"].map(item_map)
        cur, arith = ARITH.repair(cur)
        step = {"round": r, "item→fiyat": n_price, "fiyat→ürün": int(todo.sum()),
                "toplam": arith["total_spent"], "adet": arith["quantity"], "birim fiyat": arith["price_per_unit"]}
        rounds.append(step)
        for k, col in [("item→fiyat", "price_per_unit"), ("fiyat→ürün", "item"), ("toplam", "total_spent"),
                       ("adet", "quantity"), ("birim fiyat", "price_per_unit")]:
            log.add(f"kural tabanlı geri kazanım (tur {r})", col, k, step[k])
        if int(cur[["item"] + NUM].isna().sum().sum()) == n0:
            break
    return cur, pd.DataFrame(rounds)


def ambiguous_items(df: pd.DataFrame) -> pd.DataFrame:
    """Ürünü bilinmeyen ama fiyatı bilinen satırlar: fiyat iki ürüne ait olduğu için kesin karar verilemez."""
    m = PRICE.learn(df)
    inv: dict = {}
    for k, v in m.items():
        inv.setdefault(v, []).append(k)
    d = df[df["item"].isna() & df["price_per_unit"].notna()]
    return d.assign(candidates=d["price_per_unit"].map(lambda p: " / ".join(sorted(inv.get(p, [])))))


def mechanism_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Her eksik sütunun eksik olması diğer değişkenlerle ilişkili mi? (MCAR teşhisi)"""
    base = df.assign(month=df["transaction_date"].dt.month.astype("Int64").astype(str).replace("<NA>", np.nan))
    rows = []
    for t in ["item", "quantity", "price_per_unit", "total_spent", "payment_method", "location", "transaction_date"]:
        against = [c for c in ["item", "payment_method", "location", "quantity", "month"] if c != t]
        a = missingness_association(base.assign(quantity=base["quantity"].astype(str).where(base["quantity"].notna())),
                                    t, against)
        a.insert(0, "missing_column", t)
        rows.append(a)
    out = pd.concat(rows, ignore_index=True)
    from ..stats_utils import holm
    out["p_holm"] = holm(out["p_value"].tolist())
    return out


def validate_recovery(clean_rows: pd.DataFrame, seed: int = 0, reps: int = 20) -> dict:
    """Geri kazanım kurallarının doğruluğu: tamamen temiz satırlarda, gerçek veridekiyle aynı eksiklik
    oranlarında değerleri gizleyip kurallarla geri bul; bulunanların gerçek değere eşitliğini ölç."""
    rng = np.random.default_rng(seed)
    rates = {"item": 0.097, "quantity": 0.048, "price_per_unit": 0.053, "total_spent": 0.050}
    found, correct, hidden = 0, 0, 0
    per_col = {c: [0, 0, 0] for c in rates}
    for _ in range(reps):
        d = clean_rows.copy()
        masks = {c: rng.random(len(d)) < r for c, r in rates.items()}
        for c, m in masks.items():
            d.loc[m, c] = np.nan
        rec, _ = recover(d, CleaningLog())
        for c, m in masks.items():
            got = rec.loc[m, c]
            truth = clean_rows.loc[m, c]
            ok = got.notna()
            per_col[c][0] += int(m.sum())
            per_col[c][1] += int(ok.sum())
            per_col[c][2] += int((got[ok] == truth[ok]).sum())
    for _c, (h, f, k) in per_col.items():
        hidden += h
        found += f
        correct += k
    return {"hidden": hidden, "recovered": found, "correct": correct, "recovery_rate": found / hidden,
            "precision": correct / max(found, 1),
            "by_column": {c: {"hidden": h, "recovered_share": f / h, "precision": k / max(f, 1)} for c, (h, f, k) in per_col.items()}}


def finalize(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Kalan eksikler: kategorik alanlarda tahmin yerine açık 'Bilinmiyor' kategorisi (MCAR testleri bunu
    destekliyor); sayısal ve tarih alanları NaN olarak bırakılır, analiz yalnızca gereken sütuna göre süzer."""
    out = df.copy()
    amb = ambiguous_items(df)
    out.loc[amb.index, "item"] = "Belirsiz: " + amb["candidates"]
    log.add("kalan eksikler", "item", "fiyatı iki ürüne ait → 'Belirsiz: A / B'", len(amb))
    for c in ["item", "payment_method", "location"]:
        n = int(out[c].isna().sum())
        out[c] = out[c].fillna("Bilinmiyor")
        log.add("kalan eksikler", c, "NaN → 'Bilinmiyor'", n)
    out["quantity"] = out["quantity"].astype("Int64")
    out["month"] = out["transaction_date"].dt.to_period("M").dt.to_timestamp()
    return out


def analysis_comparison(raw_parsed: pd.DataFrame, clean: pd.DataFrame) -> dict:
    """Üç yaklaşımın aynı soruya verdiği cevap: ürün bazında ciro ve toplam ciro.

    1. Liste bazlı silme: herhangi bir hücresi eksik satırı at (en yaygın 'kolay yol')
    2. Sütun bazlı: yalnızca gerekli sütunu eksik olanı at, kural tabanlı kurtarma yok
    3. Temizlenmiş: kural tabanlı kurtarma + bilinçli eksik yönetimi
    """
    lw = raw_parsed.dropna()
    col = raw_parsed.dropna(subset=["item", "total_spent"])
    cl = clean[~clean["item"].str.startswith(("Bilinmiyor", "Belirsiz"))].dropna(subset=["total_spent"])
    def by_item(d):
        return d.groupby("item")["total_spent"].sum()
    t = pd.DataFrame({"listwise": by_item(lw), "column": by_item(col), "clean": by_item(cl)})
    return {"rows": {"raw": len(raw_parsed), "listwise": len(lw), "column": len(col), "clean": len(cl)},
            "revenue": {"listwise": float(lw["total_spent"].sum()), "column": float(col["total_spent"].sum()),
                        "clean": float(clean["total_spent"].sum()), "clean_known_item": float(cl["total_spent"].sum())},
            "by_item": t, "share_corr": float(stats.spearmanr(t["listwise"], t["clean"])[0])}


def run(raw: pd.DataFrame) -> dict:
    log = CleaningLog()
    prof_raw = profile(raw)
    tokens = null_token_counts(raw)
    std = standardize(raw, log)
    parsed = std.copy()
    mech = mechanism_tests(std)                      # mekanizma, kurtarma öncesi eksiklikler üzerinde test edilir
    rec, rounds = recover(std, log)
    amb = ambiguous_items(rec)
    clean_rows = parsed.dropna(subset=["item"] + NUM)
    validation = validate_recovery(clean_rows)
    final = finalize(rec, log)
    viol = int(ARITH.violations(final.astype({"quantity": float})).sum())
    comp = analysis_comparison(parsed, final)
    before = parsed[["item"] + NUM + ["payment_method", "location", "transaction_date"]].isna().mean()
    after = rec[["item"] + NUM + ["payment_method", "location", "transaction_date"]].isna().mean()
    return {"raw_profile": prof_raw, "tokens": tokens, "parsed": parsed, "recovered": rec, "rounds": rounds,
            "ambiguous": amb, "mechanism": mech, "validation": validation, "final": final, "violations": viol,
            "comparison": comp, "missing_before": before, "missing_after": after, "log": log,
            "complete_rows_before": float(parsed.notna().all(axis=1).mean()),
            "complete_rows_after": float(rec[["item"] + NUM].notna().all(axis=1).mean())}
