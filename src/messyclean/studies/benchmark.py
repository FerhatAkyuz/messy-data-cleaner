"""Vaka 2: diamonds verisine bilinen hatalar enjekte edip temizlik yöntemlerini gerçek değerlerle sınamak.

Deney A — eksik değer doldurma: MCAR / MAR / MNAR × %10 / %30 / %50 × 6 yöntem × 10 tekrar
Deney B — aykırı değer tespiti: fiyatta birim hataları (×10, ×100, ×0,01), 6 dedektör × 20 tekrar
Deney C — uçtan uca: tüm hata türleri birlikte; temizlik öncesi ve sonrası hücre doğruluğu
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from .. import inject
from ..config import BENCH_ROWS, IMPUTE_METHODS, MECHANISMS, OUTLIER_REPS, RATES, REPS, SEED
from ..duplicates import find_duplicates
from ..missing import impute
from ..nulls import normalize_nulls
from ..outliers import detect_outliers
from ..parse import parse_number
from ..stats_utils import bootstrap_mean_ci, holm
from ..text import consolidate_categories

NUMERIC = ["carat", "depth", "table", "price", "x", "y", "z"]
CATS = ["cut", "color", "clarity"]


def _slope(d: pd.DataFrame) -> float:
    return float(np.polyfit(np.log(d["carat"]), np.log(d["price"]), 1)[0])


# ============================================================================ A: imputasyon
def imputation_once(base: pd.DataFrame, mechanism: str, rate: float, seed: int) -> list[dict]:
    truth = base["price"]
    miss, mask = inject.make_missing(base, "price", rate, mechanism, driver="carat", seed=seed)
    true_mean, true_sd = truth.mean(), truth.std()
    true_corr = np.corrcoef(np.log(base["carat"]), np.log(truth))[0, 1]
    true_slope = _slope(base)
    rows = []
    for m in IMPUTE_METHODS:
        if m == "listwise":
            d = miss.dropna(subset=["price"])
            est = None
        else:
            d = impute(miss, ["price"], method=m, by="clarity", seed=seed)
            est = d.loc[mask, "price"]
        row = {"mechanism": mechanism, "rate": rate, "method": m, "seed": seed,
               "mean_bias": (d["price"].mean() - true_mean) / true_mean,
               "sd_ratio": d["price"].std() / true_sd,
               "corr_bias": np.corrcoef(np.log(d["carat"]), np.log(d["price"].clip(lower=1)))[0, 1] - true_corr,
               "slope_bias": _slope(d.assign(price=d["price"].clip(lower=1))) - true_slope,
               "rmse_log": np.nan, "mape": np.nan}
        if est is not None and mask.any():
            row["rmse_log"] = float(np.sqrt(np.mean((np.log(est.clip(lower=1)) - np.log(truth[mask])) ** 2)))
            row["mape"] = float(np.median(np.abs(est - truth[mask]) / truth[mask]))
        rows.append(row)
    return rows


def experiment_imputation(df: pd.DataFrame, reps: int = REPS, n: int = BENCH_ROWS) -> pd.DataFrame:
    rows = []
    for r in range(reps):
        base = df.sample(n, random_state=SEED + r).reset_index(drop=True)
        for mech in MECHANISMS:
            for rate in RATES:
                rows += imputation_once(base, mech, rate, SEED + r)
    return pd.DataFrame(rows)


def imputation_summary(res: pd.DataFrame) -> pd.DataFrame:
    g = res.groupby(["mechanism", "rate", "method"])
    out = g[["rmse_log", "mape", "mean_bias", "sd_ratio", "corr_bias", "slope_bias"]].mean().reset_index()
    ci = g["mean_bias"].apply(lambda x: bootstrap_mean_ci(x.to_numpy())).rename("mean_bias_ci").reset_index()
    return out.merge(ci, on=["mechanism", "rate", "method"])


def imputation_tests(res: pd.DataFrame) -> pd.DataFrame:
    """Her senaryoda yöntemler farklı mı? (Friedman, tekrarlar blok) ve en iyi iki yöntem arasında fark var mı?
    (Wilcoxon işaretli sıra). p değerleri Holm ile düzeltilir."""
    rows = []
    for (mech, rate), g in res[res["method"] != "listwise"].groupby(["mechanism", "rate"]):
        w = g.pivot(index="seed", columns="method", values="rmse_log")
        f = stats.friedmanchisquare(*[w[c] for c in w.columns])
        ranked = w.mean().sort_values()
        a, b = ranked.index[:2]
        wil = stats.wilcoxon(w[a], w[b])
        rows.append({"mechanism": mech, "rate": rate, "friedman": float(f.statistic), "p_friedman": float(f.pvalue),
                     "best": a, "second": b, "best_rmse": float(ranked.iloc[0]), "second_rmse": float(ranked.iloc[1]),
                     "p_wilcoxon": float(wil.pvalue), "best_wins": int((w[a] < w[b]).sum()), "reps": len(w)})
    out = pd.DataFrame(rows)
    out["p_friedman_holm"] = holm(out["p_friedman"].tolist())
    out["p_wilcoxon_holm"] = holm(out["p_wilcoxon"].tolist())
    return out


# ============================================================================ B: aykırı değer
def model_residual_outliers(d: pd.DataFrame, threshold: float = 3.5) -> pd.Series:
    """Alan bilgisi: fiyatı karat ve kaliteden tahmin eden robust bir modelin artıkları. Fiyat ×10 olunca tek
    başına makul görünebilir; ama *bu karat ve kalite için* makul değildir."""
    ok = (d["price"] > 0) & (d["carat"] > 0)
    dd = d[ok].assign(lp=np.log(d.loc[ok, "price"]), lc=np.log(d.loc[ok, "carat"]))
    fit = smf.quantreg("lp ~ lc + I(lc**2) + C(cut) + C(color) + C(clarity)", dd).fit(q=0.5, max_iter=2000)
    res = dd["lp"] - fit.predict(dd)
    mad = 1.4826 * (res - res.median()).abs().median()
    flag = pd.Series(False, index=d.index)
    flag[dd.index] = ((res - res.median()) / mad).abs() > threshold
    return flag


DETECTORS = {
    "IQR (Tukey)": lambda d: detect_outliers(d["price"], "iqr"),
    "z-skoru": lambda d: detect_outliers(d["price"], "zscore"),
    "Robust z (MAD)": lambda d: detect_outliers(d["price"], "robust_z"),
    "Log ölçekte robust z": lambda d: detect_outliers(d["price"], "log_robust_z"),
    "Isolation Forest": lambda d: detect_outliers(np.log(d[NUMERIC].clip(lower=1e-3)), "isolation_forest", contamination=0.02),
    "Model artığı (karat + kalite)": model_residual_outliers,
}


def experiment_outliers(df: pd.DataFrame, reps: int = OUTLIER_REPS, n: int = BENCH_ROWS, rate: float = 0.02) -> pd.DataFrame:
    rows = []
    for r in range(reps):
        base = df.sample(n, random_state=SEED + 100 + r).reset_index(drop=True)
        rng = np.random.default_rng(SEED + r)
        m = pd.Series(rng.random(n) < rate)
        fac = pd.Series(1.0, index=base.index)
        fac[m] = rng.choice([10, 100, 0.01], m.sum())
        d = base.assign(price=base["price"] * fac)
        for name, fn in DETECTORS.items():
            flag = fn(d)
            tp = int((flag & m).sum())
            fp = int((flag & ~m).sum())
            fn_ = int((~flag & m).sum())
            row = {"detector": name, "seed": r, "tp": tp, "fp": fp, "fn": fn_,
                   "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn_, 1)}
            row["f1"] = 2 * row["precision"] * row["recall"] / max(row["precision"] + row["recall"], 1e-9)
            for f in (10, 100, 0.01):
                sel = m & (fac == f)
                row[f"recall_x{f:g}"] = float((flag & sel).sum() / max(sel.sum(), 1))
            rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================ C: uçtan uca
def make_messy(base: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """Gerçekçi bir 'kirli dışa aktarım': her sütunda farklı türde sorunlar."""
    rng = np.random.default_rng(seed)
    d = base.copy()
    d["_id"] = np.arange(len(d))
    masks = {}
    price, masks["price_unit"] = inject.unit_errors(d["price"], 0.015, seed=seed)
    carat, masks["carat_unit"] = inject.unit_errors(d["carat"], 0.01, factors=(100,), seed=seed + 1)
    d["price"] = inject.format_chaos(price, seed=seed)
    d["carat"] = [f"{v:g} ct" if rng.random() < 0.3 else f"{v:g}" for v in carat]
    d["price"], masks["price_null"] = inject.null_tokens(d["price"], 0.03, seed=seed + 2)
    d["depth"], masks["depth_null"] = inject.null_tokens(d["depth"].astype(object), 0.05, seed=seed + 3)
    for i, c in enumerate(CATS):
        d[c], masks[f"{c}_typo"] = inject.typos(d[c], 0.05, seed=seed + 10 + i)
    d, masks["duplicate"] = inject.duplicates(d, 0.03, seed=seed + 20)
    return d, masks


def clean_diamonds(messy: pd.DataFrame, log=None) -> tuple[pd.DataFrame, dict]:
    """Kütüphane fonksiyonlarıyla kurulmuş temizlik hattı (gerçek değerleri görmez)."""
    d = normalize_nulls(messy, log=log)
    for c in ["price", "carat", "depth", "table", "x", "y", "z"]:
        d[c] = parse_number(d[c])
    maps = {}
    for c in CATS:
        d[c], maps[c] = consolidate_categories(d[c], min_count=20, threshold=0.7)
    dup = find_duplicates(d.drop(columns="_id"))
    d = d[dup["keep"].to_numpy()].reset_index(drop=True)
    # Ölçek hataları: karat 100 ile çarpılmışsa (nokta birimi) boyutlarla çelişir; düzeltilebilir
    vol_carat = d["x"] * d["y"] * d["z"] * 0.0061             # yaklaşık yoğunluk ilişkisi (karat ≈ hacim × 0,0061)
    carat_scale = (d["carat"] / vol_carat).between(50, 200)
    d.loc[carat_scale, "carat"] = d.loc[carat_scale, "carat"] / 100
    out = model_residual_outliers(d.dropna(subset=["price", "carat"]))
    out = out.reindex(d.index, fill_value=False)
    d.loc[out, "price"] = np.nan                               # şüpheli fiyat → eksik say, sonra doldur
    d = impute(d, ["price", "depth"], method="iterative", seed=SEED)
    return d, {"duplicates": dup, "carat_rescaled": int(carat_scale.sum()), "price_flagged": int(out.sum()), "maps": maps}


def naive_parse(messy: pd.DataFrame) -> pd.DataFrame:
    """'Hiçbir şey yapmadan' okuma: pd.to_numeric(errors='coerce') ve ham metin."""
    d = messy.copy()
    for c in ["price", "carat", "depth"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def cell_accuracy(d: pd.DataFrame, truth: pd.DataFrame, rel_tol: float = 0.01) -> dict:
    t = truth.set_index("_id")
    g = d.drop_duplicates("_id").set_index("_id")
    t = t.loc[g.index]
    acc = {}
    for c in ["price", "carat", "depth"]:
        v = pd.to_numeric(g[c], errors="coerce")
        acc[c] = float(((v - t[c]).abs() <= rel_tol * t[c].abs()).mean())
    for c in CATS:
        acc[c] = float((g[c].astype(str) == t[c].astype(str)).mean())
    return acc


def experiment_end_to_end(df: pd.DataFrame, n: int = 4000, reps: int = 5) -> dict:
    rows, dups, extras = [], [], []
    for r in range(reps):
        base = df.sample(n, random_state=SEED + 200 + r).reset_index(drop=True)
        truth = base.assign(_id=np.arange(len(base)))
        messy, masks = make_messy(base, seed=SEED + r)
        before = cell_accuracy(naive_parse(messy), truth)
        clean, info = clean_diamonds(messy)
        after = cell_accuracy(clean, truth)
        for c in before:
            rows.append({"seed": r, "column": c, "before": before[c], "after": after[c]})
        # Kopya grubunun hangi üyesinin tutulduğu önemli değil: silinen satırın kimliği başka bir satırda da
        # varsa doğru silme, yoksa yanlış (gerçek bir kaydı kaybettik)
        injected = int(masks["duplicate"].sum())
        flagged = ~info["duplicates"]["keep"].to_numpy()
        ids = messy["_id"].to_numpy()
        multi = pd.Series(ids).duplicated(keep=False).to_numpy()
        correct = int((flagged & multi).sum())
        dups.append({"seed": r, "precision": correct / max(flagged.sum(), 1), "recall": correct / max(injected, 1),
                     "injected": injected, "rows_after": len(clean), "rows_truth": len(base),
                     "ids_lost": int(len(base) - clean["_id"].nunique())})
        extras.append({"seed": r, "carat_rescaled": info["carat_rescaled"], "price_flagged": info["price_flagged"],
                       "carat_injected": int(masks["carat_unit"].sum()), "price_unit_injected": int(masks["price_unit"].sum())})
    acc = pd.DataFrame(rows)
    return {"accuracy": acc, "summary": acc.groupby("column")[["before", "after"]].mean(),
            "duplicates": pd.DataFrame(dups), "extras": pd.DataFrame(extras)}


def example_messy(df: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    base = df.sample(400, random_state=SEED).reset_index(drop=True)
    messy, masks = make_messy(base, seed=SEED)
    show = masks["price_unit"] | masks["cut_typo"] | masks["carat_unit"] | masks["price_null"]
    sel = messy[show.reindex(messy.index, fill_value=False)].head(n)
    return sel


def run(df: pd.DataFrame, fast: bool = False) -> dict:
    reps = 3 if fast else REPS
    imp = experiment_imputation(df, reps=reps, n=2000 if fast else BENCH_ROWS)
    out = experiment_outliers(df, reps=4 if fast else OUTLIER_REPS, n=2000 if fast else BENCH_ROWS)
    e2e = experiment_end_to_end(df, n=1500 if fast else 4000, reps=2 if fast else 5)
    return {"imputation": imp, "imputation_summary": imputation_summary(imp), "imputation_tests": imputation_tests(imp),
            "outliers": out, "outlier_summary": out.groupby("detector")[["precision", "recall", "f1", "recall_x10",
                                                                          "recall_x100", "recall_x0.01"]].mean(),
            "end_to_end": e2e, "example": example_messy(df)}
