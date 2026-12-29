"""Eksik veri: mekanizma teşhisi (MCAR testleri) ve doldurma (imputasyon) yöntemleri."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.preprocessing import StandardScaler

IMPUTERS = ("mean", "median", "group_median", "knn", "iterative")


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    m = df.isna()
    return pd.DataFrame({"missing": m.sum(), "share": m.mean()}).sort_values("share", ascending=False)


def missing_patterns(df: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    m = df.isna().astype(int)
    p = m.value_counts().head(top).reset_index(name="rows")
    p["share"] = p["rows"] / len(df)
    return p


def little_mcar_test(df: pd.DataFrame) -> dict:
    """Little (1988) MCAR testi, sayısal sütunlar için.

    H0: veri tamamen rastgele eksik (MCAR). Her eksiklik deseninde gözlenen ortalamaların, tüm veriden
    tahmin edilen ortalamalardan sapması ki-kare istatistiğinde toplanır. Ortalama ve kovaryans, eksik
    gözlemleri dışlamadan EM yerine çift bazlı (pairwise) tahminle elde edilir; büyük örneklemde EM'e yakın
    sonuç verir.
    """
    X = df.select_dtypes("number")
    X = X.loc[:, X.notna().any()]
    mu = X.mean()
    S = X.cov()
    pat = X.isna()
    keys = pat.apply(lambda r: tuple(r), axis=1)
    d2, dof = 0.0, 0
    for k, idx in keys.groupby(keys).groups.items():
        obs = [c for c, miss in zip(X.columns, k) if not miss]
        if not obs:
            continue
        sub = X.loc[idx, obs]
        diff = (sub.mean() - mu[obs]).to_numpy()
        Sinv = np.linalg.pinv(S.loc[obs, obs].to_numpy())
        d2 += len(sub) * diff @ Sinv @ diff
        dof += len(obs)
    dof -= X.shape[1]
    p = float(stats.chi2.sf(d2, dof)) if dof > 0 else float("nan")
    return {"statistic": float(d2), "dof": int(dof), "p_value": p, "patterns": int(keys.nunique())}


def cramers_v(table: pd.DataFrame) -> float:
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1)))) if min(r, k) > 1 else 0.0


def missingness_association(df: pd.DataFrame, target: str, against=None) -> pd.DataFrame:
    """``target`` sütununun eksik olması, diğer sütunların değerleriyle ilişkili mi?

    Kategorik sütunlar için ki-kare bağımsızlık testi + Cramér's V, sayısal sütunlar için Mann–Whitney U +
    rank-biserial korelasyon. Hiçbir ilişki yoksa MCAR ile tutarlı; ilişki varsa en az MAR.
    """
    miss = df[target].isna()
    rows = []
    for c in against or [c for c in df.columns if c != target]:
        x = df[c]
        ok = x.notna()
        if ok.sum() < 20 or miss[ok].nunique() < 2:
            continue
        if pd.api.types.is_numeric_dtype(x):
            a, b = x[ok & miss], x[ok & ~miss]
            u, p = stats.mannwhitneyu(a, b)
            eff = 2 * u / (len(a) * len(b)) - 1
            rows.append({"column": c, "test": "Mann–Whitney U", "statistic": float(u), "p_value": float(p),
                         "effect": float(eff), "effect_name": "rank-biserial r"})
        else:
            tab = pd.crosstab(x[ok], miss[ok])
            if tab.shape[0] < 2:
                continue
            chi2, p, dof, _ = stats.chi2_contingency(tab, correction=False)
            rows.append({"column": c, "test": f"ki-kare (sd={dof})", "statistic": float(chi2), "p_value": float(p),
                         "effect": cramers_v(tab), "effect_name": "Cramér's V"})
    return pd.DataFrame(rows)


def impute(df: pd.DataFrame, columns, method: str = "median", by: str | None = None, k: int = 5,
           seed: int = 0, log_skewed: bool = True) -> pd.DataFrame:
    """Seçili sayısal sütunları doldurur. Yöntemler: mean, median, group_median (``by`` gruplarında medyan),
    knn (standartlaştırılmış uzayda k komşu), iterative (MICE benzeri, her sütun diğerlerinden regresyonla).

    ``log_skewed``: knn ve iterative için, pozitif ve sağa çarpık (çarpıklık > 1) sütunlar log ölçeğinde
    modellenir. Fiyat gibi değişkenlerde doğrusal ilişki log ölçeğinde kurulduğu için hatayı belirgin azaltır.
    """
    out = df.copy()
    columns = list(columns)
    if method in ("mean", "median"):
        for c in columns:
            out[c] = out[c].fillna(getattr(out[c], method)())
        return out
    if method == "group_median":
        if by is None:
            raise ValueError("group_median için 'by' gerekli")
        for c in columns:
            out[c] = out[c].fillna(out.groupby(by)[c].transform("median")).fillna(out[c].median())
        return out
    num = out.select_dtypes("number").columns.tolist()
    X = out[num].astype(float).copy()
    logged = [c for c in num if log_skewed and (X[c].dropna() > 0).all() and X[c].skew() > 1]
    X[logged] = np.log(X[logged])
    sc = StandardScaler().fit(X)
    Z = pd.DataFrame(sc.transform(X), columns=num, index=X.index)
    if method == "knn":
        filled = KNNImputer(n_neighbors=k).fit_transform(Z)
    elif method == "iterative":
        filled = IterativeImputer(max_iter=15, random_state=seed, sample_posterior=False).fit_transform(Z)
    else:
        raise ValueError(f"bilinmeyen yöntem: {method}")
    back = pd.DataFrame(sc.inverse_transform(filled), columns=num, index=X.index)
    back[logged] = np.exp(back[logged])
    for c in columns:
        out[c] = out[c].fillna(back[c])
    return out
