import numpy as np
import pandas as pd
import pytest

from messyclean import CleaningLog, Pipeline, find_duplicates, impute, normalize_nulls, profile
from messyclean.inject import make_missing, unit_errors
from messyclean.missing import little_mcar_test, missingness_association
from messyclean.nulls import null_token_counts
from messyclean.outliers import detect_outliers
from messyclean.rules import ArithmeticRule, LookupRule
from messyclean.stats_utils import bootstrap_mean_ci, holm


def test_normalize_nulls_tokens_and_log():
    df = pd.DataFrame({"a": ["1", "ERROR", "", "unknown", "N/A", "x"], "b": ["-1", "2", "3", "4", "5", "6"]})
    log = CleaningLog()
    out = normalize_nulls(df, log=log, numeric_sentinels={"b": (-1,)})
    assert out["a"].isna().sum() == 4
    assert out["b"].isna().sum() == 1
    assert log.to_frame()["cells"].sum() == 5
    assert df["a"].isna().sum() == 0                          # girdi değişmez


def test_null_token_counts():
    t = null_token_counts(pd.DataFrame({"a": ["", "ERROR", "ERROR", "ok"]}))
    assert dict(zip(t["token"], t["count"])) == {"error": 2, "<boş>": 1}


def test_profile_infers_kinds():
    df = pd.DataFrame({"n": ["1,5", "2", "3", "ERROR"] * 10, "d": ["2023-01-01", "2023-02-01", "", "2023-03-05"] * 10,
                       "c": ["a", "b", "a", "b"] * 10})
    p = profile(df).set_index("column")
    assert p.loc["n", "kind"] == "sayısal (metin)"
    assert p.loc["d", "kind"] == "tarih (metin)"
    assert p.loc["c", "kind"] == "kategorik"
    assert p.loc["n", "null_tokens"] == 10


def test_arithmetic_rule_fills_and_flags():
    df = pd.DataFrame({"t": [6.0, np.nan, 10.0, 8.0, 7.0], "q": [2.0, 3.0, np.nan, 2.0, 2.0], "p": [3.0, 2.0, 5.0, np.nan, 3.0]})
    r = ArithmeticRule("t", "q", "p", integer_a=True)
    out, n = r.repair(df)
    assert out["t"].tolist()[1] == 6.0 and out["q"].tolist()[2] == 2.0 and out["p"].tolist()[3] == 4.0
    assert r.violations(out).tolist() == [False, False, False, False, True]


def test_arithmetic_rule_integer_quantity():
    df = pd.DataFrame({"t": [7.0], "q": [np.nan], "p": [2.0]})
    out, _ = ArithmeticRule("t", "q", "p", integer_a=True).repair(df)
    assert np.isnan(out["q"].iat[0])                         # 3,5 adet olamaz → doldurulmaz


def test_lookup_rule_and_inverse():
    df = pd.DataFrame({"item": ["A", "A", "B", "C", np.nan, "A"], "price": [1.0, 1.0, 2.0, 2.0, 1.0, np.nan]})
    r = LookupRule("item", "price")
    assert r.learn(df) == {"A": 1.0, "B": 2.0, "C": 2.0}
    assert r.inverse(df) == {1.0: "A"}                       # 2,0 iki ürüne ait → ters eşleme yok
    out, n = r.repair(df)
    assert n == 1 and out["price"].iat[5] == 1.0


def test_find_duplicates_exact_and_near():
    df = pd.DataFrame({"a": ["x", "x", "X ", "y"], "b": [1.0, 1.0, 1.004, 2.0]})
    d = find_duplicates(df)
    assert d["kind"].tolist() == ["exact", "exact", "near", "unique"]
    assert d["keep"].tolist() == [True, False, False, True]


def test_detect_outliers_methods():
    rng = np.random.default_rng(0)
    s = pd.Series(np.r_[rng.normal(0, 1, 500), [15, -12]])
    for m in ("iqr", "zscore", "robust_z"):
        f = detect_outliers(s, m)
        assert f.iloc[-2:].all()
        assert f.iloc[:-2].mean() < 0.02
    with pytest.raises(ValueError):
        detect_outliers(s, "nope")


def test_log_robust_z_on_skewed():
    rng = np.random.default_rng(1)
    s = pd.Series(np.r_[rng.lognormal(7, 1, 1000), [3e6]])
    assert detect_outliers(s, "log_robust_z").iloc[-1]


@pytest.mark.parametrize("method", ["mean", "median", "group_median", "knn", "iterative"])
def test_impute_fills_only_target(method):
    rng = np.random.default_rng(2)
    x = rng.lognormal(0, 0.5, 300)
    df = pd.DataFrame({"x": x, "y": np.exp(1.5 * np.log(x) + rng.normal(0, 0.1, 300)) * 100, "g": rng.choice(["a", "b"], 300)})
    miss, mask = make_missing(df, "y", 0.2, "MCAR", seed=0)
    out = impute(miss, ["y"], method=method, by="g")
    assert out["y"].notna().all()
    assert (out.loc[~mask, "y"] == df.loc[~mask, "y"]).all()


def test_model_based_imputation_beats_mean():
    rng = np.random.default_rng(3)
    x = rng.lognormal(0, 0.6, 800)
    df = pd.DataFrame({"x": x, "y": np.exp(2 * np.log(x) + rng.normal(0, 0.1, 800)) * 50})
    miss, mask = make_missing(df, "y", 0.3, "MAR", driver="x", seed=1)
    err = {m: np.abs(np.log(impute(miss, ["y"], method=m).loc[mask, "y"]) - np.log(df.loc[mask, "y"])).mean()
           for m in ("mean", "iterative", "knn")}
    assert err["iterative"] < err["mean"] / 3 and err["knn"] < err["mean"] / 3


def test_missing_mechanisms_hit_target_rate():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"v": rng.lognormal(0, 1, 5000), "d": rng.lognormal(0, 1, 5000)})
    for mech in ("MCAR", "MAR", "MNAR"):
        _, m = make_missing(df, "v", 0.3, mech, driver="d", seed=5)
        assert abs(m.mean() - 0.3) < 0.03
    _, m = make_missing(df, "v", 0.3, "MNAR", seed=5)
    assert df.loc[m, "v"].median() > df.loc[~m, "v"].median()    # MNAR: büyük değer daha sık eksik


def test_little_mcar_detects_mar():
    rng = np.random.default_rng(6)
    x = rng.normal(0, 1, 2000)
    df = pd.DataFrame({"x": x, "y": x + rng.normal(0, 0.5, 2000)})
    mcar = df.copy()
    mcar.loc[rng.random(2000) < 0.3, "y"] = np.nan
    mar = df.copy()
    mar.loc[df["x"] > 0.5, "y"] = np.nan
    assert little_mcar_test(mcar)["p_value"] > 0.01
    assert little_mcar_test(mar)["p_value"] < 1e-6


def test_missingness_association():
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"g": rng.choice(["a", "b"], 1000), "v": rng.normal(0, 1, 1000)})
    df.loc[(df["g"] == "a") & (rng.random(1000) < 0.5), "v"] = np.nan
    a = missingness_association(df, "v", ["g"])
    assert a["p_value"].iat[0] < 1e-6 and a["effect"].iat[0] > 0.2


def test_unit_errors_mask():
    s = pd.Series(np.arange(1, 1001, dtype=float))
    out, m = unit_errors(s, 0.05, seed=0)
    assert (out[~m] == s[~m]).all() and (out[m] != s[m]).all()


def test_pipeline_logs_steps():
    df = pd.DataFrame({"a": ["1", "ERROR", "3"], "b": ["x", "x", "x"]})
    p = Pipeline().add("nulls", normalize_nulls).add("drop", lambda d: d.dropna())
    out = p.run(df)
    assert len(out) == 2
    f = p.log.summary()
    assert set(f["step"]) == {"eksik işaretleri", "drop"}


def test_holm_and_bootstrap():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    lo, hi = bootstrap_mean_ci(np.arange(100))
    assert lo < 49.5 < hi
