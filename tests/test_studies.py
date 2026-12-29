"""Vaka çalışmalarının ana bulguları: README'deki iddialar hâlâ doğru mu?"""
import warnings

import pytest

from messyclean.data import read_cafe, read_diamonds
from messyclean.studies import benchmark, cafe


@pytest.fixture(scope="module")
def cafe_result():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cafe.run(read_cafe())


def test_cafe_raw_shape(cafe_result):
    assert cafe_result["raw_profile"]["rows"].iat[0] == 10_000
    assert cafe_result["complete_rows_before"] == pytest.approx(0.3089, abs=1e-4)


def test_cafe_recovery_is_exact(cafe_result):
    v = cafe_result["validation"]
    assert v["precision"] == 1.0
    assert v["recovery_rate"] > 0.7
    assert cafe_result["complete_rows_after"] > 0.94
    assert cafe_result["violations"] == 0


def test_cafe_missingness_consistent_with_mcar(cafe_result):
    assert (cafe_result["mechanism"]["p_holm"] > 0.05).all()
    assert cafe_result["mechanism"]["effect"].max() < 0.1


def test_cafe_listwise_deletion_loses_most_revenue(cafe_result):
    c = cafe_result["comparison"]
    assert c["revenue"]["listwise"] / c["revenue"]["clean"] < 0.35
    assert c["share_corr"] > 0.95


def test_cafe_ambiguous_items_named(cafe_result):
    items = set(cafe_result["final"]["item"])
    assert "Belirsiz: Cake / Juice" in items and "Belirsiz: Sandwich / Smoothie" in items


@pytest.fixture(scope="module")
def bench():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return benchmark.run(read_diamonds(), fast=True)


def test_benchmark_model_based_imputation_wins(bench):
    s = bench["imputation_summary"]
    for _, g in s[s["method"] != "listwise"].groupby(["mechanism", "rate"]):
        best = g.set_index("method")["rmse_log"].idxmin()
        assert best in ("knn", "iterative")


def test_benchmark_mean_imputation_shrinks_variance(bench):
    s = bench["imputation_summary"]
    row = s[(s["mechanism"] == "MCAR") & (s["rate"] == 0.5) & (s["method"] == "mean")]
    assert row["sd_ratio"].iat[0] < 0.8


def test_benchmark_domain_detector_best(bench):
    o = bench["outlier_summary"]
    assert o["f1"].idxmax() == "Model artığı (karat + kalite)"
    assert o.loc["Robust z (MAD)", "recall_x0.01"] == 0


def test_benchmark_end_to_end_improves_every_column(bench):
    s = bench["end_to_end"]["summary"]
    assert (s["after"] > s["before"]).all()
    assert s.loc["price", "after"] > 0.9
    assert bench["end_to_end"]["duplicates"]["recall"].min() == 1.0
