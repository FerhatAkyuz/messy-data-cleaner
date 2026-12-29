import numpy as np
import pandas as pd
import pytest

from messyclean.parse import parse_bool, parse_date, parse_number
from messyclean.text import clean_column_names, consolidate_categories, levenshtein, normalize_text


@pytest.mark.parametrize("text,expected", [
    ("1.234,56", 1234.56), ("1,234.56", 1234.56), ("$326", 326.0), ("3,25", 3.25), ("1,234", 1234.0),
    ("12k", 12_000.0), ("(45)", -45.0), ("15%", 0.15), ("0.31 ct", 0.31), ("R$ 1.200,50", 1200.5),
    ("-7.5", -7.5), ("2,5 kg", 2.5), ("1.234.567", 1_234_567.0), (" 4.0 USD", 4.0), ("€12", 12.0),
])
def test_parse_number_formats(text, expected):
    assert parse_number(pd.Series([text])).iat[0] == pytest.approx(expected)


@pytest.mark.parametrize("text", ["abc", "1.2.3", "", "12-34"])
def test_parse_number_rejects_garbage(text):
    assert np.isnan(parse_number(pd.Series([text])).iat[0])


def test_parse_number_explicit_decimal():
    assert parse_number(pd.Series(["1,234"]), decimal=",").iat[0] == pytest.approx(1.234)


def test_parse_number_numeric_passthrough():
    s = pd.Series([1, 2, None])
    assert parse_number(s).tolist()[:2] == [1.0, 2.0]


def test_parse_date_mixed_and_dayfirst_inference():
    s = pd.Series(["2023-03-04", "04.03.2023", "25/12/2023", "03/04/2023", "Mar 4, 2023", "x"])
    out = parse_date(s)
    assert out.iloc[0] == pd.Timestamp("2023-03-04")
    assert out.iloc[1] == pd.Timestamp("2023-03-04")
    assert out.iloc[3] == pd.Timestamp("2023-04-03")          # '25/12' gün-önce kanıtı: 03/04 → 3 Nisan
    assert pd.isna(out.iloc[5])


def test_parse_date_monthfirst_when_evidence():
    out = parse_date(pd.Series(["12/25/2023", "03/04/2023"]))
    assert out.iloc[1] == pd.Timestamp("2023-03-04")


def test_parse_bool_turkish_and_english():
    out = parse_bool(pd.Series(["Evet", "no", "1", "hayır", "belki"]))
    assert out.tolist()[:4] == [True, False, True, False]
    assert pd.isna(out.iloc[4])


def test_clean_column_names():
    assert clean_column_names(["Transaction ID", "Price Per Unit", "Fiyat (₺)", "priceUSD", "Öğrenci No", "Transaction ID", "2023"]) == \
        ["transaction_id", "price_per_unit", "fiyat", "price_usd", "ogrenci_no", "transaction_id_2", "c_2023"]


def test_normalize_text():
    assert normalize_text(pd.Series(["  very   GOOD "])).iat[0] == "Very Good"


def test_damerau_levenshtein_transposition():
    assert levenshtein("ideal", "idael") == 1
    assert levenshtein("kitten", "sitting") == 3


def test_consolidate_categories_fixes_typos_and_keeps_canonical_case():
    s = pd.Series(["Very Good"] * 20 + ["Ideal"] * 30 + ["very good", "VERY GOOD ", " Ideal", "Idael", "Vry Good"] + ["Premium"] * 9)
    out, table = consolidate_categories(s)
    assert set(out.unique()) == {"Very Good", "Ideal", "Premium"}
    assert (out == "Ideal").sum() == 32
    assert {"value", "mapped_to", "similarity"} <= set(table.columns)


def test_consolidate_leaves_unrelated_values():
    s = pd.Series(["Cash"] * 10 + ["Credit Card"] * 10 + ["Bitcoin"])
    out, _ = consolidate_categories(s)
    assert "Bitcoin" in set(out.str.title())
