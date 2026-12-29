import pandas as pd

from messyclean.__main__ import clean_generic, main


def test_clean_generic(tmp_path):
    df = pd.DataFrame({"Fiyat (TL)": ["1.234,50", "N/A", "99", "99"], "Tarih": ["01.02.2023", "2023-02-03", "", ""],
                       "Şehir": [" izmir ", "Ankara", "x", "x"]})
    out = clean_generic(df)
    d = out["data"]
    assert list(d.columns) == ["fiyat", "tarih", "sehir"]
    assert d["fiyat"].iloc[0] == 1234.5
    assert len(d) == 3                                       # son satır kopya
    assert len(out["log"]) > 0


def test_cli_profile_and_clean(tmp_path, capsys):
    p = tmp_path / "x.csv"
    pd.DataFrame({"A b": ["1", "ERROR", "3"]}).to_csv(p, index=False)
    assert main(["profile", str(p)]) == 0
    assert "sayısal" in capsys.readouterr().out
    o = tmp_path / "y.csv"
    assert main(["clean", str(p), "-o", str(o)]) == 0
    assert pd.read_csv(o).columns.tolist() == ["a_b"]
