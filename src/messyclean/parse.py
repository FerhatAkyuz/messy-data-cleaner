"""Metin olarak gelmiş sayı, tarih ve mantıksal değerleri sağlam biçimde çözümleme."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_CURRENCY = re.compile(r"r\$|[\$€£₺¥]|\b(?:usd|eur|try|tl|gbp|brl)\b", re.I)
_SUFFIX = {"k": 1e3, "m": 1e6, "bn": 1e9, "b": 1e9, "bin": 1e3, "milyon": 1e6}
_NUM = re.compile(r"^([+-]?)([\d.,\s']*\d)?\s*(k|m|bn|b|bin|milyon)?$", re.I)


def _one_number(text: str, decimal: str | None) -> float:
    t = str(text).strip().lower()
    if not t:
        return np.nan
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()")
    pct = t.endswith("%")
    t = _CURRENCY.sub("", t.rstrip("%")).strip()
    t = re.sub(r"\s*(ct|carat|kg|g|cm|mm|adet|pcs|units?)\.?$", "", t).strip()   # sondaki birimler
    m = _NUM.match(t)
    if not m or m.group(2) is None:
        return np.nan
    sign, body, suf = m.groups()
    body = body.replace(" ", "").replace("'", "")
    dec = decimal or _guess_decimal(body)
    thou = "." if dec == "," else ","
    int_part = body.split(dec)[0] if body.count(dec) == 1 else body
    if thou in int_part:                                     # binlik gruplar 3'er rakam olmalı: '1.2.3' geçersiz
        groups = int_part.split(thou)
        if not (1 <= len(groups[0].lstrip("+-")) <= 3 and all(len(g) == 3 for g in groups[1:])):
            return np.nan
    if dec == ",":
        body = body.replace(".", "").replace(",", ".")
    else:
        body = body.replace(",", "")
    if body.count(".") > 1:
        return np.nan
    try:
        v = float(body)
    except ValueError:
        return np.nan
    if suf:
        v *= _SUFFIX[suf.lower()]
    if pct:
        v /= 100
    if sign == "-" or neg:
        v = -v
    return v


def _guess_decimal(body: str) -> str:
    """Ondalık ayırıcıyı tahmin eder.

    '1.234,5' → ','  ·  '1,234.5' → '.'  ·  '3,25' → ','  ·  '1,234' → '.' (binlik)  ·  '1.234.567' → ','
    Tek virgülden sonra tam 3 rakam varsa ('1,234') ABD binlik ayırıcısı kabul edilir; bu belirsiz durum
    için sütunun biçimi biliniyorsa ``decimal`` parametresi verilmelidir.
    """
    if "," in body and "." in body:
        return "," if body.rfind(",") > body.rfind(".") else "."
    if body.count(",") > 1:
        return "."
    if body.count(",") == 1:
        head, tail = body.split(",")
        return "." if len(tail) == 3 and 1 <= len(head) <= 3 else ","
    if body.count(".") > 1:
        return ","
    return "."


def parse_number(s: pd.Series, decimal: str | None = None) -> pd.Series:
    """Para birimi, binlik ayırıcı, yüzde, k/m son eki, parantezli negatif ve birim içeren metinleri sayıya çevirir.

    ``decimal`` verilmezse her değer için ondalık ayırıcı tahmin edilir; tek bir sütunda Avrupa ve ABD biçimi
    karışık geldiğinde bu gereklidir. Çözümlenemeyen değerler NaN olur.
    """
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    return s.map(lambda x: np.nan if pd.isna(x) else _one_number(x, decimal)).astype(float)


_DATE_FORMATS = ["%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%d-%m-%Y", "%Y%m%d", "%d %b %Y",
                 "%b %d, %Y", "%d %B %Y", "%B %d, %Y", "%Y-%m-%d %H:%M:%S", "%d.%m.%Y %H:%M"]


def parse_date(s: pd.Series, formats=None, dayfirst: bool | None = None) -> pd.Series:
    """Birden çok biçimi sırayla dener. Belirsiz '03/04/2023' için ``dayfirst`` belirtilmezse sütundaki
    açık örneklerden (gün > 12) çıkarım yapılır."""
    formats = list(formats or _DATE_FORMATS)
    txt = s.astype("string").str.strip()
    if dayfirst is None:
        parts = txt.str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}")
        a, b = pd.to_numeric(parts[0], errors="coerce"), pd.to_numeric(parts[1], errors="coerce")
        dayfirst = bool((a > 12).sum() >= (b > 12).sum())
    if not dayfirst:
        formats.remove("%m/%d/%Y")
        formats.insert(formats.index("%d/%m/%Y"), "%m/%d/%Y")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for f in formats:
        todo = out.isna() & txt.notna()
        if not todo.any():
            break
        out[todo] = pd.to_datetime(txt[todo], format=f, errors="coerce")
    return out


_TRUE = {"true", "t", "yes", "y", "1", "evet", "e", "doğru", "var", "x", "✓"}
_FALSE = {"false", "f", "no", "n", "0", "hayır", "h", "yanlış", "yok"}


def parse_bool(s: pd.Series) -> pd.Series:
    t = s.astype("string").str.strip().str.lower()
    return pd.Series(np.where(t.isin(_TRUE), True, np.where(t.isin(_FALSE), False, None)), index=s.index, dtype="boolean")
