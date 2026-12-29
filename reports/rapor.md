# Messy Data Cleaner — Sonuç Raporu

> `python -m messyclean run` ile otomatik üretilir.

## 1. Vaka: Dirty Cafe Sales

İşlem alanları (ürün, adet, fiyat, toplam) tam olan satır oranı: %30,9 → %95,0. Aritmetik kural ihlali: 0.

| Sütun | Eksik (önce) | Eksik (sonra) |
|---|---:|---:|
| item | %9,7 | %4,8 |
| quantity | %4,8 | %0,2 |
| price_per_unit | %5,3 | %0,1 |
| total_spent | %5,0 | %0,2 |
| payment_method | %31,8 | %31,8 |
| location | %39,6 | %39,6 |
| transaction_date | %4,6 | %4,6 |

**Doğrulama:** 38.487 gizlenen değerin %77,8'i geri bulundu, doğruluk %100,0.

### Denetim günlüğü

| Adım | İşlem | Hücre |
|---|---|---:|
| sütun adları | snake_case | 8 |
| eksik işaretleri | işaret → NaN | 10.082 |
| tip dönüşümü | metin → sayı | 28.486 |
| tip dönüşümü | metin → tarih | 9.540 |
| kural tabanlı geri kazanım (tur 1) | item→fiyat | 479 |
| kural tabanlı geri kazanım (tur 1) | fiyat→ürün | 468 |
| kural tabanlı geri kazanım (tur 1) | toplam | 479 |
| kural tabanlı geri kazanım (tur 1) | adet | 456 |
| kural tabanlı geri kazanım (tur 1) | birim fiyat | 48 |
| kural tabanlı geri kazanım (tur 2) | fiyat→ürün | 21 |
| kalan eksikler | fiyatı iki ürüne ait → 'Belirsiz: A / B' | 474 |
| kalan eksikler | NaN → 'Bilinmiyor' | 7.145 |

### Eksiklik mekanizması testleri

| Eksik sütun | Değişken | Test | Cramér's V | p (Holm) |
|---|---|---|---:|---:|
| item | payment_method | ki-kare (sd=2) | 0,010 | 1,000 |
| item | location | ki-kare (sd=1) | 0,001 | 1,000 |
| item | quantity | ki-kare (sd=4) | 0,017 | 1,000 |
| item | month | ki-kare (sd=11) | 0,029 | 1,000 |
| quantity | item | ki-kare (sd=7) | 0,025 | 1,000 |
| quantity | payment_method | ki-kare (sd=2) | 0,004 | 1,000 |
| quantity | location | ki-kare (sd=1) | 0,010 | 1,000 |
| quantity | month | ki-kare (sd=11) | 0,034 | 1,000 |
| price_per_unit | item | ki-kare (sd=7) | 0,026 | 1,000 |
| price_per_unit | payment_method | ki-kare (sd=2) | 0,012 | 1,000 |
| price_per_unit | location | ki-kare (sd=1) | 0,009 | 1,000 |
| price_per_unit | quantity | ki-kare (sd=4) | 0,020 | 1,000 |
| price_per_unit | month | ki-kare (sd=11) | 0,036 | 1,000 |
| total_spent | item | ki-kare (sd=7) | 0,035 | 1,000 |
| total_spent | payment_method | ki-kare (sd=2) | 0,023 | 1,000 |
| total_spent | location | ki-kare (sd=1) | 0,001 | 1,000 |
| total_spent | quantity | ki-kare (sd=4) | 0,023 | 1,000 |
| total_spent | month | ki-kare (sd=11) | 0,040 | 1,000 |
| payment_method | item | ki-kare (sd=7) | 0,041 | 0,975 |
| payment_method | location | ki-kare (sd=1) | 0,002 | 1,000 |
| payment_method | quantity | ki-kare (sd=4) | 0,018 | 1,000 |
| payment_method | month | ki-kare (sd=11) | 0,034 | 1,000 |
| location | item | ki-kare (sd=7) | 0,049 | 0,096 |
| location | payment_method | ki-kare (sd=2) | 0,029 | 1,000 |
| location | quantity | ki-kare (sd=4) | 0,018 | 1,000 |
| location | month | ki-kare (sd=11) | 0,024 | 1,000 |
| transaction_date | item | ki-kare (sd=7) | 0,031 | 1,000 |
| transaction_date | payment_method | ki-kare (sd=2) | 0,009 | 1,000 |
| transaction_date | location | ki-kare (sd=1) | 0,010 | 1,000 |
| transaction_date | quantity | ki-kare (sd=4) | 0,013 | 1,000 |

### Analize etkisi

| Yaklaşım | Satır | Toplam ciro |
|---|---:|---:|
| Eksik içeren satırı sil | 3.089 | 27.605,5 |
| Gerekli sütunu eksik olanı sil | 8.579 | 76.623,5 |
| Temizlenmiş | 10.000 | 89.096,0 |

## 2. Kontrollü deneyler (diamonds)

### Doldurma hatası (log fiyatta RMSE)

| Mekanizma | Oran | Ortalama | Medyan | Grup medyanı | KNN | İteratif (MICE) |
|---|---|---:|---:|---:|---:|---:|
| MCAR | %10 | 1,130 | 1,018 | 1,010 | 0,262 | 0,261 |
| MCAR | %30 | 1,131 | 1,018 | 1,008 | 0,267 | 0,260 |
| MCAR | %50 | 1,126 | 1,015 | 1,007 | 0,267 | 0,259 |
| MAR | %10 | 1,068 | 1,488 | 1,397 | 0,282 | 0,295 |
| MAR | %30 | 1,136 | 1,609 | 1,464 | 0,292 | 0,305 |
| MAR | %50 | 1,264 | 1,718 | 1,620 | 0,297 | 0,303 |
| MNAR | %10 | 1,120 | 1,539 | 1,532 | 0,310 | 0,315 |
| MNAR | %30 | 1,197 | 1,648 | 1,541 | 0,320 | 0,309 |
| MNAR | %50 | 1,303 | 1,730 | 1,616 | 0,326 | 0,305 |

### Friedman ve Wilcoxon testleri

| Senaryo | Friedman χ² | p (Holm) | En iyi | İkinci | Wilcoxon p (Holm) |
|---|---:|---:|---|---|---:|
| MAR %10 | 38,7 | < 0,001 | KNN | İteratif (MICE) | 0,336 |
| MAR %30 | 39,3 | < 0,001 | KNN | İteratif (MICE) | 0,023 |
| MAR %50 | 38,0 | < 0,001 | KNN | İteratif (MICE) | 0,984 |
| MCAR %10 | 36,8 | < 0,001 | İteratif (MICE) | KNN | 0,984 |
| MCAR %30 | 38,7 | < 0,001 | İteratif (MICE) | KNN | 0,018 |
| MCAR %50 | 39,3 | < 0,001 | İteratif (MICE) | KNN | 0,018 |
| MNAR %10 | 37,0 | < 0,001 | KNN | İteratif (MICE) | 0,336 |
| MNAR %30 | 40,0 | < 0,001 | İteratif (MICE) | KNN | 0,018 |
| MNAR %50 | 39,3 | < 0,001 | İteratif (MICE) | KNN | 0,023 |

### Aykırı değer dedektörleri

| Dedektör | Kesinlik | Duyarlılık | F1 | ×10 | ×100 | ×0,01 |
|---|---:|---:|---:|---:|---:|---:|
| IQR (Tukey) | %15 | %56 | 0,24 | %68 | %100 | %0 |
| Isolation Forest | %5 | %6 | 0,05 | %3 | %7 | %7 |
| Log ölçekte robust z | %100 | %34 | 0,51 | %0 | %51 | %50 |
| Model artığı (karat + kalite) | %81 | %100 | 0,89 | %100 | %100 | %100 |
| Robust z (MAD) | %13 | %56 | 0,21 | %70 | %100 | %0 |
| z-skoru | %100 | %22 | 0,36 | %3 | %63 | %0 |

### Uçtan uca hücre doğruluğu

| Sütun | Ham okuma | Temizlik sonrası |
|---|---:|---:|
| carat | %69,8 | %100,0 |
| clarity | %95,2 | %99,3 |
| color | %95,2 | %96,9 |
| cut | %94,4 | %100,0 |
| depth | %94,9 | %98,9 |
| price | %47,9 | %95,3 |
