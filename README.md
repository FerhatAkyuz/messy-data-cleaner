# 🧹 Messy Data Cleaner

[![CI](https://github.com/FerhatAkyuz/messy-data-cleaner/actions/workflows/ci.yml/badge.svg)](https://github.com/FerhatAkyuz/messy-data-cleaner/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-3776AB)
![Testler](https://img.shields.io/badge/testler-61-success)
![Lisans](https://img.shields.io/badge/lisans-MIT-lightgrey)

Gerçek hayattaki veri nadiren temiz gelir: aynı "eksik" bilgi üç farklı şekilde yazılır, sayılar `$1,234.50` ile `1.234,50` arasında
gidip gelir, `Very Good` bazen `Vry Good` olur, fiyatlar kuruş–lira karışıklığıyla 100 kat sapar. Bu proje iki şey sunuyor:

1. **`messyclean`**: bu sorunlar için yeniden kullanılabilir, test edilmiş bir Python kütüphanesi. Her adım bir denetim
   günlüğüne yazılıyor: hangi adım, hangi sütunda, kaç hücreyi değiştirdi.
2. **Kanıt:** yöntemlerin ne kadar iyi çalıştığını gösteren iki vaka çalışması. Biri gerçek bir kirli veri seti, diğeri
   **gerçek değerlerin bilindiği** kontrollü deneyler. Temizlik yöntemleri burada tahminle değil, ölçümle karşılaştırılıyor.

![Özet](figures/00_ozet.png)

---

## İçindekiler

1. [Amaç ve sorular](#1-amaç-ve-sorular)
2. [Kütüphane](#2-kütüphane)
3. [Vaka 1: Dirty Cafe Sales](#3-vaka-1-dirty-cafe-sales)
4. [Vaka 2: Kontrollü deneyler](#4-vaka-2-kontrollü-deneyler)
5. [İstatistiksel testler: özet](#5-istatistiksel-testler-özet)
6. [Pratik dersler: hangi durumda ne yapmalı?](#6-pratik-dersler-hangi-durumda-ne-yapmalı)
7. [Sınırlılıklar](#7-sınırlılıklar)
8. [Kurulum ve kullanım](#8-kurulum-ve-kullanım)
9. [Proje yapısı](#9-proje-yapısı)

---

## 1. Amaç ve sorular

Veri temizliği çoğu zaman "eksikleri sil, kalanı ortalamayla doldur" diye geçiştirilir. Bu projede o kararların bedeli ölçülüyor.

| Soru | Nerede cevaplanıyor |
|---|---|
| Eksik bir değer tahmin edilmeden, başka sütunlardan *kesin* olarak hesaplanabilir mi? | Vaka 1, §3.3 |
| Eksiklikler rastgele mi (MCAR), yoksa bir şeye bağlı mı? Bu neden önemli? | Vaka 1, §3.4 |
| Eksik satırları silmek analizin sonucunu ne kadar değiştirir? | Vaka 1, §3.5 |
| Eksiklik mekanizması (MCAR / MAR / MNAR) ve oranı değişince hangi doldurma yöntemi kazanır? | Vaka 2, §4.1 |
| Ortalama ile doldurmanın görünmeyen bedeli ne? | Vaka 2, §4.2 |
| Birim hatalarını (×10, ×100, ×0,01) hangi aykırı değer yöntemi yakalar? | Vaka 2, §4.3 |
| Tüm sorunlar aynı anda olduğunda bir temizlik hattı ne kadar doğru veri üretir? | Vaka 2, §4.4 |

---

## 2. Kütüphane

```python
from messyclean import (profile, normalize_nulls, parse_number, parse_date, consolidate_categories,
                        find_duplicates, detect_outliers, impute, ArithmeticRule, LookupRule, Pipeline)
```

| Modül | Ne yapar | Öne çıkan ayrıntı |
|---|---|---|
| `profile` | Sütun tipi çıkarımı, eksik işareti sayısı, tekil değer | "Metin ama aslında sayı/tarih" sütunlarını tanır |
| `nulls` | `""`, `ERROR`, `UNKNOWN`, `N/A`, `?`, `#N/A`, `-1` … → `NaN` | Sütuna özgü sayısal işaretler (`{"puan": (-1,)}`) |
| `parse` | `parse_number`, `parse_date`, `parse_bool` | Ondalık ayırıcı *her değer için* tahmin edilir; `1.2.3` gibi geçersiz gruplamayı reddeder; tarihlerde gün/ay sırası sütundaki açık örneklerden çıkarılır |
| `text` | Sütun adları, metin normalizasyonu, kategori birleştirme | Damerau–Levenshtein: `Idael` → `Ideal` tek işlem; kanonik yazım en sık görülen biçimden |
| `rules` | `ArithmeticRule` (toplam = a × b), `LookupRule` (ürün → fiyat) | Ters eşleme yalnızca *tekil* olduğunda; tamsayı adet kontrolü |
| `missing` | Little MCAR testi, eksiklik–değişken ilişkisi, 5 doldurma yöntemi | KNN ve iteratif doldurma çarpık sütunları log ölçeğinde modeller |
| `outliers` | IQR, z-skoru, robust z (MAD), log robust z, Isolation Forest | |
| `duplicates` | Tam ve yakın kopyalar | Normalize edilmiş metin + yuvarlanmış sayı anahtarı |
| `log`, `pipeline` | Denetim günlüğü, adım adım temizlik hattı | Fonksiyon günlük almıyorsa hat hücre farkını kendisi kaydeder |
| `inject` | Kontrollü hata enjeksiyonu | MCAR / MAR / MNAR, birim hatası, yazım hatası, biçim karmaşası, kopya |

Kütüphane girdiyi asla yerinde değiştirmiyor; her fonksiyon yeni bir tablo döndürüyor. Komut satırından da kullanılabiliyor:

```bash
python -m messyclean profile veri.csv                  # hızlı teşhis
python -m messyclean clean veri.csv -o temiz.csv       # güvenli varsayılan temizlik + günlük
```

---

## 3. Vaka 1: Dirty Cafe Sales

[Dirty Cafe Sales](https://www.kaggle.com/datasets/ahmedmohamed2003/cafe-sales-dirty-data-for-cleaning-training) bir kafenin
2023 yılına ait **10.000 satış işlemi**: ürün, adet, birim fiyat, toplam tutar, ödeme yöntemi, konum ve tarih.

### 3.1 Teşhis

![Kirlilik haritası](figures/01_kirlilik_haritasi.png)

`pd.read_csv` ile varsayılan ayarlarla okunduğunda `ERROR` ve `UNKNOWN` geçerli metin sayılıyor, sayısal sütunlar `object` tipinde
kalıyor. Teşhis için her hücre metin olarak okundu. Sonuç: **10.082 hücrede** üç farklı "eksik" yazımı var (boş, `ERROR`,
`UNKNOWN`). Konum sütununun %39,6'sı ve ödeme yönteminin %31,8'i eksik. **Satırların yalnızca %30,9'u** tamamen temiz.

### 3.2 Temizlik hattı ve denetim günlüğü

| Adım | İşlem | Hücre |
|---|---|---:|
| Sütun adları | `Price Per Unit` → `price_per_unit` | 8 sütun |
| Eksik işaretleri | boş / `ERROR` / `UNKNOWN` → `NaN` | 10.082 |
| Tip dönüşümü | metin → sayı (adet, fiyat, toplam) | 28.486 |
| Tip dönüşümü | metin → tarih | 9.540 |
| Kural tabanlı geri kazanım, tur 1 | ürün → fiyat · fiyat → ürün · toplam · adet · birim fiyat | 479 · 468 · 479 · 456 · 48 |
| Kural tabanlı geri kazanım, tur 2 | fiyat → ürün (tur 1'de hesaplanan fiyatlardan) | 21 |
| Kalan eksikler | fiyatı iki ürüne ait → `Belirsiz: Cake / Juice` gibi | 474 |
| Kalan eksikler | kategorik `NaN` → `Bilinmiyor` | 7.145 |

Tam günlük: [`reports/kafe_denetim_gunlugu.csv`](reports/kafe_denetim_gunlugu.csv)

### 3.3 Tahmin değil hesap: kural tabanlı geri kazanım

![Geri kazanım](figures/02_kural_tabanli_geri_kazanim.png)

Veride iki kesin ilişki var:

- **Her ürünün tek bir fiyatı var** (Coffee 2, Tea 1,5, Salad 5 …; eşlemenin saflığı %100). Ürün biliniyorsa fiyat da biliniyor.
  Fiyat *tek bir ürüne* aitse tersi de geçerli. 3 $ hem Cake hem Juice'a ait olduğu için bu yönde eşleme yapılmıyor.
- **Toplam = adet × birim fiyat** (tamamen dolu satırlarda ihlal sayısı: 0). Üçünden ikisi biliniyorsa üçüncüsü hesaplanıyor;
  adetin tamsayı olması da kontrol ediliyor.

Kurallar birbirini besliyor: 1. turda hesaplanan fiyatlardan 2. turda 21 ürün daha bulunuyor. Sonuçta işlem alanları
(ürün, adet, fiyat, toplam) tam olan satır oranı **%30,9'dan %95,0'a** çıkıyor.

**Doğrulama.** Kuralların gerçekten doğru değer bulduğunu kanıtlamak için tamamen temiz 3.089 satırda değerler gerçek veridekiyle
aynı oranlarda gizlendi ve kurallarla geri bulundu (20 tekrar, 38.487 gizlenen değer):

| Sütun | Geri bulunan | Doğruluk |
|---|---:|---:|
| Birim fiyat | %99 | %100 |
| Toplam tutar | %95 | %100 |
| Adet | %95 | %100 |
| Ürün | %49 | %100 |

Ürünün yarısı bulunabiliyor, çünkü 3 $ ve 4 $ fiyatları ikişer ürüne ait. Bu durumda ürünü tahmin etmek yerine
`Belirsiz: Cake / Juice` yazmak bilgiyi kaybetmeden dürüst kalıyor.

### 3.4 Eksiklikler rastgele mi?

![Eksiklik mekanizması](figures/03_eksiklik_mekanizmasi.png)

Kurallarla bulunamayan eksikler (ödeme yöntemi %31,8, konum %39,6, tarih %4,6) için iki seçenek var: tahmin etmek ya da
"Bilinmiyor" olarak bırakmak. Doğru karar eksikliğin **mekanizmasına** bağlı:

- **MCAR** (tamamen rastgele): eksiklik hiçbir şeye bağlı değil. Gözlenen değerlerle yapılan analiz yansız.
- **MAR**: eksiklik gözlenen başka bir değişkene bağlı (ör. nakit ödemelerde konum daha sık boş). Diğer değişkenlerle düzeltilebilir.
- **MNAR**: eksiklik değerin kendisine bağlı. Veriden düzeltilemez.

Her eksik sütun için, eksik olup olmaması ile diğer değişkenler arasında **ki-kare bağımsızlık testi** yapıldı (29 test, Holm
düzeltmesi). Hiçbir test anlamlı çıkmadı. En güçlü ilişki bile **Cramér's V = 0,049** (ihmal edilebilir sınırı 0,1). Veri
MCAR ile tutarlı. Bu yüzden ödeme yöntemi ve konum tahmin edilmedi, açık bir `Bilinmiyor` kategorisi olarak bırakıldı. Ödeme
yöntemlerinin *oranları* gözlenen değerlerden yansız tahmin edilebilir.

### 3.5 Temizliğin analize etkisi

![Analize etkisi](figures/04_temizligin_analize_etkisi.png)

Aynı soru ("kafenin yıllık cirosu ne?") üç farklı yaklaşımla soruldu:

| Yaklaşım | Kalan satır | Ciro |
|---|---:|---:|
| Herhangi bir hücresi eksik satırı sil (`dropna()`) | 3.089 | 27,6 bin $ |
| Yalnızca ürün veya toplamı eksik olanı sil | 8.579 | 76,6 bin $ |
| **Temizlenmiş** (kural tabanlı geri kazanım) | 10.000 | **89,1 bin $** |

`dropna()` cironun yalnızca **%31'ini** görüyor. Eksikler MCAR olduğu için ürünlerin *sıralaması* değişmiyor (Spearman ρ = 1),
ama toplamlar, tahminler ve "kaç kahve sattık?" gibi her mutlak soru üç kat eksik çıkıyor.

---

## 4. Vaka 2: Kontrollü deneyler

Gerçek kirli veride doğru cevabı bilmeyiz. Bu yüzden temiz bir veri setine ([seaborn diamonds](https://github.com/mwaskom/seaborn-data),
53.940 elmas: karat, kesim, renk, berraklık, boyutlar, fiyat) **bilinen hatalar enjekte edildi** ve temizlik yöntemlerinin gerçeği
ne kadar geri bulduğu ölçüldü. Her deney farklı rastgele örneklemlerle tekrarlandı.

### 4.1 Eksik değer doldurma: hangi yöntem, hangi durumda?

Fiyat sütununda eksiklikler üç mekanizmayla oluşturuldu: **MCAR** (her elmas eşit olasılıkla), **MAR** (büyük taşların fiyatı
daha sık eksik; eksiklik gözlenen karata bağlı) ve **MNAR** (pahalı taşların fiyatı daha sık eksik; eksiklik fiyatın kendisine bağlı).
Bunlar %10, %30 ve %50 oranlarında, 6.000 elmaslık 10 örneklemde, 5 doldurma yöntemiyle denendi (toplam 450 doldurma).

![Doldurma hatası](figures/05_doldurma_hatasi.png)

| Log fiyatta RMSE | Ortalama | Medyan | Grup medyanı | KNN | İteratif (MICE) |
|---|---:|---:|---:|---:|---:|
| MCAR %30 | 1,13 | 1,02 | 1,01 | 0,27 | **0,26** |
| MAR %30 | 1,14 | 1,61 | 1,46 | **0,29** | 0,30 |
| MNAR %30 | 1,20 | 1,65 | 1,54 | 0,32 | **0,31** |

KNN ve iteratif doldurma, ortalama ve medyana göre **4,4 kat daha az hata** yapıyor. İkisi de diğer sütunları (karat ve boyutlar)
kullanıyor. Her senaryoda **Friedman testi** yöntemlerin farklı olduğunu gösteriyor (9 senaryonun hepsinde χ² ≈ 37–40, Holm
düzeltmeli p < 0,001). En iyi iki yöntem arasındaki farkı ise **Wilcoxon işaretli sıra testi** 9 senaryonun 5'inde anlamlı buluyor
(Holm düzeltmeli p < 0,05); bunların dördünde iteratif, birinde KNN önde. Pratikte ikisi de iyi bir seçim. Grup medyanı (aynı
berraklıktaki taşların medyanı) büyük taşları yine küçük taşların fiyatıyla dolduruyor; MAR ve MNAR'da ortalamadan bile kötü.

**Teknik not:** Fiyat sağa çok çarpık (326–18.823 $). İteratif doldurma ilk denemede ham dolar ölçeğinde MCAR'da beklenenden
kötü çıktı (RMSE 0,75–0,90); doğrusal model uç tahminler üretiyordu. Çarpık sütunlar log ölçeğinde modellenince hata 0,26'ya
indi. Bu seçenek kütüphanede varsayılan (`log_skewed=True`).

### 4.2 Sessiz hasar: hata sadece doldurulan hücrelerde değil

![Sessiz hasar](figures/06_sessiz_hasar.png)

Doldurmanın asıl tehlikesi sonraki analizlerde ortaya çıkıyor. %30 eksiklikte:

| | Ortalama fiyat yanlılığı | Std. sapma / gerçek | Karat–fiyat eğimi sapması |
|---|---:|---:|---:|
| **Ortalama ile doldurma, MCAR** | %0 | **0,84** | **−0,50** |
| Ortalama ile doldurma, MAR | −%38 | 0,54 | −0,64 |
| Satır silme, MAR | −%38 | 0,65 | 0,00 |
| İteratif, MAR | +%4 | 1,16 | +0,04 |
| İteratif, MNAR | −%6 | 0,96 | −0,04 |
| KNN, MNAR | −%9 | 0,84 | −0,07 |

- **Ortalama ile doldurma** MCAR'da ortalamayı tutturuyor. Ama dağılımı %16 daraltıyor ve karat–fiyat eğimini (gerçek değer 1,68)
  0,50 düşürüyor; ilişki üçte bir oranında zayıflıyor. "Ortalama değişmedi" diye güvende hissettiren ama her regresyonu bozan bir yöntem.
- **Satır silme** MCAR'da yansız, MAR'da ortalamayı %38 düşürüyor (büyük taşlar kayboluyor). Eğim ise korunuyor, çünkü eksiklik
  modeldeki değişkene (karat) bağlı.
- **MNAR'da hiçbir yöntem yanlılığı tamamen düzeltemiyor.** İteratif doldurma bile %50 eksiklikte ortalamayı %7,5 düşük tahmin
  ediyor. Veri, eksik değerlerin neden eksik olduğunu söylemiyorsa istatistik bunu tamamen telafi edemez.

![Doldurulan değerler](figures/07_doldurulan_degerler.png)

Grafik bunu tek bakışta gösteriyor: ortalama yöntemi tüm eksik fiyatları tek bir yatay çizgiye diziyor, grup medyanı birkaç
çizgiye. KNN ve iteratif ise doldurdukları değerleri karat–fiyat ilişkisinin üzerine yerleştiriyor.

### 4.3 Aykırı değer tespiti: birim hataları

Fiyatların %2'sine gerçekçi birim hataları enjekte edildi: **×10** (basamak kayması), **×100** (cent yerine dolar) ve **×0,01**
(dolar yerine cent). Altı dedektör 20 tekrarda karşılaştırıldı.

![Aykırı değer dedektörleri](figures/08_aykiri_deger_dedektorleri.png)

| Dedektör | Kesinlik | Duyarlılık | F1 | ×10 | ×100 | ×0,01 |
|---|---:|---:|---:|---:|---:|---:|
| **Model artığı (karat + kalite)** | %81 | **%100** | **0,89** | %100 | %100 | %100 |
| Log ölçekte robust z | %100 | %34 | 0,51 | %0 | %51 | %50 |
| z-skoru | %100 | %22 | 0,36 | %3 | %64 | %0 |
| IQR (Tukey) | %15 | %56 | 0,24 | %68 | %100 | %0 |
| Robust z (MAD) | %13 | %56 | 0,21 | %70 | %100 | %0 |
| Isolation Forest | %5 | %6 | 0,05 | %3 | %7 | %7 |

![Aykırı değer örneği](figures/09_aykiri_deger_ornegi.png)

Fiyatın kendi dağılımına bakan yöntemler iki şekilde yanılıyor:

- **Kaçırma:** 1.000 $'lık bir taşın ×10 hatalı fiyatı (10.000 $) veri setinde tamamen normal bir fiyat. ×0,01 hatası ise
  fiyatı 3–190 $ aralığına düşürüyor; ortalamadan uzaklık küçük kaldığı için IQR ve robust z bunların hiçbirini yakalamıyor.
- **Yanlış alarm:** sağa çarpık dağılımda pahalı ama gerçek taşlar "aykırı" görünüyor. Robust z bu yüzden işaretlediklerinin
  %87'sinde yanılıyor.
- **z-skoru** maskeleme etkisine düşüyor: ×100 hatalı birkaç dev değer standart sapmayı o kadar şişiriyor ki diğer hatalar
  eşiğin altında kalıyor.

**Model artığı** yöntemi soruyu değiştiriyor: "Bu fiyat genel olarak tuhaf mı?" yerine **"bu karat ve kalitedeki bir taş için
tuhaf mı?"** diye soruyor. Log fiyatı karat, kesim, renk ve berraklıktan tahmin eden bir medyan (kantil) regresyonu kuruluyor;
artıkları robust z ile değerlendiriliyor. Medyan regresyonu, hatalı değerlerin modeli kendine çekmesini önlüyor. Genel amaçlı
Isolation Forest ise alan bilgisi olmadan "tuhaf elmasları" buluyor, "tuhaf fiyatları" değil.

### 4.4 Uçtan uca: tüm sorunlar aynı anda

Son deneyde 4.000 elmaslık 5 örnekleme gerçekçi bir "kirli dışa aktarım" uygulandı: fiyatların %60'ı farklı yazım biçimlerinde
(`$2,498.00`, `6.602,00`, `8.385k`, ` 4.0 USD`), %3'ü eksik işaretli (`N/A`, `?`, `-`), %1,5'inde birim hatası; karatın %30'u
`ct` ekiyle, %1'inde ×100 hatası (nokta birimi); kategorilerde %5 yazım hatası (`Very God`, `SI22`); derinliğin %5'i eksik;
%3 kopya satır (yarısı küçük farklarla).

![Uçtan uca](figures/10_uctan_uca_temizlik.png)

| Sütun | Ham okuma (`pd.to_numeric`) | Temizlik sonrası |
|---|---:|---:|
| Fiyat | %47,9 | **%95,3** |
| Karat | %69,8 | **%100** |
| Kesim | %94,4 | **%100** |
| Berraklık | %95,2 | %99,3 |
| Derinlik | %94,9 | %98,9 |
| Renk | %95,2 | %96,9 |

- **Kopyalar:** enjekte edilen 120 kopyanın **%100'ü** bulundu (kesinlik %99,5). Birkaç "yanlış" silme aslında veri setinde
  gerçekten birebir aynı olan iki elmastı.
- **Karattaki ×100 hataları**, boyutlarla (x·y·z) çelişkiden tespit edilip **tamamı** 100'e bölünerek düzeltildi.
- **Renk** en az düzelen sütun: tek harfli değerlerde (`E` → `EE`) yazım hatası, benzerlik eşiğinin altında kalıyor. Kütüphane
  emin olamadığı eşlemeyi yapmıyor ve bu değerler eşleme tablosunda görülebilir kalıyor.

---

## 5. İstatistiksel testler: özet

| Soru | Test | Sonuç |
|---|---|---|
| Kafe verisinde eksiklik diğer değişkenlere bağlı mı? | 29 ki-kare bağımsızlık testi, Holm | Hiçbiri anlamlı değil; en büyük Cramér's V = 0,049 → MCAR ile tutarlı |
| Kural tabanlı geri kazanım doğru mu? | 38.487 gizlenen değerle doğrulama | Geri bulunanların %100'ü doğru |
| Doldurma yöntemleri farklı mı? | Friedman (9 senaryo, 10 tekrar), Holm | 9/9 senaryoda p < 0,001 |
| En iyi iki yöntem (KNN ve iteratif) farklı mı? | Wilcoxon işaretli sıra, Holm | 5/9 senaryoda p < 0,05; fark küçük (ör. MCAR %30'da 0,260 ve 0,267) |
| Little MCAR testi MCAR ile MAR'ı ayırt ediyor mu? | Birim testinde simülasyon | MCAR: p > 0,01 · MAR: p < 10⁻⁶ |

Tüm ara sonuçlar [`reports/rapor.md`](reports/rapor.md) ve [`reports/results.json`](reports/results.json) dosyalarında. Deneylerin
tek tek tekrar sonuçları `reports/deney_*.csv` dosyalarında.

---

## 6. Pratik dersler: hangi durumda ne yapmalı?

1. **Önce teşhis, sonra temizlik.** Her şeyi metin olarak okuyup eksik işaretlerini saymak (`profile`, `null_token_counts`),
   `pd.read_csv`'nin sessiz tip kararlarından daha güvenli.
2. **Hesaplanabileni tahmin etme.** İş kuralları (toplam = adet × fiyat, ürün → fiyat) eksik değerleri %100 doğrulukla geri
   getiriyor. Herhangi bir doldurma yönteminden önce bunlar denenmeli.
3. **Eksikliğin mekanizmasını test et.** MCAR ise "Bilinmiyor" kategorisi ve gözlenen verilerle analiz yansız. MAR ise diğer
   değişkenleri kullanan yöntemler (KNN, iteratif) gerekli. MNAR şüphesi varsa sonuçlar bir duyarlılık analiziyle sunulmalı.
4. **`dropna()` ve ortalama ile doldurma varsayılan olmamalı.** Biri veriyi, diğeri değişkenliği ve ilişkileri sessizce yok ediyor.
5. **Aykırı değeri bağlamında değerlendir.** "Bu değer tuhaf mı?" değil, "bu değer *bu koşullarda* tuhaf mı?" sorusu sorulmalı.
   İşaretlenen değer otomatik silinmemeli; eksik sayılıp doldurulmalı ya da incelenmeli.
6. **Her değişikliği kaydet.** Denetim günlüğü olmadan "bu sayı nereden geldi?" sorusuna cevap verilemez.

---

## 7. Sınırlılıklar

- Kafe verisi eğitim amaçlı hazırlanmış bir veri seti. Hatalar MCAR'a çok uygun dağılmış; gerçek işletme verisinde eksiklik
  genellikle daha sistematik olur. Bu yüzden 2. vakadaki MAR ve MNAR deneyleri eklendi.
- Kontrollü deneylerdeki hata türleri gerçekçi ama sınırlı. Gerçek veride tek bir sütunda birden çok hata türü iç içe olabilir.
- Little MCAR testinin bu uygulaması ortalama ve kovaryansı EM yerine çift bazlı tahminle hesaplıyor; büyük örneklemde EM'e
  yakın sonuç verir, küçük örneklemde muhafazakâr olabilir. MCAR testleri MCAR'ı *kanıtlamaz*, yalnızca reddedemez.
- `parse_number` tek virgülden sonra tam 3 rakam gelen `1,234` gibi belirsiz değerleri ABD binlik biçimi kabul ediyor. Sütunun
  biçimi biliniyorsa `decimal=","` verilmeli.

---

## 8. Kurulum ve kullanım

```bash
git clone https://github.com/FerhatAkyuz/messy-data-cleaner.git
cd messy-data-cleaner
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt -e .

python -m messyclean run           # iki vaka, tüm deneyler, 11 grafik, rapor (~1 dk)
python -m messyclean summary       # son çalıştırmanın özeti
pytest                             # 61 test
```

Veri dosyaları ilk çalıştırmada açık kaynaklardan indirilir ve **SHA-256** özetleriyle doğrulanır. Temizlenmiş kafe verisi
`data/clean/cafe_sales_clean.csv` olarak yazılır.

Kendi verinizde:

```python
import pandas as pd
from messyclean import Pipeline, normalize_nulls, parse_number, consolidate_categories

df = pd.read_csv("veri.csv", dtype=str, keep_default_na=False)
hat = (Pipeline()
       .add("eksikler", normalize_nulls)
       .add("fiyat", lambda d: d.assign(fiyat=parse_number(d["fiyat"])))
       .add("şehir", lambda d: d.assign(sehir=consolidate_categories(d["sehir"])[0])))
temiz = hat.run(df)
print(hat.log.summary())           # hangi adım kaç hücreyi değiştirdi
```

---

## 9. Proje yapısı

```
messy-data-cleaner/
├── src/messyclean/
│   ├── nulls.py, parse.py, text.py      # eksik işaretleri, sayı/tarih/mantıksal çözümleme, metin ve kategori
│   ├── rules.py                         # ArithmeticRule, LookupRule
│   ├── missing.py, outliers.py          # MCAR testleri, doldurma, aykırı değer dedektörleri
│   ├── duplicates.py, profile.py        # kopyalar, veri profili
│   ├── log.py, pipeline.py              # denetim günlüğü, temizlik hattı
│   ├── inject.py                        # kontrollü hata enjeksiyonu
│   ├── studies/cafe.py                  # Vaka 1
│   ├── studies/benchmark.py             # Vaka 2: üç deney
│   ├── viz.py, report.py, run.py        # grafikler, rapor, uçtan uca akış
│   └── __main__.py                      # CLI: profile / clean / run / summary
├── notebooks/01_kutuphane_turu.ipynb
├── figures/                             # 11 grafik (2400 px)
├── reports/                             # rapor.md, results.json, denetim günlüğü, deney sonuçları
├── tests/                               # 61 test: kütüphane, vaka bulguları, CLI
└── .github/workflows/ci.yml
```

Bu kütüphanenin fonksiyonları, yol haritasındaki 39. proje olan **Data Cleaning Toolkit (pip paketi)** için temel olacak.

---

Veri: Dirty Cafe Sales (Kaggle), seaborn diamonds · Kod: MIT Lisansı · Ferhat Akyüz
