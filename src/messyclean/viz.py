"""Yayın kalitesinde grafikler: başlık bulguyu söyler, alt başlık yöntemi, altta kaynak notu."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter

from .config import FIGURES
from .fmt import tr_num, tr_pct

INK, MUTED, FAINT, GRID = "#16191D", "#6B7280", "#9CA3AF", "#E7E9EE"
BLUE, RED, TEAL, AMBER, VIOLET, SLATE, GREEN = "#2563EB", "#E11D48", "#0D9488", "#F59E0B", "#7C3AED", "#64748B", "#16A34A"
SRC_CAFE = "Kaynak: Dirty Cafe Sales (Kaggle, 10.000 işlem, 2023) · temizlik: messyclean"
SRC_BENCH = "Kaynak: seaborn diamonds (53.940 elmas) üzerine kontrollü hata enjeksiyonu · gerçek değerler bilindiği için doğruluk ölçülebilir"
DPI = 200
METHOD_TR = {"listwise": "Satır silme", "mean": "Ortalama", "median": "Medyan", "group_median": "Grup medyanı",
             "knn": "KNN", "iterative": "İteratif (MICE)"}
METHOD_COLORS = {"listwise": SLATE, "mean": AMBER, "median": VIOLET, "group_median": RED, "knn": BLUE, "iterative": TEAL}
COL_TR = {"item": "Ürün", "quantity": "Adet", "price_per_unit": "Birim fiyat", "total_spent": "Toplam tutar",
          "payment_method": "Ödeme yöntemi", "location": "Konum", "transaction_date": "Tarih", "month": "Ay"}


def setup_style() -> None:
    fams = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Inter", "Fira Sans", "DejaVu Sans") if f in fams), "DejaVu Sans")
    mpl.rcParams.update({
        "font.family": family, "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.titlepad": 10, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.7, "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "figure.facecolor": "white",
        "savefig.facecolor": "white", "text.color": INK,
    })


def frame(fig, title: str, subtitle: str, top: float = 0.83, source: str = SRC_CAFE) -> None:
    fig.text(0.045, 0.965, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.045, 0.905, subtitle, fontsize=11, color=MUTED, va="top")
    fig.text(0.045, 0.022, source, fontsize=8.5, color=FAINT, va="bottom")
    fig.subplots_adjust(top=top)


def save(fig, name: str, out: Path = FIGURES) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    return p


def tr_axis(ax, axis="both", digits=1):
    f = FuncFormatter(lambda v, _: tr_num(v, digits if abs(v - round(v)) > 1e-9 else 0).replace("-", "−"))
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(f)
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(f)


def pct_axis(ax, axis="y", digits=0, signed=False):
    def f(v, _):
        s = f"%{tr_num(abs(v) * 100, digits)}"
        return ("−" if v < -1e-12 else "+" if signed and v > 1e-12 else "") + s
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(FuncFormatter(f))


# ============================================================================ 00 özet
def summary_card(c: dict, b: dict) -> plt.Figure:
    fig = plt.figure(figsize=(12, 4.6))
    fig.text(0.045, 0.9, "Messy Data Cleaner", fontsize=24, fontweight="bold", va="top")
    fig.text(0.045, 0.74, "Kirli tablo verisi için yeniden kullanılabilir Python kütüphanesi · gerçek bir kirli veri seti + "
             "gerçek değerleri bilinen kontrollü deneyler", fontsize=12.5, color=MUTED, va="top")
    e2e = b["end_to_end"]["summary"]
    tiles = [
        (f"%{tr_num(c['complete_rows_before'] * 100)} → %{tr_num(c['complete_rows_after'] * 100)}",
         "Kafe verisinde işlem alanları\ntam olan satır oranı"),
        (f"%{tr_num(c['validation']['precision'] * 100)}", "Kural tabanlı geri kazanılan\ndeğerlerin doğruluğu"),
        (f"%{tr_num(e2e.loc['price', 'before'] * 100)} → %{tr_num(e2e.loc['price', 'after'] * 100)}",
         "Kontrollü deneyde doğru\nfiyat hücresi oranı"),
        (f"%{tr_num(b['outlier_summary'].loc['Model artığı (karat + kalite)', 'recall'] * 100)}",
         "Birim hatalarını yakalama\n(model artığı yöntemi)"),
    ]
    colors = [BLUE, TEAL, VIOLET, RED]
    w, gap = 0.215, 0.0133
    for i, (big, small) in enumerate(tiles):
        x = 0.045 + i * (w + gap)
        fig.patches.append(FancyBboxPatch((x, 0.1), w, 0.46, boxstyle="round,pad=0,rounding_size=0.015",
                                          transform=fig.transFigure, facecolor="#F5F6F8", edgecolor="none"))
        fig.patches.append(mpl.patches.Rectangle((x, 0.1), 0.004, 0.46, transform=fig.transFigure, facecolor=colors[i]))
        fig.text(x + 0.022, 0.49, big, fontsize=25, fontweight="bold", color=colors[i], va="top")
        fig.text(x + 0.022, 0.32, small, fontsize=10, color=MUTED, va="top", linespacing=1.45)
    return fig


# ============================================================================ 01 kirlilik haritası
def dirt_map(raw: pd.DataFrame, tokens: pd.DataFrame) -> plt.Figure:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 6.6), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.32})
    cols = [c for c in raw.columns if c != "Transaction ID"]
    sub = raw[cols].head(120)
    code = np.zeros(sub.shape, int)
    for j, c in enumerate(cols):
        v = sub[c].str.strip().str.upper()
        code[:, j] = np.select([v == "", v == "ERROR", v == "UNKNOWN"], [1, 2, 3], 0)
    cmap = ListedColormap(["#EEF2F7", "#94A3B8", RED, AMBER])
    ax.imshow(code, aspect="auto", cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    ax.set_xticks(range(len(cols)), [c.replace(" ", "\n") for c in cols], fontsize=8.5, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks([0, 30, 60, 90, 119], ["1", "30", "60", "90", "120"])
    ax.set_ylabel("İlk 120 satır")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    labs = [("geçerli değer", "#EEF2F7"), ("boş hücre", "#94A3B8"), ("ERROR", RED), ("UNKNOWN", AMBER)]
    for i, (lab, c) in enumerate(labs):
        ax.add_patch(mpl.patches.Rectangle((i * 1.9 - 0.5, 124), 0.35, 2.5, color=c, clip_on=False, ec=FAINT, lw=0.5))
        ax.text(i * 1.9, 125.3, lab, fontsize=8.5, va="center", color=MUTED, clip_on=False)
    piv = tokens.pivot(index="column", columns="token", values="count").fillna(0)
    piv = piv.reindex(columns=["<boş>", "error", "unknown"], fill_value=0)
    piv = piv.loc[piv.sum(axis=1).sort_values().index]
    left = np.zeros(len(piv))
    for tok, c, lab in [("<boş>", "#94A3B8", "boş"), ("error", RED, "ERROR"), ("unknown", AMBER, "UNKNOWN")]:
        ax2.barh(piv.index, piv[tok], left=left, color=c, height=0.62, label=lab)
        left += piv[tok].to_numpy()
    for i, tot in enumerate(left):
        ax2.text(tot + 40, i, f"{tr_num(tot)}  (%{tr_num(tot / len(raw) * 100, 1)})", va="center", fontsize=9)
    ax2.set_xlim(0, left.max() * 1.35)
    ax2.set_xlabel("Hücre sayısı")
    ax2.tick_params(axis="y", colors=INK)
    ax2.legend(loc="lower right", fontsize=9)
    ax2.set_title("Sütun başına eksik işaretleri")
    ax2.grid(axis="y", visible=False)
    tr_axis(ax2, "x")
    total = int(left.sum())
    frame(fig, f"Kirli veri: {tr_num(total)} hücrede üç farklı 'eksik' yazımı, satırların yalnızca %31'i tam",
          "Solda: her hücrenin durumu · Sağda: 'boş', 'ERROR' ve 'UNKNOWN' aynı anlama geliyor ama pandas bunları geçerli metin sayar",
          top=0.8)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.11)
    return fig


# ============================================================================ 02 geri kazanım
def recovery(c: dict) -> plt.Figure:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 6.0), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.35})
    b, a = c["missing_before"], c["missing_after"]
    order = b.sort_values().index
    y = np.arange(len(order))
    for i, col in enumerate(order):
        ax.plot([a[col], b[col]], [i, i], color=FAINT, lw=2.5, zorder=1)
    ax.scatter(b[order], y, color=RED, s=60, zorder=3, label="Temizlik öncesi")
    ax.scatter(a[order], y, color=TEAL, s=60, zorder=3, label="Kurallarla geri kazanım sonrası")
    for i, col in enumerate(order):
        if b[col] - a[col] > 0.01:
            ax.text(b[col] + 0.008, i, f"%{tr_num(b[col] * 100, 1)} → %{tr_num(a[col] * 100, 1)}", va="center", fontsize=9)
        else:
            ax.text(b[col] + 0.008, i, f"%{tr_num(b[col] * 100, 1)} (geri kazanılamaz)", va="center", fontsize=9, color=MUTED)
    ax.set_yticks(y, [COL_TR.get(c, c) for c in order], color=INK)
    pct_axis(ax, "x")
    ax.set_xlim(-0.01, 0.56)
    ax.set_xlabel("Eksik hücre oranı")
    ax.legend(loc="center right", fontsize=9)
    ax.set_title("Sütun bazında eksiklik")
    ax.grid(axis="y", visible=False)
    v = c["validation"]["by_column"]
    cols = ["price_per_unit", "total_spent", "quantity", "item"]
    rec = [v[k]["recovered_share"] for k in cols]
    prec = [v[k]["precision"] for k in cols]
    yy = np.arange(len(cols))
    ax2.barh(yy, [1] * len(cols), color="#F1F5F9", height=0.55)
    ax2.barh(yy, rec, color=TEAL, height=0.55)
    for i, (r, p) in enumerate(zip(rec, prec)):
        ax2.text(r - 0.02, i, f"%{tr_num(r * 100)} bulundu", va="center", ha="right", color="white", fontsize=9.5, fontweight="semibold")
        ax2.text(1.02, i, f"doğruluk\n%{tr_num(p * 100)}", va="center", fontsize=8.5, color=TEAL)
    ax2.set_yticks(yy, [COL_TR[k] for k in cols], color=INK)
    ax2.set_xlim(0, 1.2)
    ax2.set_xticks([0, 0.5, 1])
    pct_axis(ax2, "x")
    ax2.set_title("Doğrulama: gizlenen değerlerin geri bulunması")
    ax2.grid(False)
    frame(fig, "Tahmin değil hesap: kurallar eksik tutar, adet ve fiyatı %100 doğrulukla geri buluyor",
          "Kurallar: ürün → birim fiyat (her ürünün tek fiyatı var), toplam = adet × fiyat · Sağda: temiz satırlarda değer gizlenip "
          "kurallarla geri bulundu (20 tekrar)", top=0.79)
    fig.subplots_adjust(left=0.13, right=0.96, bottom=0.12)
    return fig


# ============================================================================ 03 MCAR testleri
def mechanism(m: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 5.6))
    piv = m.pivot(index="missing_column", columns="column", values="effect")
    pv = m.pivot(index="missing_column", columns="column", values="p_holm")
    rows = ["item", "quantity", "price_per_unit", "total_spent", "payment_method", "location", "transaction_date"]
    cols = ["item", "quantity", "payment_method", "location", "month"]
    piv = piv.reindex(index=rows, columns=cols)
    pv = pv.reindex(index=rows, columns=cols)
    cmap = LinearSegmentedColormap.from_list("v", ["#F8FAFC", "#FDE68A", AMBER, RED])
    ax.imshow(piv.to_numpy(float), cmap=cmap, vmin=0, vmax=0.3, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = piv.iat[i, j]
            if pd.isna(v):
                ax.text(j, i, "—", ha="center", va="center", color=FAINT)
                continue
            ax.text(j, i - 0.12, f"V = {tr_num(v, 3)}", ha="center", va="center", fontsize=10, fontweight="semibold")
            p = pv.iat[i, j]
            ax.text(j, i + 0.2, f"p = {tr_num(p, 2) if p >= 0.01 else '< 0,01'}", ha="center", va="center", fontsize=8.5, color=MUTED)
    ax.set_yticks(range(len(rows)), [f"{COL_TR[r]} eksik mi?" for r in rows], color=INK)
    ax.set_xticks(range(len(cols)), [COL_TR[c] for c in cols], color=INK)
    ax.xaxis.tick_top()
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    mx = float(np.nanmax(piv.to_numpy(float)))
    frame(fig, f"Eksiklikler rastgele (MCAR ile tutarlı): en güçlü ilişki bile Cramér's V = {tr_num(mx, 3)}",
          f"Her hücre: satırdaki sütunun eksikliği ile sütundaki değişken arasında ki-kare testi · Holm düzeltmeli p ({len(m)} test) · "
          "V < 0,1 ihmal edilebilir", top=0.78)
    fig.subplots_adjust(left=0.2, right=0.97, bottom=0.08)
    return fig


# ============================================================================ 04 analiz karşılaştırması
def analysis_impact(comp: dict) -> plt.Figure:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5.9), gridspec_kw={"width_ratios": [1, 1.5], "wspace": 0.3})
    rows, rev = comp["rows"], comp["revenue"]
    labels = ["Eksik içeren\nsatırı sil", "Gerekli sütunu\neksik olanı sil", "Temizlenmiş"]
    vals = [rev["listwise"], rev["column"], rev["clean"]]
    nrow = [rows["listwise"], rows["column"], rows["raw"]]
    cols = [RED, AMBER, TEAL]
    ax.bar(labels, vals, color=cols, width=0.62)
    for i, (v, n) in enumerate(zip(vals, nrow)):
        ax.text(i, v + 1500, f"{tr_num(v / 1000, 1)} bin $", ha="center", fontweight="bold")
        ax.text(i, v / 2, f"{tr_num(n)}\nsatır", ha="center", va="center", color="white", fontsize=9.5)
    ax.set_title("Aynı soru, üç cevap: yıllık ciro ($)")
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{tr_num(v / 1000, 0)} bin"))
    ax.set_ylim(0, max(vals) * 1.15)
    t = comp["by_item"].sort_values("clean")
    y = np.arange(len(t))
    for k, (col, c, lab) in enumerate([("listwise", RED, "Satır silme"), ("column", AMBER, "Sütun bazlı silme"), ("clean", TEAL, "Temizlenmiş")]):
        ax2.barh(y + (k - 1) * 0.26, t[col], height=0.26, color=c, label=lab)
    ax2.set_yticks(y, t.index, color=INK)
    ax2.xaxis.set_major_locator(mpl.ticker.MultipleLocator(5000))
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{tr_num(v / 1000, 0)} bin"))
    ax2.set_xlabel("Ürün cirosu ($)")
    ax2.legend(loc="lower right", fontsize=9)
    ax2.set_title("Ürün bazında ciro")
    ax2.grid(axis="y", visible=False)
    loss = 1 - rev["listwise"] / rev["clean"]
    frame(fig, f"'Eksikleri sil' kolay yolu cironun yalnızca %{tr_num((1 - loss) * 100)}'ini görüyor",
          "Eksikler MCAR olduğu için ürün sıralaması değişmiyor (Spearman ρ = 1); ama toplamlar ve tahminler ciddi biçimde eksik kalıyor",
          top=0.8)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.13)
    return fig


# ============================================================================ 05 imputasyon hatası
def imputation_error(s: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.6), sharey=True, gridspec_kw={"wspace": 0.08})
    methods = ["mean", "median", "group_median", "knn", "iterative"]
    for ax, mech in zip(axes, ["MCAR", "MAR", "MNAR"]):
        d = s[s["mechanism"] == mech]
        for m in methods:
            g = d[d["method"] == m].sort_values("rate")
            ax.plot(g["rate"], g["rmse_log"], color=METHOD_COLORS[m], lw=2.4, marker="o", ms=6, label=METHOD_TR[m])
        ax.set_title({"MCAR": "MCAR: tamamen rastgele", "MAR": "MAR: büyük taşta daha sık", "MNAR": "MNAR: pahalı taşta daha sık"}[mech])
        ax.set_xticks([0.1, 0.3, 0.5])
        pct_axis(ax, "x")
        ax.set_xlabel("Eksik oranı")
        ax.set_ylim(0, 1.9)
        tr_axis(ax, "y")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Hata (log fiyatta RMSE)")
    axes[0].legend(loc="center left", fontsize=9)
    best = s[s["method"].isin(["knn", "iterative"])]["rmse_log"].mean()
    simple = s[s["method"].isin(["mean", "median"])]["rmse_log"].mean()
    frame(fig, f"KNN ve iteratif doldurma, ortalama/medyana göre {tr_num(simple / best, 1)} kat daha az hata yapıyor",
          "Fiyattaki eksikler 3 mekanizma × 3 oranda enjekte edildi · 6.000 elmaslık 10 rastgele örneklem · log ölçekte RMSE "
          "(0,26 ≈ tipik %26 sapma)", top=0.8, source=SRC_BENCH)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14)
    return fig


# ============================================================================ 06 sessiz hasar
def silent_damage(s: pd.DataFrame, rate: float = 0.3) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.8), sharey=True, gridspec_kw={"wspace": 0.1})
    d = s[s["rate"] == rate]
    methods = ["listwise", "mean", "median", "group_median", "knn", "iterative"]
    metrics = [("mean_bias", "Ortalama fiyattaki yanlılık", 0, True), ("sd_ratio", "Standart sapma / gerçek", 1, False),
               ("slope_bias", "Karat–fiyat eğimindeki sapma", 0, False)]
    y = np.arange(len(methods))
    marks = {"MCAR": ("o", BLUE), "MAR": ("s", AMBER), "MNAR": ("D", RED)}
    for ax, (col, title, ref, is_pct) in zip(axes, metrics):
        ax.axvline(ref, color=INK, lw=1)
        for k, (mech, (mk, c)) in enumerate(marks.items()):
            g = d[d["mechanism"] == mech].set_index("method").reindex(methods)
            ax.scatter(g[col], y + (k - 1) * 0.22, marker=mk, color=c, s=46, label=mech, zorder=3)
        ax.set_title(title)
        ax.set_yticks(y, [METHOD_TR[m] for m in methods], color=INK)
        ax.grid(axis="y", visible=False)
        if is_pct:
            pct_axis(ax, "x", signed=True)
        else:
            tr_axis(ax, "x")
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left", fontsize=9)
    frame(fig, "Ortalama ile doldurmak hatayı gizler: dağılım daralır, ilişkiler zayıflar",
          f"%{tr_num(rate * 100)} eksik fiyat · listwise ve ortalama MCAR'da ortalamayı tutturuyor ama varyansı ve eğimi bozuyor · "
          "MNAR'da hiçbir yöntem yanlılığı tamamen düzeltemiyor", top=0.81, source=SRC_BENCH)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.11)
    return fig


# ============================================================================ 07 doldurma görselleştirmesi
def imputation_scatter(df: pd.DataFrame, seed: int = 7) -> plt.Figure:
    from .inject import make_missing
    from .missing import impute
    base = df.sample(3000, random_state=seed).reset_index(drop=True)
    miss, mask = make_missing(base, "price", 0.3, "MAR", driver="carat", seed=seed)
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.6), sharex=True, sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, m in zip(axes, ["mean", "group_median", "knn", "iterative"]):
        d = impute(miss, ["price"], method=m, by="clarity", seed=seed)
        ax.scatter(np.log10(base.loc[~mask, "carat"]), np.log10(base.loc[~mask, "price"]), s=3, color=FAINT, alpha=0.5, lw=0,
                   rasterized=True)
        ax.scatter(np.log10(d.loc[mask, "carat"]), np.log10(d.loc[mask, "price"]), s=5, color=METHOD_COLORS[m], alpha=0.7, lw=0,
                   rasterized=True)
        err = np.sqrt(np.mean((np.log(d.loc[mask, "price"]) - np.log(base.loc[mask, "price"])) ** 2))
        ax.set_title(METHOD_TR[m], color=METHOD_COLORS[m])
        ax.text(0.04, 0.95, f"RMSE {tr_num(err, 2)}", transform=ax.transAxes, va="top", fontsize=9.5, fontweight="semibold")
        ax.set_xticks(np.log10([0.3, 1, 3]), ["0,3", "1", "3"])
        ax.set_yticks(np.log10([500, 2000, 10000]), ["500", "2 bin", "10 bin"])
        ax.set_xlabel("Karat (log)")
    axes[0].set_ylabel("Fiyat, $ (log)")
    frame(fig, "Doldurulan değerler nereye düşüyor? Basit yöntemler ilişkiyi yok sayıyor",
          "MAR %30: büyük taşların fiyatı daha sık eksik · gri: gözlenen değerler, renkli: doldurulanlar · KNN ve iteratif karat–fiyat "
          "ilişkisini koruyor", top=0.78, source=SRC_BENCH)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.15)
    return fig


# ============================================================================ 08 aykırı değer dedektörleri
def outlier_detectors(o: pd.DataFrame) -> plt.Figure:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5.9), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.45})
    order = o.sort_values("f1").index
    y = np.arange(len(order))
    ax.barh(y + 0.2, o.loc[order, "precision"], height=0.38, color=BLUE, label="Kesinlik (işaretlenenlerin doğru oranı)")
    ax.barh(y - 0.2, o.loc[order, "recall"], height=0.38, color=TEAL, label="Duyarlılık (hataların yakalanan oranı)")
    for i, k in enumerate(order):
        ax.text(o.loc[k, "precision"] + 0.01, i + 0.2, tr_pct(o.loc[k, "precision"]), va="center", fontsize=8.5)
        ax.text(o.loc[k, "recall"] + 0.01, i - 0.2, tr_pct(o.loc[k, "recall"]), va="center", fontsize=8.5)
        ax.text(1.2, i, f"F1 {tr_num(o.loc[k, 'f1'], 2)}", va="center", fontsize=9.5, fontweight="bold",
                color=GREEN if o.loc[k, "f1"] > 0.8 else INK)
    ax.set_yticks(y, order, color=INK)
    ax.set_xlim(0, 1.35)
    ax.set_xticks([0, 0.5, 1])
    pct_axis(ax, "x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.07), fontsize=8.5, ncols=1)
    ax.set_title("Genel başarı")
    ax.grid(axis="y", visible=False)
    cols = ["recall_x10", "recall_x100", "recall_x0.01"]
    mat = o.loc[order, cols].to_numpy()
    ax2.imshow(mat, cmap=LinearSegmentedColormap.from_list("g", ["#FFF1F2", "#FDE68A", "#5EEAD4", TEAL]), vmin=0, vmax=1,
               aspect="auto", origin="lower")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax2.text(j, i, tr_pct(mat[i, j]), ha="center", va="center", fontsize=10,
                     fontweight="semibold", color="white" if mat[i, j] > 0.8 else INK)
    ax2.set_xticks(range(3), ["×10\nbasamak kayması", "×100\ncent → dolar", "×0,01\ndolar → cent"], color=INK, fontsize=9)
    ax2.set_yticks([])
    ax2.grid(False)
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.set_title("Hata türüne göre yakalama oranı")
    frame(fig, "Birim hatalarını yalnızca alan bilgisi kullanan yöntem güvenilir biçimde yakalıyor",
          "Fiyatların %2'sine ×10, ×100 veya ×0,01 hatası enjekte edildi (20 tekrar × 6.000 elmas) · ucuz taşın 10 kat fiyatı tek başına "
          "normal görünür", top=0.8, source=SRC_BENCH)
    fig.subplots_adjust(left=0.2, right=0.97, bottom=0.17)
    return fig


# ============================================================================ 09 aykırı değer görselleştirmesi
def outlier_scatter(df: pd.DataFrame, seed: int = 3) -> plt.Figure:
    from .outliers import detect_outliers
    from .studies.benchmark import model_residual_outliers
    base = df.sample(4000, random_state=seed).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    m = pd.Series(rng.random(len(base)) < 0.02)
    fac = pd.Series(1.0, index=base.index)
    fac[m] = rng.choice([10, 100, 0.01], m.sum())
    d = base.assign(price=base["price"] * fac)
    flags = {"Robust z (MAD)": detect_outliers(d["price"], "robust_z"), "Model artığı (karat + kalite)": model_residual_outliers(d)}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, (name, f) in zip(axes, flags.items()):
        lx, ly = np.log10(d["carat"]), np.log10(d["price"])
        ax.scatter(lx[~m & ~f], ly[~m & ~f], s=4, color="#CBD5E1", lw=0, rasterized=True, label="normal")
        ax.scatter(lx[~m & f], ly[~m & f], s=14, color=AMBER, lw=0, label="yanlış alarm")
        ax.scatter(lx[m & f], ly[m & f], s=26, color=TEAL, marker="o", lw=0, label="yakalanan hata")
        ax.scatter(lx[m & ~f], ly[m & ~f], s=34, facecolor="none", edgecolor=RED, lw=1.4, label="kaçırılan hata")
        tp, fp, fn = int((m & f).sum()), int((~m & f).sum()), int((m & ~f).sum())
        ax.set_title(f"{name}: {tp} yakalandı · {fn} kaçtı · {fp} yanlış alarm")
        ax.set_xticks(np.log10([0.3, 1, 3]), ["0,3", "1", "3"])
        ax.set_yticks(np.log10([10, 100, 1000, 10000, 100000, 1000000]), ["10", "100", "1 bin", "10 bin", "100 bin", "1 mn"])
        ax.set_xlabel("Karat (log)")
        ax.legend(loc="lower right", fontsize=8.5, markerscale=1.4)
    axes[0].set_ylabel("Fiyat, $ (log)")
    frame(fig, "Tek değişkenli eşik, fiyatın dağılımına bakar; model ise karat ve kaliteye göre beklenen fiyata",
          "Robust z ucuz taşlardaki ×10 ve tüm ×0,01 hatalarını kaçırıyor, pahalı ama gerçek taşları ise yanlışlıkla işaretliyor",
          top=0.81, source=SRC_BENCH)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.12)
    return fig


# ============================================================================ 10 uçtan uca
def end_to_end(e2e: dict, example: pd.DataFrame) -> plt.Figure:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 6.0), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.12})
    s = e2e["summary"].sort_values("before")
    names = {"price": "Fiyat", "carat": "Karat", "depth": "Derinlik", "cut": "Kesim", "color": "Renk", "clarity": "Berraklık"}
    y = np.arange(len(s))
    for i, (b, a) in enumerate(zip(s["before"], s["after"])):
        ax.annotate("", xy=(a, i), xytext=(b, i), arrowprops={"arrowstyle": "-|>", "color": TEAL, "lw": 2})
        ax.scatter([b], [i], color=RED, s=55, zorder=3)
        ax.scatter([a], [i], color=TEAL, s=55, zorder=3)
        ax.text(b - 0.012, i, tr_pct(b), ha="right", va="center", fontsize=9, color=RED)
        ax.text(a + 0.012, i, tr_pct(a, 1 if a < 0.995 else 0), ha="left", va="center", fontsize=9, color=TEAL, fontweight="semibold")
    ax.set_yticks(y, [names[c] for c in s.index], color=INK)
    ax.set_xlim(0.38, 1.1)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    pct_axis(ax, "x")
    ax.set_xlabel("Gerçek değere eşit hücre oranı")
    ax.set_title("Hücre doğruluğu: ham okuma → temizlik")
    ax.grid(axis="y", visible=False)
    ax2.axis("off")
    ex = example[["carat", "cut", "color", "clarity", "price"]].head(10).copy()
    cell = [[str(v) for v in r] for r in ex.to_numpy()]
    tab = ax2.table(cellText=cell, colLabels=["carat", "cut", "color", "clarity", "price"], loc="upper center",
                    cellLoc="center", colLoc="center", bbox=[0, 0.08, 1, 0.84])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9.5)
    for (r, _c), cl in tab.get_celld().items():
        cl.set_edgecolor(GRID)
        if r == 0:
            cl.set_facecolor("#F1F5F9")
            cl.set_text_props(fontweight="bold")
        txt = cl.get_text().get_text()
        if r > 0 and (any(ch in txt for ch in "$k,") or "ct" in txt or txt.isupper() and len(txt) > 3 or "God" in txt
                      or txt in ("HH", "SI22") or txt.strip() != txt):
            cl.set_facecolor("#FFF1F2")
    ax2.set_title("Kirli girdi örneği (pembe: sorunlu hücre)", loc="left")
    d = e2e["duplicates"]
    ax2.text(0, 0.0, f"Kopyalar: {tr_num(d['injected'].mean())} kopyanın %{tr_num(d['recall'].mean() * 100)}'ü bulundu · "
             "karattaki ×100 hataları boyutlardan (x·y·z) düzeltildi", transform=ax2.transAxes, fontsize=9, color=MUTED)
    frame(fig, "Uçtan uca: tek bir temizlik hattı fiyat doğruluğunu %48'den %95'e çıkarıyor",
          "4.000 elmaslık 5 örneklemde aynı anda: biçim karmaşası, eksik işaretleri, birim ve yazım hataları, %3 kopya · "
          "ham okuma = pd.to_numeric(errors='coerce')", top=0.8, source=SRC_BENCH)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.13)
    return fig
