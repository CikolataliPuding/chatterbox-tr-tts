"""
Noktalama A/B (ablasyon) deneyi.

Aynı cümle, aynı ayarlar, aynı tohum; sadece noktalama değişir. Her cümle bölücüden geçmeden,
TEK parça olarak modele verilir (yani "bu... işe" modelin kendi duraklamasıyla okunur).
Birden çok tohumla tekrarlanır; rapordaki "tutarlılık" farkın kaç tohumda aynı yönde çıktığını gösterir.

Çalıştırma (arayüz KAPALIYKEN, GPU belleği boş olmalı):
    python deney_noktalama.py                    # tohumlar 42 43 44 45 46
    python deney_noktalama.py --tohumlar 42      # sadece 42
    python deney_noktalama.py --sahte            # modelsiz kuru deneme

Çıktı: cikti/ab_noktalama_TARIH/  (dinlemek için wav'lar, olcumler.csv, rapor.md)
"""

import argparse
import csv
import datetime as dt
import statistics as ist
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import ses_motoru as sm  # sklearn taklidi burada; librosa'dan ÖNCE yüklenmeli
import librosa

KLASOR = Path(__file__).resolve().parent

# (kimlik, başlık, [(varyant, metin), ...])  ilk varyant temel (kontrol) koşuludur
DENEYLER = [
    ("bitis", "Bitiş işareti (. / ? / !)", [
        ("nokta", "Bu saldırı tespit edilemez."),
        ("soru", "Bu saldırı tespit edilemez mi?"),
        ("unlem", "Bu saldırı tespit edilemez!"),
    ]),
    ("ucnokta", "Üç nokta", [
        ("duz", "Sanırım bu işe yaramayacak."),
        ("ucnokta", "Sanırım bu... işe yaramayacak."),
    ]),
    ("tire", "Uzun tire", [
        ("duz", "Kazanan isim Blue Pill."),
        ("tire", "Kazanan isim — Blue Pill."),
    ]),
    ("virgul", "Virgül", [
        ("virgulsuz", "Önce yetki alıyor sonra gizleniyor."),
        ("virgullu", "Önce yetki alıyor, sonra gizleniyor."),
    ]),
    ("soru_unlem", "Soru-ünlem (. / ?!)", [
        ("nokta", "Ne yaptın."),
        ("soru_unlem", "Ne yaptın?!"),
    ]),
]

# (anahtar, okunur ad, ondalık)
METRIKLER = [
    ("sure", "Süre (sn)", 2),
    ("hiz", "Konuşma hızı (harf/sn)", 1),
    ("en_uzun_duraklama", "En uzun iç duraklama (ms)", 0),
    ("toplam_duraklama", "Toplam iç duraklama (ms)", 0),
    ("f0_ort", "Ortalama perde (Hz)", 0),
    ("f0_aralik", "Perde aralığı (yarım ton)", 1),
    ("son_perde", "Son perde hareketi (yarım ton, + yükselen)", 1),
    ("seviye", "Konuşma seviyesi (dBFS)", 1),
    ("son_seviye", "Son 300 ms seviye farkı (dB)", 1),
    ("tepe", "Tepe (dBFS)", 1),
    ("kirpilma", "Kırpılma (% örnek)", 3),
    ("kesilen", "Temizlikte kesilen artık (sn)", 2),
]

HOP = 256


def db(x):
    return float(20 * np.log10(x + 1e-9))


def olc(ses: np.ndarray, sr: int, okunus: str) -> dict:
    """Temizlenmiş parça üzerinde ölçümler."""
    m = {"sure": len(ses) / sr, "tepe": db(np.abs(ses).max()),
         "kirpilma": float(np.mean(np.abs(ses) >= 0.99) * 100)}
    araliklar = librosa.effects.split(ses, top_db=35, frame_length=1024, hop_length=HOP)
    if len(araliklar) == 0:
        return m
    bosluklar = [(araliklar[i + 1][0] - araliklar[i][1]) / sr for i in range(len(araliklar) - 1)]
    bosluklar = [b for b in bosluklar if b >= 0.05]  # 50 ms altı ünsüz kapanması, duraklama değil
    m["en_uzun_duraklama"] = max(bosluklar, default=0.0) * 1000
    m["toplam_duraklama"] = sum(bosluklar) * 1000
    aktif = np.concatenate([ses[a:b] for a, b in araliklar])
    m["hiz"] = sum(ch.isalnum() for ch in okunus) / (len(aktif) / sr)
    m["seviye"] = db(np.sqrt(np.mean(aktif ** 2)))
    son_a, son_b = araliklar[-1]
    son = ses[max(son_a, son_b - int(0.3 * sr)):son_b]
    m["son_seviye"] = db(np.sqrt(np.mean(son ** 2))) - m["seviye"]

    f0, _, _ = librosa.pyin(ses, fmin=60, fmax=400, sr=sr, frame_length=2048, hop_length=HOP)
    t = librosa.times_like(f0, sr=sr, hop_length=HOP)
    v = ~np.isnan(f0)
    if v.sum() >= 10:
        f, tv = f0[v], t[v]
        yt = 12 * np.log2(f / np.median(f))
        m["f0_ort"] = float(np.median(f))
        m["f0_aralik"] = float(np.percentile(yt, 95) - np.percentile(yt, 5))
        bitis = tv[-1]
        son_k = yt[tv >= bitis - 0.2]
        onceki = yt[(tv < bitis - 0.2) & (tv >= bitis - 0.8)]
        if len(son_k) and len(onceki):
            m["son_perde"] = float(np.median(son_k) - np.median(onceki))
    return m


def ort_ss(degerler):
    d = [x for x in degerler if x is not None and not np.isnan(x)]
    if not d:
        return None, None
    return ist.mean(d), (ist.stdev(d) if len(d) > 1 else 0.0)


def bicim(x, ondalik, isaret=False):
    if x is None:
        return "–"
    return f"{x:+.{ondalik}f}" if isaret else f"{x:.{ondalik}f}"


def rapor_yaz(satirlar, tohumlar, bilgi, hedef: Path):
    s = ["# Noktalama A/B deneyi", ""]
    s += [f"- {k}: {v}" for k, v in bilgi.items()]
    s += ["", "Değerler tohumlar üzerinden ortalama ± standart sapma. Δ = varyant − temel (aynı tohumla, çift çift).",
          "Tutarlılık: farkın ortalamayla aynı yönde çıktığı tohum sayısı.", ""]
    for kimlik, baslik, varyantlar in DENEYLER:
        temel = varyantlar[0][0]
        s += [f"## {baslik}", ""]
        for v, metin in varyantlar:
            s.append(f"- **{v}**: {metin}")
        s.append("")
        bas = ["Metrik", *[v for v, _ in varyantlar]]
        for v, _ in varyantlar[1:]:
            bas += [f"Δ {v}", "tutarlılık"]
        s += ["| " + " | ".join(bas) + " |", "|" + "---|" * len(bas)]
        for anahtar, ad, ond in METRIKLER:
            hucre = [ad]
            deger = {}
            for v, _ in varyantlar:
                deger[v] = {r["tohum"]: r.get(anahtar) for r in satirlar if r["deney"] == kimlik and r["varyant"] == v}
                o, ss = ort_ss(deger[v].values())
                hucre.append("–" if o is None else f"{bicim(o, ond)} ± {bicim(ss, ond)}")
            for v, _ in varyantlar[1:]:
                farklar = [deger[v][t] - deger[temel][t] for t in tohumlar
                           if deger[v].get(t) is not None and deger[temel].get(t) is not None]
                if farklar:
                    o = ist.mean(farklar)
                    ayni = sum(1 for f in farklar if np.sign(f) == np.sign(o) and f != 0)
                    hucre += [bicim(o, ond, True), f"{ayni}/{len(farklar)}"]
                else:
                    hucre += ["–", "–"]
            s.append("| " + " | ".join(hucre) + " |")
        s.append("")
    hedef.write_text("\n".join(s), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tohumlar", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--referans", default=str(KLASOR / "referans.m4a"))
    ap.add_argument("--sahte", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

    ayar = sm.Ayarlar()
    kurallar = sm.telaffuz_yukle(KLASOR / "telaffuz.txt")
    cikti = KLASOR / "cikti" / dt.datetime.now().strftime("ab_noktalama_%Y%m%d_%H%M%S")
    cikti.mkdir(parents=True)
    motor = sm.Motor(sahte=a.sahte)
    print(motor.yukle())
    ref = None
    if Path(a.referans).exists():
        ref = str(sm.referansi_hazirla(Path(a.referans), cikti / "referans.wav", ayar.ref_baslangic, ayar.ref_sure))

    toplam = len(a.tohumlar) * sum(len(v) for _, _, v in DENEYLER)
    satirlar, n, bas = [], 0, time.time()
    for tohum in a.tohumlar:
        for kimlik, _, varyantlar in DENEYLER:
            for varyant, metin in varyantlar:
                n += 1
                okunus = sm.telaffuza_cevir(metin, kurallar)
                t0 = time.time()
                ham = motor.uret(okunus, ref, ayar.heyecan, ayar.cfg, ayar.sicaklik, tohum)
                gecen = time.time() - t0
                temiz, kesilen = sm.parcayi_temizle(ham, motor.sr, okunus)
                ad = f"{kimlik}_{varyant}_t{tohum}"
                sf.write(cikti / f"{ad}.wav", temiz, motor.sr)
                sf.write(cikti / f"{ad}_ham.wav", ham, motor.sr)
                r = {"deney": kimlik, "varyant": varyant, "tohum": tohum, "metin": metin, "okunus": okunus,
                     "kesilen": kesilen, "uretim_sn": gecen, "rtf": gecen / (len(ham) / motor.sr)}
                r.update(olc(temiz, motor.sr, okunus))
                satirlar.append(r)
                print(f"[{n}/{toplam}] t{tohum} {kimlik}/{varyant}: {r['sure']:.2f} sn, üretim {gecen:.1f} sn")

    # GPU'da aynı tohum aynı sesi veriyor mu?
    kimlik, _, varyantlar = DENEYLER[0]
    okunus = sm.telaffuza_cevir(varyantlar[0][1], kurallar)
    tekrar = motor.uret(okunus, ref, ayar.heyecan, ayar.cfg, ayar.sicaklik, a.tohumlar[0])
    ilk, _ = sf.read(cikti / f"{kimlik}_{varyantlar[0][0]}_t{a.tohumlar[0]}_ham.wav", dtype="float32")
    if len(ilk) == len(tekrar):
        fark = float(np.abs(ilk - tekrar).max())
        tekrar_sonuc = "birebir aynı" if fark < 1e-4 else f"uzunluk aynı, en büyük örnek farkı {fark:.4f}"
    else:
        tekrar_sonuc = f"FARKLI (uzunluk {len(ilk)} / {len(tekrar)} örnek)"
    print("Tekrar üretilebilirlik:", tekrar_sonuc)

    alanlar = ["deney", "varyant", "tohum", "metin", "okunus", "uretim_sn", "rtf", *[k for k, _, _ in METRIKLER]]
    with open(cikti / "olcumler.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=alanlar, extrasaction="ignore")
        w.writeheader()
        w.writerows(satirlar)

    rtf = ist.mean(r["rtf"] for r in satirlar)
    bilgi = {"Tarih": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "Model": motor.cihaz,
             "Referans": Path(a.referans).name if ref else "yok (hazır ses)",
             "Ayarlar": f"heyecan {ayar.heyecan}, cfg {ayar.cfg}, sıcaklık {ayar.sicaklik}",
             "Tohumlar": " ".join(map(str, a.tohumlar)),
             "Üretim sayısı": f"{len(satirlar)} (+1 tekrar kontrolü), toplam {time.time() - bas:.0f} sn, ort. RTF {rtf:.2f}",
             "Aynı tohumla tekrar": tekrar_sonuc}
    rapor_yaz(satirlar, a.tohumlar, bilgi, cikti / "rapor.md")
    print("Rapor:", cikti / "rapor.md")


if __name__ == "__main__":
    main()
