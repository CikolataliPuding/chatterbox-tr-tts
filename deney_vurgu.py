"""
`**vurgu**` ablasyon deneyi.

Uygulamada `**ifade**` iki şey birden yapar: (1) ifadeyi ayrı parça olarak böler, (2) o parçayı daha yüksek
heyecanla (exaggeration) üretir. Bu deney iki etkiyi ayırır:

    yok       işaretler silinmiş, heyecan 0.5            (temel)
    bolme     işaretler var, vurgu heyecanı 0.5           (sadece bölmenin etkisi)
    uygulama  işaretler var, vurgu heyecanı 0.65          (uygulamanın şu anki davranışı)
    yuksek    işaretler var, vurgu heyecanı 0.80          (doz artışı)
    tum_065   işaretler silinmiş, TÜM cümle heyecan 0.65  (bölmeden sadece heyecan)

Metin uygulamadaki gibi `metni_coz` ile parçalanır, parçalar `birlestir` ile birleşir.
Tüm parçalar aynı tohumla üretilir (arayüzdeki "Sabit tohum" gibi).

Çalıştırma (arayüz KAPALIYKEN):
    python deney_vurgu.py
    python deney_vurgu.py --sahte
Çıktı: cikti/ab_vurgu_TARIH/  (wav'lar, olcumler.csv, rapor.md)
"""

import argparse
import csv
import datetime as dt
import statistics as ist
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

import ses_motoru as sm
from deney_noktalama import olc, ort_ss, bicim, db

KLASOR = Path(__file__).resolve().parent

CUMLELER = [
    ("orta", "Cümle ortasında ifade", "Bu saldırı **hiçbir antivirüs tarafından** tespit edilemiyor."),
    ("tam", "Bütün cümle", "Bilgisayarın gerçekten donanımda mı çalışıyor? **Yoksa bir simülasyonun içinde mi?**"),
    ("kisa", "Kısa ifade, cümle sonunda", "Kazanan isim **Blue Pill**."),
]

# (kimlik, işaretler kalsın mı, temel heyecan, vurgu heyecanı)
KOSULLAR = [
    ("yok", False, 0.5, 0.5),
    ("bolme", True, 0.5, 0.5),
    ("uygulama", True, 0.5, 0.65),
    ("yuksek", True, 0.5, 0.80),
    ("tum_065", False, 0.65, 0.65),
]

METRIKLER = [
    ("parca_sayisi", "Parça sayısı", 0),
    ("sure", "Konuşma süresi (sn)", 2),
    ("hiz", "Konuşma hızı (harf/sn)", 1),
    ("en_uzun_duraklama", "En uzun iç duraklama (ms)", 0),
    ("f0_ort", "Ortalama perde (Hz)", 0),
    ("f0_aralik", "Perde aralığı (yarım ton)", 1),
    ("seviye", "Konuşma seviyesi (dBFS)", 1),
    ("tepe", "Tepe (dBFS)", 1),
    ("ham_tepe", "Model ham çıktı tepe (dBFS)", 1),
    ("ham_kirpilma", "Ham çıktıda kırpılma (‰ örnek)", 2),
    ("kesilen", "Temizlikte kesilen artık (sn)", 2),
]
VURGU_METRIKLERI = ["sure", "hiz", "f0_ort", "f0_aralik", "seviye", "tepe", "ham_tepe", "ham_kirpilma", "kesilen"]
ADLAR = {k: (ad, o) for k, ad, o in METRIKLER}


def tablo(satirlar, kosullar, metrikler, tohumlar, sec):
    """sec(satir) -> metrik sözlüğü veya None. İlk koşul temel kabul edilir."""
    s = ["| Metrik | " + " | ".join(kosullar) + " | " + " | ".join(f"Δ {k}" for k in kosullar[1:]) + " |",
         "|" + "---|" * (1 + 2 * len(kosullar) - 1)]
    for m in metrikler:
        ad, ond = ADLAR[m]
        deger = {k: {} for k in kosullar}
        for r in satirlar:
            d = sec(r)
            if d is not None and r["kosul"] in deger:
                deger[r["kosul"]][r["tohum"]] = d.get(m)
        hucre = [ad]
        for k in kosullar:
            o, ss = ort_ss(deger[k].values())
            hucre.append("–" if o is None else f"{bicim(o, ond)} ± {bicim(ss, ond)}")
        for k in kosullar[1:]:
            farklar = [deger[k][t] - deger[kosullar[0]][t] for t in tohumlar
                       if deger[k].get(t) is not None and deger[kosullar[0]].get(t) is not None]
            if farklar:
                o = ist.mean(farklar)
                ayni = sum(1 for f in farklar if f != 0 and np.sign(f) == np.sign(o))
                hucre.append(f"{bicim(o, ond, True)} ({ayni}/{len(farklar)})")
            else:
                hucre.append("–")
        s.append("| " + " | ".join(hucre) + " |")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tohumlar", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--referans", default=str(KLASOR / "referans.m4a"))
    ap.add_argument("--sahte", action="store_true")
    ap.add_argument("--arayuz", metavar="URL", help="Açık arayüzün modelini kullan, ör. http://127.0.0.1:7860/")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

    temel = sm.Ayarlar()
    kurallar = sm.telaffuz_yukle(KLASOR / "telaffuz.txt")
    cikti = KLASOR / "cikti" / dt.datetime.now().strftime("ab_vurgu_%Y%m%d_%H%M%S")
    cikti.mkdir(parents=True)
    uretim = 0
    ref = None
    if a.arayuz:
        # Açık arayüzün yüklü modelini kullan: "Seslendir"i API'den çağır, kaydettiği parçaları oku.
        from gradio_client import Client, handle_file
        istemci = Client(a.arayuz, verbose=False)
        sr, cihaz = 24000, f"açık arayüz ({a.arayuz})"
        ref_dosya = handle_file(a.referans) if Path(a.referans).exists() else None
        ref = a.referans if ref_dosya else None
        uygulama_ciktilari = cikti / "uygulama_klasorleri"
        uygulama_ciktilari.mkdir()
    else:
        motor = sm.Motor(sahte=a.sahte)
        print(motor.yukle())
        sr, cihaz = motor.sr, motor.cihaz
        if Path(a.referans).exists():
            ref = str(sm.referansi_hazirla(Path(a.referans), cikti / "referans.wav", temel.ref_baslangic, temel.ref_sure))

    def arayuzden_uret(yazi, ayar, parcalar, tohum, ad):
        """Döndürür: ([(ham, temiz, kesilen), ...], çöken parça metinleri)"""
        nonlocal uretim
        uretim += len(parcalar)
        once = {p.name for p in (KLASOR / "cikti").iterdir()}
        hata = None
        try:
            sonuc = istemci.predict(yazi, ref_dosya, None, True, tohum, ayar.heyecan, ayar.cfg, ayar.sicaklik,
                                    ayar.vurgu_heyecan, ayar.hiz, ayar.duraklama_carpani, ayar.oda_sesi,
                                    ayar.oda_sesi_db, ayar.son_bosluk, ayar.ref_baslangic, api_name="/seslendir")
            klasor = Path(sonuc[2].splitlines()[0].split("Klasör: ", 1)[1].strip())
        except Exception as e:  # arayüz içinde model çöktü
            hata = f"{type(e).__name__}: {e}"
            yeni = sorted(set(p.name for p in (KLASOR / "cikti").iterdir()) - once)
            yeni = [y for y in yeni if not y.startswith("ab_")]
            klasor = KLASOR / "cikti" / yeni[-1] if yeni else None
        sonuclar, cokenler = [], []
        for i, p in enumerate(parcalar):
            okunus = sm.telaffuza_cevir(p["metin"], kurallar)
            dosya = klasor / f"ham_{i:02d}.wav" if klasor else None
            if hata and (dosya is None or not dosya.exists() or not (klasor / f"parca_{i:02d}.wav").exists()):
                cokenler.append(p["metin"])
                print(f"  ÇÖKTÜ: {okunus!r} (tohum {tohum}): {hata[:200]}")
                break
            ham, _ = sf.read(dosya, dtype="float32")
            temiz, k = sm.parcayi_temizle(ham, sr, okunus)
            sonuclar.append((ham, temiz, k))
        if klasor and klasor.exists():
            klasor.rename(uygulama_ciktilari / ad)
        return sonuclar, cokenler

    onbellek = {}  # (okunus, heyecan, tohum) -> (ham, temiz, kesilen); aynı parça koşullar arasında bir kez üretilir

    def yerelde_uret(yazi, ayar, parcalar, tohum, ad):
        sonuclar = [parca(sm.telaffuza_cevir(p["metin"], kurallar),
                          ayar.vurgu_heyecan if p["vurgu"] else ayar.heyecan, tohum) for p in parcalar]
        cokenler = [p["metin"] for p, s in zip(parcalar, sonuclar) if s is None]
        return sonuclar, cokenler

    def parca(okunus, heyecan, tohum):
        nonlocal uretim
        anahtar = (okunus, heyecan, tohum)
        if anahtar not in onbellek:
            uretim += 1
            try:
                ham = motor.uret(okunus, ref, heyecan, temel.cfg, temel.sicaklik, tohum)
            except Exception as e:  # Chatterbox çok kısa metinlerde çökebiliyor; kaydet, devam et
                print(f"  ÇÖKTÜ: {okunus!r} (heyecan {heyecan}, tohum {tohum}): {type(e).__name__}: {e}")
                onbellek[anahtar] = None
                return None
            temiz, kesilen = sm.parcayi_temizle(ham, sr, okunus)
            onbellek[anahtar] = (ham, temiz, kesilen)
        return onbellek[anahtar]

    olcum_ayari = replace(temel, oda_sesi=False, son_bosluk=0.0)  # ölçüm gürültüsüz, sondaki boşluksuz
    satirlar, bas = [], time.time()
    toplam = len(a.tohumlar) * len(CUMLELER) * len(KOSULLAR)
    n = 0
    for tohum in a.tohumlar:
        for ckim, _, metin in CUMLELER:
            for kkim, isaretli, heyecan, vurgu_h in KOSULLAR:
                n += 1
                yazi = metin if isaretli else metin.replace("**", "")
                ayar = replace(temel, heyecan=heyecan, vurgu_heyecan=vurgu_h)
                parcalar = sm.metni_coz(yazi, ayar)
                hamlar, temizler, vurgulu = [], [], None
                kesilen = 0.0
                uret = arayuzden_uret if a.arayuz else yerelde_uret
                sonuclar, cokenler = uret(yazi, ayar, parcalar, tohum, f"{ckim}_{kkim}_t{tohum}")
                if cokenler:
                    satirlar.append({"cumle": ckim, "kosul": kkim, "tohum": tohum, "_vurgulu": None,
                                     "parcalar": " | ".join(p["metin"] for p in parcalar),
                                     "parca_sayisi": len(parcalar), "coken": " | ".join(cokenler)})
                    print(f"[{n}/{toplam}] t{tohum} {ckim}/{kkim}: ÇÖKTÜ ({', '.join(map(repr, cokenler))})")
                    continue
                for p, (ham, temiz, k) in zip(parcalar, sonuclar):
                    okunus = sm.telaffuza_cevir(p["metin"], kurallar)
                    hamlar.append(ham)
                    temizler.append(temiz)
                    kesilen += k
                    if p["vurgu"]:
                        vurgulu = olc(temiz, sr, okunus)
                        vurgulu.update(kesilen=k, ham_tepe=db(np.abs(ham).max()),
                                       ham_kirpilma=float(np.mean(np.abs(ham) >= 0.99) * 1000))
                aralar = [p["ara"] for p in parcalar]
                birlesik, _ = sm.birlestir(temizler, aralar, sr, olcum_ayari)
                dinle, _ = sm.birlestir(temizler, aralar, sr, ayar)
                sf.write(cikti / f"{ckim}_{kkim}_t{tohum}.wav", dinle, sr)
                tum_ham = np.concatenate(hamlar)
                okunus_tum = " ".join(sm.telaffuza_cevir(p["metin"], kurallar) for p in parcalar)
                r = {"cumle": ckim, "kosul": kkim, "tohum": tohum, "parcalar": " | ".join(p["metin"] for p in parcalar),
                     "parca_sayisi": len(parcalar), "kesilen": kesilen,
                     "ham_tepe": db(np.abs(tum_ham).max()),
                     "ham_kirpilma": float(np.mean(np.abs(tum_ham) >= 0.99) * 1000)}
                m = olc(birlesik, sr, okunus_tum)
                m.pop("kesilen", None)
                r.update(m)
                r["_vurgulu"] = vurgulu
                if vurgulu:
                    r.update({f"vurgulu_{k}": vurgulu.get(k) for k in VURGU_METRIKLERI})
                satirlar.append(r)
                print(f"[{n}/{toplam}] t{tohum} {ckim}/{kkim}: {len(parcalar)} parça, {r['sure']:.2f} sn "
                      f"(üretilen {uretim}, {time.time() - bas:.0f} sn)")

    alanlar = ["cumle", "kosul", "tohum", "parcalar", "coken", *[k for k, _, _ in METRIKLER],
               *[f"vurgulu_{k}" for k in VURGU_METRIKLERI]]
    with open(cikti / "olcumler.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=alanlar, extrasaction="ignore")
        w.writeheader()
        w.writerows(satirlar)

    k_adlari = [k for k, *_ in KOSULLAR]
    s = ["# Vurgu ablasyon deneyi", "",
         f"- Tarih: {dt.datetime.now():%Y-%m-%d %H:%M}", f"- Model: {cihaz}",
         f"- Referans: {Path(a.referans).name if ref else 'yok'}",
         f"- Tohumlar: {' '.join(map(str, a.tohumlar))}; model çağrısı: {uretim}; süre: {time.time() - bas:.0f} sn",
         "", "Koşullar:", ""]
    s += [f"- **{k}**: işaret {'var' if i else 'yok'}, temel heyecan {h}, vurgu heyecanı {v}" for k, i, h, v in KOSULLAR]
    s += ["", "Değerler ortalama ± standart sapma. Δ = koşul − ilk sütun (aynı tohumla); parantez: kaç tohumda aynı yönde.",
          "Bütün cümle ölçümleri oda sesi ve sondaki boşluk olmadan yapıldı.", ""]
    for ckim, baslik, metin in CUMLELER:
        ornek = next(r for r in satirlar if r["cumle"] == ckim and r["kosul"] == "uygulama")
        s += [f"## {baslik}", "", f"Metin: `{metin}`", "", f"Uygulamadaki parçalar: `{ornek['parcalar']}`", ""]
        coken = [r for r in satirlar if r["cumle"] == ckim and r.get("coken")]
        if coken:
            s += [f"**Model çöktü ({len(coken)} koşul×tohum):** " +
                  "; ".join(f"{r['kosul']}/t{r['tohum']} → `{r['coken']}`" for r in coken), ""]
        s += ["### Bütün cümle", ""]
        s += tablo([r for r in satirlar if r["cumle"] == ckim], k_adlari, [k for k, _, _ in METRIKLER], a.tohumlar,
                   lambda r: r)
        s += ["", "### Sadece vurgulu parça (bölme sabit, heyecan dozu 0.5 → 0.65 → 0.80)", ""]
        s += tablo([r for r in satirlar if r["cumle"] == ckim], ["bolme", "uygulama", "yuksek"], VURGU_METRIKLERI,
                   a.tohumlar, lambda r: r["_vurgulu"])
        s.append("")
    (cikti / "rapor.md").write_text("\n".join(s), encoding="utf-8")
    print("Rapor:", cikti / "rapor.md")


if __name__ == "__main__":
    main()
