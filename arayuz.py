"""
esuc0des ses stüdyosu (arayüz).

Çalıştırma (proje klasöründe, sanal ortam açıkken):
    python arayuz.py

Tarayıcıda kendiliğinden açılır (http://127.0.0.1:7860). Sadece senin bilgisayarında çalışır,
internete açılmaz. Kapatmak için PowerShell penceresinde Ctrl+C.
"""

import argparse
import datetime as dt
import time
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf

import ses_motoru as sm

KLASOR = Path(__file__).resolve().parent
CIKTI = KLASOR / "cikti"
TELAFFUZ = KLASOR / "telaffuz.txt"
VARSAYILAN_REF = KLASOR / "referans.m4a"

ORNEK_METIN = """Bilgisayarın şu an gerçekten donanımda mı çalışıyor? [0.6] Yoksa bir simülasyonun içinde mi?

2006 yılında Joanna Rutkowska, Blue Pill adında bir saldırı tanıttı.
Fikir basit ama ürkütücüydü. [0.4] İşletim sistemini, hiç fark ettirmeden bir sanal makineye taşımak."""

YARDIM = """**Metin işaretleri:** `[0.5]` o noktada 0,5 sn duraklama · boş satır = paragraf arası.
Duraklamalar noktalamaya göre kendiliğinden ayarlanır (virgül kısa, nokta orta, soru işareti uzun)."""

motor: sm.Motor | None = None


# ---------------------------------------------------------------- yardımcılar

def ayar_yap(heyecan, cfg, sicaklik, hiz, duraklama, oda, oda_db, son_bosluk, ref_bas):
    return sm.Ayarlar(heyecan=heyecan, cfg=cfg, sicaklik=sicaklik, hiz=hiz,
                      duraklama_carpani=duraklama, oda_sesi=oda, oda_sesi_db=oda_db,
                      son_bosluk=son_bosluk, ref_baslangic=ref_bas)


def tablo(parcalar, kurallar):
    satirlar = []
    for i, p in enumerate(parcalar):
        okunus = sm.telaffuza_cevir(p["metin"], kurallar)
        if "cer" not in p:
            duydu = ""
        elif p["cer"] == 0:
            duydu = "✓"
        else:
            yazi = p["whisper"] if len(p["whisper"]) <= 80 else p["whisper"][:77] + "…"
            duydu = f'{yazi} (hata %{p["cer"] * 100:.0f})'
        satirlar.append([i, p["metin"], okunus if okunus != p["metin"] else "",
                         f'{p["ara"]:.2f}' + (" (elle)" if p["elle"] else ""),
                         p.get("durum", ""), duydu])
    return satirlar


TABLO_BASLIK = ["#", "Metin", "Okunuş (telaffuz sözlüğünden)", "Sonraki duraklama (sn)", "Durum", "Whisper duydu"]

# ---------------------------------------------------------------- Whisper kontrolü
# Her parça üretildikten sonra Whisper ile yazıya çevrilir, metinle karşılaştırılır (dogrulama.py).
# Ölçüm (NOTLAR.md): iyi parçalar CER 0–0,07; bozuk okunan "Blue Pill" 0,18–0,32; çok kısa kliplerde
# Whisper'ın kendisi de yanılabiliyor ("yaptı" → "yoktu", 0,18). Bu yüzden kısa metinde eşik daha gevşek.
WHISPER_ESIK = 0.15
WHISPER_ESIK_KISA = 0.25      # normalleştirilmiş metin 25 harften kısaysa
WHISPER_CIHAZLARI = [("İşlemci (önerilen, ekran kartına dokunmaz)", "cpu"),
                     ("Ekran kartı (~10× hızlı, 4 GB VRAM'de sıkışık)", "cuda")]
_whisper = None  # (cihaz, Whisper) — ilk kullanımda yüklenir, sonra bellekte kalır


def whisper_al(cihaz):
    global _whisper
    if _whisper is None or _whisper[0] != cihaz:
        from dogrulama import Whisper
        _whisper = None
        _whisper = (cihaz, Whisper(cihaz=cihaz))
    return _whisper[1]


def whisper_kontrol(p, temiz, okunus, cihaz):
    """Döndürür: uyarı metni ya da None. Sonucu p["whisper"], p["cer"]'e yazar."""
    from dogrulama import hata_oranlari, normallestir
    tahmin = whisper_al(cihaz).yaziya_cevir(temiz, motor.sr)
    # Whisper yazılışı da okunuşu da yazabilir ("Blue Pill" / "Blu Pil"); hangisine yakınsa o sayılır
    cer = min(hata_oranlari(p["metin"], tahmin)[0], hata_oranlari(okunus, tahmin)[0])
    p["whisper"], p["cer"] = tahmin, cer
    esik = WHISPER_ESIK if len(normallestir(p["metin"])) >= 25 else WHISPER_ESIK_KISA
    return f"⚠️ Whisper farklı duydu (hata %{cer * 100:.0f}), dinle" if cer > esik else None


def oda_kaynagi(oda_dosyasi, sr):
    if not oda_dosyasi:
        return None
    try:
        if sm.ffmpeg_var():
            hedef = CIKTI / "_oda_24k.wav"
            sm.donustur(Path(oda_dosyasi), hedef)
            ses, _ = sf.read(hedef, dtype="float32")
        else:
            ses, _ = sf.read(oda_dosyasi, dtype="float32")
        return ses if ses.ndim == 1 else ses.mean(axis=1)
    except Exception:
        return None


def finali_kur(durum, ayar):
    """Temiz parçalardan son dosyayı ve altyazıyı (yeniden) oluşturur."""
    klasor = Path(durum["klasor"])
    sesler = [sf.read(klasor / f"parca_{i:02d}.wav", dtype="float32")[0] for i in range(len(durum["parcalar"]))]
    aralar = [p["ara"] for p in durum["parcalar"]]
    birlesik, zaman = sm.birlestir(sesler, aralar, motor.sr, ayar, durum.get("oda"))
    ara = klasor / "_birlesik.wav"
    sf.write(ara, birlesik, motor.sr)
    final = klasor / "seslendirme.wav"
    sm.seviye_ve_hiz(ara, final, ayar.hiz)
    ara.unlink(missing_ok=True)
    srt = klasor / "altyazi.srt"
    srt.write_text(sm.srt_olustur(durum["parcalar"], zaman, ayar.hiz), encoding="utf-8")
    return str(final), [str(final), str(srt)]


def parcayi_uret(i, durum, ayar, kurallar):
    p = durum["parcalar"][i]
    okunus = sm.telaffuza_cevir(p["metin"], kurallar)
    try:
        ham = motor.uret(okunus, durum["referans"], ayar.heyecan, ayar.cfg, ayar.sicaklik, p["tohum"])
    except ValueError as e:  # çok kısa parça vb.
        raise gr.Error(str(e))
    klasor = Path(durum["klasor"])
    sf.write(klasor / f"ham_{i:02d}.wav", ham, motor.sr)
    temiz, kesilen = sm.parcayi_temizle(ham, motor.sr, okunus)
    sf.write(klasor / f"parca_{i:02d}.wav", temiz, motor.sr)
    notlar = [f"tamam ({len(temiz) / motor.sr:.1f} sn)"]
    if kesilen > 1.0:
        notlar = [f"⚠️ sondan {kesilen:.1f} sn artık kesildi, dinle"]
    p.pop("whisper", None)
    p.pop("cer", None)
    if durum.get("whisper"):
        try:
            uyari = whisper_kontrol(p, temiz, okunus, durum["whisper"])
            if uyari:
                notlar.append(uyari)
        except Exception as e:  # Whisper sorunu seslendirmeyi durdurmasın
            notlar.append(f"Whisper hatası: {type(e).__name__}")
    p["durum"] = " · ".join(notlar)
    return p["durum"]


# ---------------------------------------------------------------- olaylar

def onizle(metin, *ayarlar):
    ayar = ayar_yap(*ayarlar)
    parcalar = sm.metni_coz(metin, ayar)
    return tablo(parcalar, sm.telaffuz_yukle(TELAFFUZ))


def tohumlari_ata(parcalar, sabit_ac, sabit_tohum):
    """Sabit tohum açıksa her parça aynı tohumu alır (A/B testi: aynı cümlenin farklı halleri
    karşılaştırılabilsin). Kapalıysa zamana bağlı taban + parça sırası."""
    if sabit_ac:
        tohum = int(sabit_tohum or 0)
        for p in parcalar:
            p["tohum"] = tohum
        return f"Tohum: sabit {tohum} (tüm parçalar)"
    taban = int(time.time()) % 100000
    for i, p in enumerate(parcalar):
        p["tohum"] = taban + i
    return f"Tohum: rastgele (taban {taban} + parça sırası)"


def seslendir(metin, referans, oda_dosyasi, sabit_ac, sabit_tohum, whisper_ac, whisper_cihaz, *ayarlar,
              progress=gr.Progress()):
    if not metin.strip():
        raise gr.Error("Metin boş.")
    ayar = ayar_yap(*ayarlar)
    kurallar = sm.telaffuz_yukle(TELAFFUZ)
    parcalar = sm.metni_coz(metin, ayar)
    klasor = CIKTI / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    klasor.mkdir(parents=True, exist_ok=True)
    (klasor / "metin.txt").write_text(metin, encoding="utf-8")
    gunluk = [f"Klasör: {klasor}", motor_durumu()]

    ref_yolu = None
    if referans:
        progress(0, desc="Referans hazırlanıyor")
        ref_yolu = str(sm.referansi_hazirla(Path(referans), klasor / "referans.wav",
                                            ayar.ref_baslangic, ayar.ref_sure))
        gunluk.append(f"Referans: {Path(referans).name} ({ayar.ref_baslangic:.1f}. sn'den itibaren {ayar.ref_sure:.0f} sn)")
    else:
        gunluk.append("Referans yok: modelin hazır sesi kullanılıyor (klon değil).")

    gunluk.append(tohumlari_ata(parcalar, sabit_ac, sabit_tohum))
    durum = {"klasor": str(klasor), "parcalar": parcalar, "referans": ref_yolu,
             "oda": oda_kaynagi(oda_dosyasi, motor.sr), "whisper": None}
    if ayar.oda_sesi:
        gunluk.append("Oda sesi: " + ("kaydından" if durum["oda"] is not None else "yapay (pembe gürültü)"))
    if whisper_ac:
        try:
            progress(0, desc="Whisper yükleniyor (ilk seferde ~10 sn)")
            whisper_al(whisper_cihaz)
            durum["whisper"] = whisper_cihaz
            gunluk.append(f"Whisper kontrolü: açık ({'işlemci' if whisper_cihaz == 'cpu' else 'ekran kartı'})")
        except Exception as e:
            gunluk.append(f"Whisper yüklenemedi, kontrol kapalı: {type(e).__name__}: {e}")

    bas = time.time()
    for i, p in enumerate(parcalar):
        progress((i, len(parcalar)), desc=f"Parça {i + 1}/{len(parcalar)}: {p['metin'][:40]}")
        sonuc = parcayi_uret(i, durum, ayar, kurallar)
        gunluk.append(f"[{i}] {sonuc}")
    progress((len(parcalar), len(parcalar)), desc="Birleştiriliyor")
    final, dosyalar = finali_kur(durum, ayar)
    if durum["whisper"]:
        uyarili = [i for i, p in enumerate(parcalar) if "Whisper farklı" in p.get("durum", "")]
        gunluk.append(f"Whisper: {len(parcalar) - len(uyarili)}/{len(parcalar)} parça metinle uyumlu"
                      + (f"; dinlenmesi gerekenler: {', '.join(map(str, uyarili))}" if uyarili else ""))
    gunluk.append(f"Bitti: {time.time() - bas:.0f} sn sürdü. Dosyalar: seslendirme.wav, altyazi.srt")

    secenekler = [f"{i}: {p['metin'][:50]}" for i, p in enumerate(parcalar)]
    return (final, dosyalar, "\n".join(gunluk), tablo(parcalar, kurallar), durum,
            gr.Dropdown(choices=secenekler, value=secenekler[0] if secenekler else None, interactive=True))


def _indeks(secim):
    return int(str(secim).split(":", 1)[0])


def parca_goster(secim, durum):
    if not durum or secim is None:
        return None, None, ""
    i = _indeks(secim)
    klasor = Path(durum["klasor"])
    p = durum["parcalar"][i]
    return str(klasor / f"parca_{i:02d}.wav"), str(klasor / f"ham_{i:02d}.wav"), p.get("durum", "")


def parca_yeniden(secim, durum, *ayarlar, progress=gr.Progress()):
    if not durum or secim is None:
        raise gr.Error("Önce seslendirme yap.")
    ayar = ayar_yap(*ayarlar)
    kurallar = sm.telaffuz_yukle(TELAFFUZ)
    i = _indeks(secim)
    p = durum["parcalar"][i]
    p["tohum"] = p["tohum"] + 1000  # yeni bir çekim
    progress(0.2, desc=f"Parça {i} yeniden üretiliyor")
    sonuc = parcayi_uret(i, durum, ayar, kurallar)
    progress(0.8, desc="Birleştiriliyor")
    final, dosyalar = finali_kur(durum, ayar)
    klasor = Path(durum["klasor"])
    return (str(klasor / f"parca_{i:02d}.wav"), str(klasor / f"ham_{i:02d}.wav"), sonuc,
            final, dosyalar, tablo(durum["parcalar"], kurallar), durum)


def telaffuz_oku():
    return TELAFFUZ.read_text(encoding="utf-8") if TELAFFUZ.exists() else "# yazılış = okunuş\n"


def telaffuz_kaydet(icerik):
    TELAFFUZ.write_text(icerik, encoding="utf-8")
    return f"Kaydedildi: {len(sm.telaffuz_yukle(TELAFFUZ))} kural. Bir sonraki üretimde kullanılacak."


def motor_durumu():
    return f"Model: {motor.cihaz}" if motor and motor.cihaz else "Model yüklenmedi"


# ---------------------------------------------------------------- arayüz

def arayuz_kur(durum_metni):
    with gr.Blocks(title="esuc0des ses stüdyosu") as uygulama:
        gr.Markdown("# esuc0des ses stüdyosu")
        gr.Markdown(f"`{durum_metni}`")
        durum = gr.State(None)

        with gr.Tab("Seslendirme"):
            with gr.Row():
                with gr.Column(scale=3):
                    metin = gr.Textbox(label="Metin", value=ORNEK_METIN, lines=10)
                    gr.Markdown(YARDIM)
                    with gr.Row():
                        onizle_btn = gr.Button("1 · Parçaları önizle")
                        seslendir_btn = gr.Button("2 · Seslendir", variant="primary")
                with gr.Column(scale=2):
                    referans = gr.Audio(label="Referans ses (senin kaydın)", type="filepath",
                                        sources=["upload"],
                                        value=str(VARSAYILAN_REF) if VARSAYILAN_REF.exists() else None)
                    oda = gr.Audio(label="Oda sesi kaydı (opsiyonel, 5 sn sessizlik)", type="filepath",
                                   sources=["upload"])
                    with gr.Accordion("Ayarlar", open=False):
                        heyecan = gr.Slider(0.25, 1.0, 0.5, step=0.05, label="Heyecan (0.3 sakin · 0.5 doğal · 0.7 enerjik)")
                        cfg = gr.Slider(0.1, 1.0, 0.5, step=0.05, label="CFG (düşük = daha yavaş, tane tane)")
                        sicaklik = gr.Slider(0.4, 1.0, 0.7, step=0.05, label="Sıcaklık (düşük = daha kararlı)")
                        hiz = gr.Slider(0.8, 1.2, 1.0, step=0.01, label="Hız (ton bozulmadan)")
                        duraklama = gr.Slider(0.5, 2.0, 1.0, step=0.05, label="Duraklama çarpanı")
                        oda_ac = gr.Checkbox(True, label="Duraklamalarda oda sesi")
                        oda_db = gr.Slider(-60, -30, -45, step=1, label="Oda sesi seviyesi (konuşmanın kaç dB altında)")
                        son_bosluk = gr.Slider(0.0, 2.0, 0.7, step=0.1, label="Sonda boşluk (sn)")
                        ref_bas = gr.Slider(0.0, 5.0, 0.0, step=0.1, label="Referansın başlangıç saniyesi")
                        with gr.Row():
                            sabit_ac = gr.Checkbox(False, label="Sabit tohum (A/B testi: tüm parçalar aynı tohumla)")
                            sabit_tohum = gr.Number(42, precision=0, label="Tohum")
                        with gr.Row():
                            whisper_ac = gr.Checkbox(True, label="Whisper ile kontrol et (yanlış okunan parçayı işaretler)")
                            whisper_cihaz = gr.Dropdown(WHISPER_CIHAZLARI, value="cpu", label="Whisper nerede çalışsın")

            ayarlar = [heyecan, cfg, sicaklik, hiz, duraklama, oda_ac, oda_db, son_bosluk, ref_bas]

            parca_tablosu = gr.Dataframe(headers=TABLO_BASLIK, label="Parçalar", interactive=False, wrap=True)
            with gr.Row():
                final_ses = gr.Audio(label="Seslendirme", type="filepath", interactive=False)
                dosyalar = gr.File(label="İndir (WAV + SRT altyazı)", file_count="multiple")
            gunluk = gr.Textbox(label="Günlük", lines=6, interactive=False)

            gr.Markdown("### Tek parçayı düzelt")
            with gr.Row():
                parca_sec = gr.Dropdown(label="Parça", choices=[], interactive=True)
                yeniden_btn = gr.Button("Bu parçayı yeniden üret")
            with gr.Row():
                parca_temiz = gr.Audio(label="Temizlenmiş parça", type="filepath", interactive=False)
                parca_ham = gr.Audio(label="Ham çıktı (karşılaştırma için)", type="filepath", interactive=False)
            parca_bilgi = gr.Textbox(label="Parça durumu", interactive=False)

        with gr.Tab("Telaffuz sözlüğü"):
            gr.Markdown("Her satır `yazılış = okunuş`. Küçük harfli kurallar ekli halleri de kapsar "
                        "(hack = hek → hacklendi → heklendi). TAMAMI BÜYÜK harfli kurallar sadece tam kelimeye uyar.")
            sozluk = gr.Textbox(value=telaffuz_oku(), lines=22, label="telaffuz.txt")
            with gr.Row():
                kaydet_btn = gr.Button("Kaydet", variant="primary")
                sozluk_durum = gr.Markdown()

        onizle_btn.click(onizle, [metin, *ayarlar], parca_tablosu)
        seslendir_btn.click(seslendir, [metin, referans, oda, sabit_ac, sabit_tohum, whisper_ac, whisper_cihaz,
                                        *ayarlar],
                            [final_ses, dosyalar, gunluk, parca_tablosu, durum, parca_sec])
        parca_sec.change(parca_goster, [parca_sec, durum], [parca_temiz, parca_ham, parca_bilgi])
        yeniden_btn.click(parca_yeniden, [parca_sec, durum, *ayarlar],
                          [parca_temiz, parca_ham, parca_bilgi, final_ses, dosyalar, parca_tablosu, durum])
        kaydet_btn.click(telaffuz_kaydet, sozluk, sozluk_durum)
    return uygulama


def main():
    global motor
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--cpu", action="store_true", help="Ekran kartını kullanma")
    ap.add_argument("--sahte-model", action="store_true", help="Geliştirici testi: modeli yüklemeden arayüzü dene")
    ap.add_argument("--tarayici-acma", action="store_true")
    a = ap.parse_args()

    CIKTI.mkdir(exist_ok=True)
    motor = sm.Motor(sahte=a.sahte_model)
    print("Model yükleniyor, ilk açılışta biraz sürebilir...")
    durum_metni = motor.yukle(cpu_zorla=a.cpu)
    print(durum_metni)
    arayuz_kur(durum_metni).queue().launch(server_name="127.0.0.1", server_port=a.port,
                                          inbrowser=not a.tarayici_acma,
                                          allowed_paths=[str(CIKTI)])


if __name__ == "__main__":
    main()
