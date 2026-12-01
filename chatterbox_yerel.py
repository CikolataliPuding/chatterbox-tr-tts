"""
esuc0des: Chatterbox ile kendi sesini klonla (yerel bilgisayar).

Kullanım:
    python chatterbox_yerel.py --referans referans.m4a --metin metin.txt
    python chatterbox_yerel.py --referans referans.m4a --metin metin.txt --yeniden 2     # sadece 2. parçayı yeniden üret
    python chatterbox_yerel.py --metin metin.txt                                         # modelin hazır sesiyle (test)

Telaffuz: klasördeki telaffuz.txt otomatik okunur (örnek satır:  hack = hek).

metin.txt içinde kullanılabilen işaretler:
    [0.5]          tam o noktada 0,5 saniye sessizlik
    **ifade**      bu kısım daha vurgulu/heyecanlı üretilir (cümle veya ifade için)
    boş satır      paragraf arası, normal cümle arasından daha uzun duraklama

Çıktılar "cikti" klasörüne yazılır:
    parca_00.wav ...      her cümle ayrı (temizlenmiş)
    seslendirme.wav       hepsi birleşik, ses seviyesi Instagram'a göre ayarlı
"""

import argparse
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

# Windows Akıllı Uygulama Denetimi, scikit-learn'ün imzasız DLL'lerini engelleyebiliyor.
# librosa bu modülü sadece dolaylı olarak yüklüyor; bizim kullandığımız kısım ona ihtiyaç duymuyor.
try:
    import sklearn.decomposition  # noqa: F401
except ImportError:
    _bos = types.ModuleType("sklearn.decomposition")
    sys.modules["sklearn.decomposition"] = _bos
    if "sklearn" in sys.modules:
        setattr(sys.modules["sklearn"], "decomposition", _bos)
    print("Not: scikit-learn DLL'i engellendi, gerekmediği için atlandı.")

import librosa
import numpy as np
import soundfile as sf
import torch
from chatterbox.mtl_tts import ChatterboxMultilingualTTS


# ---------------------------------------------------------------- metin

def cumlelere_bol(metin: str, azami: int) -> list[str]:
    """Her parça mümkünse tek cümle olsun; çok uzun cümleler virgülden bölünür."""
    metin = " ".join(metin.split())
    cumleler = [c for c in re.split(r"(?<=[.!?…])\s+", metin) if c]
    parcalar = []
    for c in cumleler:
        if len(c) <= azami:
            parcalar.append(c)
            continue
        simdiki = ""
        for p in re.split(r"(?<=[,;:])\s+", c):
            if simdiki and len(simdiki) + len(p) + 1 > azami:
                parcalar.append(simdiki)
                simdiki = p
            else:
                simdiki = (simdiki + " " + p).strip()
        if simdiki:
            parcalar.append(simdiki)
    return parcalar


def telaffuz_sozlugu_yukle(dosya: Path) -> list[tuple[re.Pattern, str]]:
    """
    Satır biçimi:  yazılış = okunuş   (# ile başlayan satırlar yorum)
    Kelime başına uyar, yani 'hack = hek' kuralı hacklendi, hacklemek gibi ekli halleri de kapsar.
    Tamamı büyük harf olan kurallar (SMS, API) sadece tam kelimeye uyar.
    Uzun kurallar önce uygulanır ('hacker' kuralı 'hack'ten önce gelir).
    """
    if not dosya or not dosya.exists():
        return []
    kurallar = []
    for satir in dosya.read_text(encoding="utf-8").splitlines():
        satir = satir.split("#", 1)[0].strip()
        if "=" not in satir:
            continue
        yazilis, okunus = (x.strip() for x in satir.split("=", 1))
        if yazilis:
            kurallar.append((yazilis, okunus))
    kurallar.sort(key=lambda k: len(k[0]), reverse=True)
    derlenmis = []
    for y, o in kurallar:
        if y.isupper():
            # Kısaltma (SMS, API): sadece tam kelime ve büyük harfle; SMS'le gibi kesme işaretli ekler de olur.
            derlenmis.append((re.compile(r"(?<!\w)" + re.escape(y) + r"(?!\w)"), o))
        else:
            # Normal kelime: kelime başına uyar, ekli halleri de kapsar.
            derlenmis.append((re.compile(r"(?<!\w)" + re.escape(y), re.IGNORECASE), o))
    return derlenmis


def telaffuza_cevir(metin: str, kurallar) -> str:
    for desen, okunus in kurallar:
        metin = desen.sub(okunus, metin)
    return metin


DURAK = re.compile(r"\[\s*(\d+(?:[.,]\d+)?)\s*\]")
VURGU = re.compile(r"\*\*(.+?)\*\*", re.S)
CUMLE_SONU = tuple(".!?…")


def metni_coz(metin: str, azami: int, cumle_arasi: float, paragraf_arasi: float) -> list[dict]:
    """
    metin.txt'yi üretilecek parçalara çevirir. Her parça: {"metin", "vurgu", "ara"}
    "ara" = parçadan sonra eklenecek sessizlik (saniye).
    """
    parcalar: list[dict] = []

    def ekle(yazi: str, vurgu: bool):
        for c in cumlelere_bol(yazi, azami):
            # cümle bitiyorsa normal ara, cümle ortasında bölündüyse çok kısa ara
            ara = cumle_arasi if c.rstrip().endswith(CUMLE_SONU) else 0.08
            parcalar.append({"metin": c, "vurgu": vurgu, "ara": ara})

    paragraflar = [p for p in re.split(r"\n\s*\n", metin.strip()) if p.strip()]
    for pi, paragraf in enumerate(paragraflar):
        # [0.5] işaretlerinden böl
        bolumler = DURAK.split(paragraf)  # metin, süre, metin, süre, ...
        for bi, bolum in enumerate(bolumler):
            if bi % 2 == 1:  # süre
                if parcalar:
                    parcalar[-1]["ara"] = float(bolum.replace(",", "."))
                continue
            # **vurgu** işaretlerinden böl
            konum = 0
            for m in VURGU.finditer(bolum):
                if bolum[konum:m.start()].strip():
                    ekle(bolum[konum:m.start()], False)
                if m.group(1).strip():
                    ekle(m.group(1), True)
                konum = m.end()
            if bolum[konum:].strip():
                ekle(bolum[konum:], False)
        if parcalar and pi < len(paragraflar) - 1 and not DURAK.search(paragraf.rstrip()[-8:]):
            parcalar[-1]["ara"] = max(parcalar[-1]["ara"], paragraf_arasi)
    return parcalar


# ---------------------------------------------------------------- ses temizliği

def referansi_hazirla(kaynak: Path, hedef: Path, baslangic: float, sure: float) -> Path:
    """Mono 24 kHz'e çevirir, istenen bölümü keser, uğultu/gürültüyü azaltır, seviyeyi eşitler."""
    if shutil.which("ffmpeg") is None:
        if kaynak.suffix.lower() != ".wav":
            sys.exit("ffmpeg bulunamadı. Ya ffmpeg kur (winget install ffmpeg) ya da referansı .wav olarak ver.")
        print("ffmpeg yok, referans olduğu gibi kullanılıyor.")
        return kaynak
    filtre = "highpass=f=80,afftdn=nf=-25,loudnorm=I=-20:TP=-2:LRA=11"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(baslangic), "-t", str(sure),
         "-i", str(kaynak), "-af", filtre, "-ac", "1", "-ar", "24000", str(hedef)],
        check=True,
    )
    return hedef


def parcayi_temizle(ses: np.ndarray, sr: int, metin: str = "", artik_kirp: bool = True):
    """
    Modelin cümle bittikten sonra ürettiği artıkları (uğultu, mırıltı, hışırtı patlaması) keser.
    Yöntem: metnin uzunluğundan beklenen konuşma süresini tahmin eder; bu sürenin çoğu dolduktan
    sonra gelen ilk belirgin boşlukta (>= 0,25 sn) ya da uğultu benzeri seste keser.
    Döndürür: (temiz_ses, kesilen_saniye)
    """
    if ses.size == 0:
        return ses, 0.0
    orijinal = len(ses)
    if artik_kirp:
        hop = 256
        rms = librosa.feature.rms(y=ses, frame_length=1024, hop_length=hop)[0]
        db = 20 * np.log10(rms + 1e-9)
        zcr = librosa.feature.zero_crossing_rate(ses, frame_length=1024, hop_length=hop)[0]
        tepe = db.max()
        ref = np.percentile(db[db > tepe - 35], 75)

        def ozellik(a, b):
            fa, fb = a // hop, max(a // hop + 1, b // hop)
            return db[fa:fb].mean() - ref, zcr[fa:fb].mean()

        def ugultu_mu(rel, z):
            return z < 0.02 and rel < -10   # alçak frekanslı, konuşma olmayan ses

        adalar = librosa.effects.split(ses, top_db=35, frame_length=1024, hop_length=hop)
        if len(adalar):
            # baştaki kısa/sessiz kırıntıları at
            while len(adalar) > 1:
                a, b = adalar[0]
                rel, z = ozellik(a, b)
                if (b - a) < 0.15 * sr and rel < -12:
                    adalar = adalar[1:]
                else:
                    break
            # sondaki artıkları bul
            beklenen = max(0.8, len(metin) / 17.0) if metin else 0.0  # ~17 karakter/sn
            bas = adalar[0][0]
            son_indeks = len(adalar) - 1
            for k in range(1, len(adalar)):
                onceki_son = adalar[k - 1][1]
                bosluk = (adalar[k][0] - onceki_son) / sr
                rel, z = ozellik(*adalar[k])
                konusulan = (onceki_son - bas) / sr
                if (bosluk >= 0.25 or ugultu_mu(rel, z)) and konusulan >= 0.75 * beklenen:
                    son_indeks = k - 1
                    break
            ses = ses[bas: adalar[son_indeks][1]]

            # sondaki uğultu kuyruğu: düşük frekanslı (zcr ve spektral merkez düşük), sessizce süren ses.
            # Konuşmadaki uzun ünlüler de benzer görünür ama çok daha yüksek seviyededir.
            rms = librosa.feature.rms(y=ses, frame_length=1024, hop_length=hop)[0]
            rel = 20 * np.log10(rms + 1e-9) - ref
            zcr = librosa.feature.zero_crossing_rate(ses, frame_length=1024, hop_length=hop)[0]
            mrk = librosa.feature.spectral_centroid(y=ses, sr=sr, n_fft=1024, hop_length=hop)[0]
            ugultu = ((zcr < 0.015) & (mrk < 700)) | (rel < -25)
            # tek tük aykırı kareler (kesim kenarı gibi) diziyi bölmesin: 5 karelik çoğunluk filtresi
            ugultu = np.convolve(np.pad(ugultu.astype(float), 2, mode="edge"), np.ones(5) / 5, mode="valid") >= 0.6
            ugultu[-3:] = ugultu[-3:] | (rel[-3:] < -25) | ugultu[-4]  # kesim kenarındaki son kareler
            n = len(rel)
            k = n
            while k > 0 and ugultu[k - 1]:
                k -= 1
            kuyruk_sn = (n - k) * hop / sr
            if kuyruk_sn >= 0.3 and rel[k:n].mean() < -10 and k * hop / sr >= 0.75 * beklenen:
                n = k + 4  # ~40 ms pay bırak, ünlünün sönümü kesilmesin
            else:
                while n > 1 and rel[n - 1] < -25:
                    n -= 1
            ses = ses[: min(len(ses), (n + 2) * hop)]

    ses, _ = librosa.effects.trim(ses, top_db=40)
    fi, fo = int(0.015 * sr), int(0.040 * sr)
    ses = ses.astype(np.float32).copy()
    if ses.size > fi + fo:
        ses[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
        ses[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
    return ses, (orijinal - len(ses)) / sr


def seviyeyi_ayarla(girdi: Path, cikti: Path, hiz: float = 1.0, gurultu_azalt: bool = False):
    """
    Hızı (ton bozulmadan) ayarlar ve sesi Instagram/Reels için ~-14 LUFS'e getirir.
    Seviye ayarı iki geçişli ve doğrusal: tüm dosyaya tek bir kazanç uygulanır,
    sessiz kısımlar yükseltilmez (tek geçişli modda duraklamalarda robotik sesler duyulur).
    """
    if shutil.which("ffmpeg") is None:
        if hiz != 1.0:
            print("Uyarı: ffmpeg yok, --hiz uygulanamadı.")
        shutil.copy(girdi, cikti)
        return

    on = []
    if gurultu_azalt:
        on += ["highpass=f=70", "afftdn=nf=-25"]
    if hiz != 1.0:
        on.append(f"atempo={hiz}")
    hedef = "I=-14:TP=-1.5:LRA=11"

    # 1. geçiş: ölç
    olcum = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(girdi),
         "-af", ",".join(on + [f"loudnorm={hedef}:print_format=json"]), "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    ).stderr
    try:
        import json
        j = json.loads(olcum[olcum.rindex("{"): olcum.rindex("}") + 1])
        lineer = (f"loudnorm={hedef}:linear=true:measured_I={j['input_i']}:measured_TP={j['input_tp']}"
                  f":measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}:offset={j['target_offset']}")
    except (ValueError, KeyError):
        print("Uyarı: ses seviyesi ölçülemedi, seviye ayarı atlandı.")
        lineer = "anull"

    # 2. geçiş: uygula
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(girdi),
         "-af", ",".join(on + [lineer]), "-ar", "48000", str(cikti)],
        check=True,
    )


# ---------------------------------------------------------------- model

def modeli_yukle(cpu_zorla: bool):
    if not cpu_zorla and torch.cuda.is_available():
        try:
            print(f"GPU deneniyor: {torch.cuda.get_device_name(0)}")
            return ChatterboxMultilingualTTS.from_pretrained(device="cuda"), "cuda"
        except torch.cuda.OutOfMemoryError:
            print("⚠️ GPU belleği yetmedi, CPU'ya geçiliyor (yavaş ama çalışır).")
            torch.cuda.empty_cache()
    elif not cpu_zorla:
        print("⚠️ CUDA bulunamadı, CPU kullanılıyor.")
    return ChatterboxMultilingualTTS.from_pretrained(device="cpu"), "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--referans", type=Path, help="Kendi ses kaydın. Verilmezse modelin hazır sesi kullanılır")
    ap.add_argument("--metin", required=True, type=Path, help="Okunacak metnin bulunduğu .txt dosyası")
    ap.add_argument("--cikti", default=Path("cikti"), type=Path)
    ap.add_argument("--baslangic", default=0.0, type=float, help="Referansın başlangıç saniyesi")
    ap.add_argument("--sure", default=15.0, type=float, help="Referanstan kullanılacak saniye (10-20 ideal)")
    ap.add_argument("--heyecan", default=0.5, type=float, help="0.3 sakin, 0.5 doğal, 0.7+ enerjik")
    ap.add_argument("--cfg", default=0.5, type=float, help="Düşürünce (0.3) daha yavaş ve tane tane")
    ap.add_argument("--sicaklik", default=0.7, type=float, help="Düşük = daha kararlı, az tuhaflık (0.5-0.9)")
    ap.add_argument("--azami", default=160, type=int, help="Bir parçadaki en fazla karakter")
    ap.add_argument("--hiz", default=1.0, type=float,
                    help="Son sesin hızı, ton bozulmadan. 0.9 = %%10 yavaş, 1.1 = %%10 hızlı (0.5-2.0)")
    ap.add_argument("--duraklama", default=300, type=int, help="Cümleler arası sessizlik (ms)")
    ap.add_argument("--paragraf", default=700, type=int, help="Paragraflar (boş satır) arası sessizlik (ms)")
    ap.add_argument("--vurgu-heyecan", default=0.65, type=float, help="**işaretli** kısımların heyecan değeri")
    ap.add_argument("--gurultu-azalt", action="store_true",
                    help="Son dosyaya hafif gürültü azaltma uygula (varsayılan kapalı; metalik ses yapabilir)")
    ap.add_argument("--telaffuz", default=Path("telaffuz.txt"), type=Path,
                    help="Telaffuz sözlüğü (yazılış = okunuş). Varsayılan: telaffuz.txt")
    ap.add_argument("--tohum", type=int, help="Aynı sonucu tekrar almak için sabit sayı (örn. 42)")
    ap.add_argument("--artik-kirpma-kapali", action="store_true", help="Uçlardaki kısa sesleri silme")
    ap.add_argument("--yeniden", type=int, nargs="*", help="Sadece bu numaralı parçaları yeniden üret")
    ap.add_argument("--cpu", action="store_true", help="GPU'yu deneme, doğrudan CPU kullan")
    a = ap.parse_args()
    if not 0.5 <= a.hiz <= 2.0:
        sys.exit("--hiz 0.5 ile 2.0 arasında olmalı.")

    a.cikti.mkdir(exist_ok=True)
    if a.referans:
        if not a.referans.exists():
            sys.exit(f"Referans dosyası bulunamadı: {a.referans}")
        referans = str(referansi_hazirla(a.referans, a.cikti / "referans.wav", a.baslangic, a.sure))
    else:
        referans = None
        print("Referans verilmedi: modelin hazır sesi kullanılacak (klon değil, sadece test).")

    parcalar = metni_coz(a.metin.read_text(encoding="utf-8"), a.azami,
                         a.duraklama / 1000, a.paragraf / 1000)
    kurallar = telaffuz_sozlugu_yukle(a.telaffuz)
    if kurallar:
        print(f"Telaffuz sözlüğü: {len(kurallar)} kural yüklendi ({a.telaffuz}).")
    model, cihaz = modeli_yukle(a.cpu)
    print(f"Model hazır ({cihaz}). {len(parcalar)} parça var.\n")

    if a.tohum is not None:
        torch.manual_seed(a.tohum)

    hedefler = a.yeniden if a.yeniden else range(len(parcalar))
    for i in hedefler:
        if not 0 <= i < len(parcalar):
            print(f"[{i}] böyle bir parça yok, atlandı.")
            continue
        parca = parcalar[i]
        okunacak = telaffuza_cevir(parca["metin"], kurallar)
        etiket = "  [vurgu]" if parca["vurgu"] else ""
        print(f"[{i}]{etiket} {parca['metin']}   (sonra {parca['ara']:.2f} sn)")
        if okunacak != parca["metin"]:
            print(f"     okunuş: {okunacak}")
        heyecan = a.vurgu_heyecan if parca["vurgu"] else a.heyecan
        uret = lambda: model.generate(
            okunacak,
            language_id="tr",
            audio_prompt_path=referans,
            exaggeration=heyecan,
            cfg_weight=a.cfg,
            temperature=a.sicaklik,
        )
        with torch.inference_mode():
            try:
                wav = uret()
            except torch.cuda.OutOfMemoryError:
                print("⚠️ Üretim sırasında GPU belleği yetmedi, CPU'ya geçilip tekrar deneniyor.")
                del model
                torch.cuda.empty_cache()
                model, cihaz = modeli_yukle(cpu_zorla=True)
                wav = uret()
        ham = wav.squeeze().cpu().numpy()
        sf.write(a.cikti / f"ham_{i:02d}.wav", ham, model.sr)
        temiz, kesilen = parcayi_temizle(ham, model.sr, okunacak, not a.artik_kirpma_kapali)
        sf.write(a.cikti / f"parca_{i:02d}.wav", temiz, model.sr)
        if kesilen > 1.0:
            print(f"     ⚠️ sonundan {kesilen:.1f} sn artık ses kesildi. Kulağa eksik gelirse: --yeniden {i}")
        if cihaz == "cuda":
            torch.cuda.empty_cache()

    tum = []
    for i, parca in enumerate(parcalar):
        dosya = a.cikti / f"parca_{i:02d}.wav"
        if not dosya.exists():
            print(f"Uyarı: {dosya.name} yok, birleştirmede atlandı.")
            continue
        ses, _ = sf.read(dosya, dtype="float32")
        tum.append(ses)
        if i < len(parcalar) - 1:
            tum.append(np.zeros(int(model.sr * parca["ara"]), dtype=np.float32))
    if tum:
        ara = a.cikti / "_birlesik_ham.wav"
        sf.write(ara, np.concatenate(tum), model.sr)
        seviyeyi_ayarla(ara, a.cikti / "seslendirme.wav", a.hiz, a.gurultu_azalt)
        ara.unlink(missing_ok=True)
        print(f"\nBitti: {a.cikti / 'seslendirme.wav'}")


if __name__ == "__main__":
    main()
