"""
esuc0des ses motoru: Chatterbox ile seslendirme üretiminin tüm adımları.
Arayüz (arayuz.py) bu dosyayı kullanır; tek başına çalıştırılmaz.
"""

import json
import random
import re
import shutil
import subprocess
import sys
import types
from dataclasses import dataclass, field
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

import librosa
import numpy as np
import soundfile as sf


# ================================================================ ayarlar

@dataclass
class Ayarlar:
    heyecan: float = 0.5
    cfg: float = 0.5
    sicaklik: float = 0.7
    hiz: float = 1.0
    duraklama_carpani: float = 1.0   # tüm otomatik duraklamaları ölçekler
    oda_sesi: bool = True
    oda_sesi_db: float = -45.0       # konuşmanın kaç dB altında
    son_bosluk: float = 0.7          # dosya sonundaki boşluk (sn)
    azami: int = 160
    ref_baslangic: float = 0.0
    ref_sure: float = 10.0           # model zaten ilk 10 sn'yi kullanıyor


# Noktalamaya göre doğal duraklamalar (saniye). Her seferinde ±%15 oynar.
DURAKLAMALAR = {",": 0.18, ";": 0.25, ":": 0.35, ".": 0.38, "!": 0.42, "?": 0.48, "…": 0.50}
CUMLE_ICI = 0.06      # noktalamasız biten parçalar arası (ör. uzun cümle bölündüğünde)
PARAGRAF = 0.80


# ================================================================ metin

DURAK = re.compile(r"\[\s*(\d+(?:[.,]\d+)?)\s*\]")
# Eski **vurgu** işareti kaldırıldı (bkz. NOTLAR.md, vurgu ablasyonu); eski metinlerde kalan yıldızlar silinir.
YILDIZ = re.compile(r"\*+")


def cumlelere_bol(metin: str, azami: int) -> list[str]:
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


def dogal_duraklama(metin: str, sira: int, carpan: float) -> float:
    son = metin.rstrip()[-1:] if metin.strip() else ""
    temel = DURAKLAMALAR.get(son, CUMLE_ICI)
    oynama = random.Random(sira * 7919).uniform(0.85, 1.15)  # tekrar üretimde aynı kalsın
    return round(temel * oynama * carpan, 3)


def metni_coz(metin: str, ayar: Ayarlar) -> list[dict]:
    """metin -> [{"metin", "ara", "elle"}]  (ara: parçadan sonraki sessizlik, sn)"""
    parcalar: list[dict] = []
    metin = YILDIZ.sub("", metin)

    def ekle(yazi: str):
        for c in cumlelere_bol(yazi, ayar.azami):
            parcalar.append({"metin": c,
                             "ara": dogal_duraklama(c, len(parcalar), ayar.duraklama_carpani),
                             "elle": False, "paragraf": pi})

    paragraflar = [p for p in re.split(r"\n\s*\n", metin.strip()) if p.strip()]
    pi = 0
    for pi, paragraf in enumerate(paragraflar):
        bolumler = DURAK.split(paragraf)
        for bi, bolum in enumerate(bolumler):
            if bi % 2 == 1:
                if parcalar:
                    parcalar[-1]["ara"] = float(bolum.replace(",", "."))
                    parcalar[-1]["elle"] = True
                continue
            if bolum.strip():
                ekle(bolum)
        if parcalar and pi < len(paragraflar) - 1 and not parcalar[-1]["elle"]:
            parcalar[-1]["ara"] = round(PARAGRAF * ayar.duraklama_carpani, 3)
    return kisalari_birlestir(parcalar)


# Chatterbox ≤ 5 token'lık metinde her tohumda çöküyor (alignment_stream_analyzer.py:142, A[..., :-5] boş kalıyor).
# Ölçüm: "O." "Ne?" "1." "?" → 4–5 token (çöker); 3+ harfli her örnek ≥ 6 token. Bu yüzden 3 harften kısa parça birleştirilir.
KISA_HARF = 3


def _kisa_mi(p: dict) -> bool:
    return sum(ch.isalnum() for ch in p["metin"]) < KISA_HARF


def kisalari_birlestir(parcalar: list[dict]) -> list[dict]:
    """Çok kısa parçaları komşusuyla birleştirir. Öncelik: aynı paragraftaki sonraki parça (kısa parçanın
    elle duraklaması yoksa), sonra aynı paragraftaki önceki parça (onun elle duraklaması yoksa), sonra herhangi bir komşu."""
    ps = [dict(p) for p in parcalar]
    while len(ps) > 1:
        i = next((k for k, p in enumerate(ps) if _kisa_mi(p)), None)
        if i is None:
            break
        p = ps[i]
        onceki = ps[i - 1] if i > 0 else None
        sonraki = ps[i + 1] if i + 1 < len(ps) else None
        if sonraki and sonraki["paragraf"] == p["paragraf"] and not p["elle"]:
            hedef = "sonraki"
        elif onceki and onceki["paragraf"] == p["paragraf"] and not onceki["elle"]:
            hedef = "onceki"
        else:
            hedef = "sonraki" if sonraki else "onceki"
        if hedef == "sonraki":
            sonraki["metin"] = p["metin"] + " " + sonraki["metin"]
            sonraki["durum"] = "kısa cümle birleştirildi" + (
                f" ([{p['ara']:g}] duraklaması uygulanamadı)" if p["elle"] else "")
            del ps[i]
        else:
            onceki["metin"] = onceki["metin"] + " " + p["metin"]
            onceki.update(ara=p["ara"], elle=p["elle"], durum="kısa cümle birleştirildi")
            del ps[i]
    return ps


# ================================================================ telaffuz

def telaffuz_yukle(dosya: Path) -> list:
    if not dosya or not Path(dosya).exists():
        return []
    kurallar = []
    for satir in Path(dosya).read_text(encoding="utf-8").splitlines():
        satir = satir.split("#", 1)[0].strip()
        if "=" not in satir:
            continue
        y, o = (x.strip() for x in satir.split("=", 1))
        if y:
            kurallar.append((y, o))
    kurallar.sort(key=lambda k: len(k[0]), reverse=True)
    derli = []
    for y, o in kurallar:
        if y.isupper():
            derli.append((re.compile(r"(?<!\w)" + re.escape(y) + r"(?!\w)"), o))
        else:
            derli.append((re.compile(r"(?<!\w)" + re.escape(y), re.IGNORECASE), o))
    return derli


def telaffuza_cevir(metin: str, kurallar) -> str:
    metin = sayilari_yaziya(metin)
    for desen, okunus in kurallar:
        metin = desen.sub(okunus, metin)
    return metin


# ================================================================ sayılar
# Model rakamları bozuk okuyor ("2006 yılında" → "2000'ol yanında", "Ebinin 6 yılında"; Whisper ile ölçüldü,
# tohum değişince düzelmiyor). Bu yüzden okunuşta sayılar Türkçe yazıya çevrilir. Saf Python.

_BIRLER = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
_ONLAR = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
_GRUPLAR = ["", "bin", "milyon", "milyar", "trilyon"]


def _uc_hane(n: int) -> list[str]:
    y, o, b = n // 100, n // 10 % 10, n % 10
    kelime = []
    if y:
        kelime += ([] if y == 1 else [_BIRLER[y]]) + ["yüz"]
    if o:
        kelime.append(_ONLAR[o])
    if b:
        kelime.append(_BIRLER[b])
    return kelime


def sayiyi_yaziya(n: int) -> str:
    """1234 → 'bin iki yüz otuz dört'. 10^15 ve üstü rakam rakam okunur."""
    if n == 0:
        return "sıfır"
    if n >= 10 ** 15:
        return " ".join(_BIRLER[int(r)] or "sıfır" for r in str(n))
    kelime, grup = [], 0
    while n:
        n, parca = divmod(n, 1000)
        if parca:
            ad = _GRUPLAR[grup]
            hane = [] if (grup == 1 and parca == 1) else _uc_hane(parca)  # "bir bin" değil "bin"
            kelime = hane + ([ad] if ad else []) + kelime
        grup += 1
    return " ".join(kelime)


def _ondalik(tam: str, kesir: str, ayirici: str) -> str:
    sifirlar = len(kesir) - len(kesir.lstrip("0"))
    kesir_oku = " ".join(["sıfır"] * sifirlar + ([sayiyi_yaziya(int(kesir))] if kesir.strip("0") else []))
    return f"{sayiyi_yaziya(int(tam))} {ayirici} {kesir_oku}"


def _sira_sayisi(yazi: str) -> str:
    """'iki' → 'ikinci', 'dört' → 'dördüncü' (son kelimeye ünlü uyumuyla -(I)ncI)."""
    son = yazi.split()[-1]
    unlu = next(c for c in reversed(son) if c in "aeıioöuü")
    h = {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}[unlu]
    if son.endswith("t"):
        son = son[:-1] + "d"  # dört → dörd-üncü
    son = son + ("nc" + h if son[-1] in "aeıioöuü" else h + "nc" + h)
    return " ".join(yazi.split()[:-1] + [son])


# Sayı harfe yapışıksa (Win32, MP3, H264) dokunma; model/telaffuz sözlüğü halleder.
_HARF_ONCESI = r"(?<![^\W_])"   # önünde harf ya da rakam yok
_SIRA = re.compile(_HARF_ONCESI + r"(\d+)\.(?=\s+[a-zçğıöşü])")   # "1. adım" → birinci adım (arkası küçük harf)
_SAYI = re.compile(
    _HARF_ONCESI +
    r"(?P<yuzde_on>%\s?)?"                                  # %40, % 40
    r"(?P<sayi>\d{1,3}(?:\.\d{3})+(?!\d)|\d+)"                # 1.000.000 (Türkçe binlik) ya da 2006
    r"(?:(?P<ayirici>[,.])(?P<kesir>\d{1,2})(?!\d))?"         # 3,5  /  2.0 (sürüm)
    r"(?P<yuzde_son>\s?%)?"                                    # 40%
    r"(?:['’](?P<ek>[a-zçğıöşü]+))?"                           # 2006'da → iki bin altıda (kesme işareti kalkar)
    r"(?![^\W_])",                                             # arkasında harf/rakam yok (4K, 3x olduğu gibi kalır)
    re.IGNORECASE)
_SAAT = re.compile(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)")


def sayilari_yaziya(metin: str) -> str:
    """Okunuş için: '2006'da %40' → 'iki bin altıda yüzde kırk'. 14:30 → 'on dört otuz'."""
    metin = _SAAT.sub(lambda m: f"{sayiyi_yaziya(int(m.group(1)))} {sayiyi_yaziya(int(m.group(2)))}", metin)
    metin = _SIRA.sub(lambda m: _sira_sayisi(sayiyi_yaziya(int(m.group(1)))), metin)

    def cevir(m):
        sayi = int(m.group("sayi").replace(".", ""))
        if m.group("kesir"):
            yazi = _ondalik(str(sayi), m.group("kesir"), "virgül" if m.group("ayirici") == "," else "nokta")
        else:
            yazi = sayiyi_yaziya(sayi)
        if m.group("yuzde_on") or m.group("yuzde_son"):
            yazi = "yüzde " + yazi
        return yazi + (m.group("ek") or "")

    return _SAYI.sub(cevir, metin)


# ================================================================ ffmpeg yardımcıları

def ffmpeg_var() -> bool:
    return shutil.which("ffmpeg") is not None


def referansi_hazirla(kaynak: Path, hedef: Path, baslangic: float, sure: float) -> Path:
    """Mono 24 kHz, istenen bölüm, uğultu temizliği ve seviye eşitleme."""
    if not ffmpeg_var():
        if Path(kaynak).suffix.lower() != ".wav":
            raise RuntimeError("ffmpeg bulunamadı; referansı .wav olarak ver ya da ffmpeg kur.")
        return Path(kaynak)
    filtre = "highpass=f=80,afftdn=nf=-25,loudnorm=I=-20:TP=-2:LRA=11"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(baslangic), "-t", str(sure),
         "-i", str(kaynak), "-af", filtre, "-ac", "1", "-ar", "24000", str(hedef)],
        check=True,
    )
    return hedef


def donustur(kaynak: Path, hedef: Path) -> Path:
    """Filtresiz mono 24 kHz dönüşüm (oda sesi gibi, temizlenmemesi gereken kayıtlar için)."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(kaynak),
                    "-ac", "1", "-ar", "24000", str(hedef)], check=True)
    return hedef


def seviye_ve_hiz(girdi: Path, cikti: Path, hiz: float = 1.0):
    """İki geçişli doğrusal seviye ayarı (~-14 LUFS, Reels) + ton bozmadan hız."""
    if not ffmpeg_var():
        shutil.copy(girdi, cikti)
        return
    on = [f"atempo={hiz}"] if hiz != 1.0 else []
    hedef = "I=-14:TP=-1.5:LRA=11"
    olcum = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(girdi),
         "-af", ",".join(on + [f"loudnorm={hedef}:print_format=json"]), "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    ).stderr
    try:
        j = json.loads(olcum[olcum.rindex("{"): olcum.rindex("}") + 1])
        lineer = (f"loudnorm={hedef}:linear=true:measured_I={j['input_i']}:measured_TP={j['input_tp']}"
                  f":measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}"
                  f":offset={j['target_offset']}")
    except (ValueError, KeyError):
        lineer = "anull"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(girdi),
         "-af", ",".join(on + [lineer]), "-ar", "48000", str(cikti)],
        check=True,
    )


# ================================================================ temizlik

def parcayi_temizle(ses: np.ndarray, sr: int, metin: str = ""):
    """
    Cümle bittikten sonra modelin ürettiği artıkları (uğultu, mırıltı, hışırtı) keser,
    ama kelime sonunun doğal sönümünü korur (kuyruk payı + yumuşak fade).
    Döndürür: (temiz_ses, kesilen_saniye)
    """
    if ses.size == 0:
        return ses, 0.0
    orijinal = len(ses)
    hop = 256
    rms = librosa.feature.rms(y=ses, frame_length=1024, hop_length=hop)[0]
    db = 20 * np.log10(rms + 1e-9)
    zcr = librosa.feature.zero_crossing_rate(ses, frame_length=1024, hop_length=hop)[0]
    ref = np.percentile(db[db > db.max() - 35], 75)

    def ozellik(a, b):
        fa, fb = a // hop, max(a // hop + 1, b // hop)
        return db[fa:fb].mean() - ref, zcr[fa:fb].mean()

    adalar = librosa.effects.split(ses, top_db=35, frame_length=1024, hop_length=hop)
    if len(adalar) == 0:
        return ses.astype(np.float32), 0.0

    while len(adalar) > 1:  # baştaki kırıntılar
        a, b = adalar[0]
        rel, _ = ozellik(a, b)
        if (b - a) < 0.15 * sr and rel < -12:
            adalar = adalar[1:]
        else:
            break

    beklenen = max(0.8, len(metin) / 17.0) if metin else 0.0
    bas = adalar[0][0]
    son_i = len(adalar) - 1
    sonraki_bas = None
    for k in range(1, len(adalar)):
        onceki_son = adalar[k - 1][1]
        bosluk = (adalar[k][0] - onceki_son) / sr
        rel, z = ozellik(*adalar[k])
        ugultu = z < 0.02 and rel < -10
        if (bosluk >= 0.25 or ugultu) and (onceki_son - bas) / sr >= 0.75 * beklenen:
            son_i = k - 1
            sonraki_bas = adalar[k][0]
            break
    son = adalar[son_i][1]

    # sondaki uğultu kuyruğu (aynı adanın içinde kalmış olabilir)
    parca = ses[bas:son]
    r2 = librosa.feature.rms(y=parca, frame_length=1024, hop_length=hop)[0]
    rel2 = 20 * np.log10(r2 + 1e-9) - ref
    z2 = librosa.feature.zero_crossing_rate(parca, frame_length=1024, hop_length=hop)[0]
    m2 = librosa.feature.spectral_centroid(y=parca, sr=sr, n_fft=1024, hop_length=hop)[0]
    ug = ((z2 < 0.015) & (m2 < 700)) | (rel2 < -25)
    ug = np.convolve(np.pad(ug.astype(float), 2, mode="edge"), np.ones(5) / 5, mode="valid") >= 0.6
    if len(ug) > 4:
        ug[-3:] = ug[-3:] | (rel2[-3:] < -25) | ug[-4]
    n = len(rel2)
    k = n
    while k > 0 and ug[k - 1]:
        k -= 1
    ugultu_kuyrugu = (n - k) * hop / sr >= 0.3 and rel2[k:n].mean() < -10 and k * hop / sr >= 0.75 * beklenen
    if ugultu_kuyrugu:
        son = bas + (k + 4) * hop
        pay = 0.0
    else:
        # doğal sönüm payı: 200 ms, ama bir sonraki artığa değmeden
        pay = 0.20
        if sonraki_bas is not None:
            pay = min(pay, max(0.0, (sonraki_bas - son) / sr - 0.05))
    son = min(len(ses), son + int(pay * sr))

    temiz = ses[max(0, bas - int(0.03 * sr)): son].astype(np.float32).copy()
    fi, fo = int(0.010 * sr), int(0.120 * sr)
    if temiz.size > fi + fo:
        temiz[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
        # kosinüs eğrisiyle yumuşak sönüm (doğrusal fade'den daha doğal)
        temiz[-fo:] *= (0.5 * (1 + np.cos(np.linspace(0, np.pi, fo)))).astype(np.float32)
    return temiz, (orijinal - len(temiz)) / sr


# ================================================================ oda sesi

def oda_sesi_uret(uzunluk: int, sr: int, kaynak: np.ndarray | None = None) -> np.ndarray:
    """Kaydedilmiş oda sesi varsa ondan, yoksa yumuşak pembe gürültüden taban ses üretir."""
    if kaynak is not None and kaynak.size > sr // 2:
        tekrar = int(np.ceil(uzunluk / kaynak.size)) + 1
        uzun = np.tile(kaynak, tekrar)
        bas = random.Random(uzunluk).randint(0, kaynak.size - 1)
        return uzun[bas: bas + uzunluk].astype(np.float32)
    beyaz = np.random.default_rng(uzunluk).standard_normal(uzunluk + 4096)
    spektrum = np.fft.rfft(beyaz)
    f = np.fft.rfftfreq(beyaz.size, 1 / sr)
    f[0] = f[1]
    spektrum = spektrum / np.sqrt(f)                 # pembe gürültü
    spektrum[f > 6000] *= np.exp(-(f[f > 6000] - 6000) / 2000)  # tiz uçları yumuşat
    pembe = np.fft.irfft(spektrum)[:uzunluk]
    return (pembe / (np.std(pembe) + 1e-9)).astype(np.float32)


def birlestir(parca_sesleri: list[np.ndarray], aralar: list[float], sr: int,
              ayar: Ayarlar, oda_kaynak: np.ndarray | None = None):
    """Parçaları duraklamalarla birleştirir. Döndürür: (ses, [(başlangıç, bitiş), ...])"""
    zaman = []
    parcalar = []
    t = 0
    for i, s in enumerate(parca_sesleri):
        zaman.append((t / sr, (t + len(s)) / sr))
        parcalar.append(s)
        t += len(s)
        if i < len(parca_sesleri) - 1:
            n = int(sr * aralar[i])
            parcalar.append(np.zeros(n, dtype=np.float32))
            t += n
    son = int(sr * ayar.son_bosluk)
    parcalar.append(np.zeros(son, dtype=np.float32))
    ses = np.concatenate(parcalar) if parcalar else np.zeros(1, dtype=np.float32)

    if ayar.oda_sesi and ses.size:
        konusma = np.concatenate(parca_sesleri) if parca_sesleri else ses
        konusma_rms = np.sqrt(np.mean(konusma[np.abs(konusma) > 1e-4] ** 2) + 1e-12)
        hedef = konusma_rms * (10 ** (ayar.oda_sesi_db / 20))
        oda = oda_sesi_uret(ses.size, sr, oda_kaynak)
        oda = oda / (np.sqrt(np.mean(oda ** 2)) + 1e-12) * hedef
        fade = min(int(0.3 * sr), ses.size // 4)  # oda sesi başta/sonda yumuşakça girsin, çıksın
        if fade > 0:
            oda[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
            oda[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        ses = ses + oda
    return ses.astype(np.float32), zaman


# ================================================================ altyazı

def _srt_zaman(sn: float) -> str:
    ms = int(round(sn * 1000))
    s, ms = divmod(ms, 1000)
    d, s = divmod(s, 60)
    sa, d = divmod(d, 60)
    return f"{sa:02d}:{d:02d}:{s:02d},{ms:03d}"


def srt_olustur(parcalar: list[dict], zaman: list[tuple], hiz: float, kelime_sayisi: int = 5) -> str:
    """Her parçayı Reels'e uygun kısa altyazılara böler; süreyi harf sayısına göre paylaştırır."""
    satirlar = []
    no = 1
    for p, (bas, son) in zip(parcalar, zaman):
        bas, son = bas / hiz, son / hiz
        kelimeler = p["metin"].split()
        gruplar = [" ".join(kelimeler[i:i + kelime_sayisi]) for i in range(0, len(kelimeler), kelime_sayisi)]
        toplam = sum(len(g) for g in gruplar) or 1
        t = bas
        for g in gruplar:
            sure = (son - bas) * len(g) / toplam
            satirlar.append(f"{no}\n{_srt_zaman(t)} --> {_srt_zaman(t + sure)}\n{g}\n")
            no += 1
            t += sure
    return "\n".join(satirlar)


# ================================================================ model

class Motor:
    """Modeli bir kez yükler, uygulama açık kaldıkça bellekte tutar."""

    def __init__(self, sahte: bool = False):
        self.model = None
        self.cihaz = None
        self.sr = 24000
        self.sahte = sahte

    def yukle(self, cpu_zorla: bool = False) -> str:
        if self.sahte:
            self.cihaz = "sahte (test)"
            return "Test modu: gerçek model yüklenmedi."
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        if not cpu_zorla and torch.cuda.is_available():
            try:
                self.model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
                self.cihaz = "cuda"
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        if self.model is None:
            self.model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
            self.cihaz = "cpu"
        self.sr = self.model.sr
        ad = torch.cuda.get_device_name(0) if self.cihaz == "cuda" else "işlemci"
        return f"Model hazır: {ad} ({self.cihaz})"

    def uret(self, metin: str, referans: str | None, heyecan: float, cfg: float,
             sicaklik: float, tohum: int | None = None) -> np.ndarray:
        if self.sahte:
            return _sahte_ses(metin, self.sr, tohum)
        import torch
        from chatterbox.mtl_tts import punc_norm
        token = self.model.tokenizer.text_to_tokens(punc_norm(metin), language_id="tr").shape[-1] + 2
        if token <= 5:  # Chatterbox burada IndexError ile çöküyor; anlaşılır hata ver
            raise ValueError(f"Parça çok kısa ({metin!r}, {token} token): model çöker. "
                             "Bu cümleyi yanındaki cümleyle birleştir.")
        if tohum is not None:
            torch.manual_seed(tohum)
        with torch.inference_mode():
            try:
                wav = self.model.generate(metin, language_id="tr", audio_prompt_path=referans,
                                          exaggeration=heyecan, cfg_weight=cfg, temperature=sicaklik)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self.model = None
                self.yukle(cpu_zorla=True)
                wav = self.model.generate(metin, language_id="tr", audio_prompt_path=referans,
                                          exaggeration=heyecan, cfg_weight=cfg, temperature=sicaklik)
        if self.cihaz == "cuda":
            torch.cuda.empty_cache()
        return wav.squeeze().cpu().numpy().astype(np.float32)


def _sahte_ses(metin: str, sr: int, tohum) -> np.ndarray:
    """Arayüzü modelsiz test etmek için konuşmaya benzeyen sinyal + sonda artık."""
    rng = np.random.default_rng(tohum if tohum is not None else len(metin))
    sure = max(0.8, len(metin) / 15)
    t = np.arange(int(sure * sr)) / sr
    ses = 0.15 * np.sin(2 * np.pi * (140 + 30 * np.sin(2 * np.pi * 0.7 * t)) * t)
    ses *= (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t)) ** 2
    artik = 0.05 * rng.standard_normal(int(0.4 * sr))
    return np.concatenate([np.zeros(int(0.1 * sr)), ses, np.zeros(int(0.4 * sr)), artik]).astype(np.float32)
