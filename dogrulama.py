"""
Whisper ile doğrulama: üretilen sesi yazıya çevirip hedef metinle karşılaştırır (anlaşılırlık ölçümü).

Ek paket gerekmez: Chatterbox'la gelen transformers 5.2'deki Whisper kullanılır (yeni DLL yok, Akıllı Uygulama
Denetimi riski yok). Model ilk kullanımda Hugging Face'ten iner (whisper-small ~1 GB).

    from dogrulama import Whisper, hata_oranlari
    w = Whisper(cihaz="cpu")              # "cuda" da olur ama Chatterbox'la 4 GB VRAM'i paylaşır
    tahmin = w.yaziya_cevir(ses, 24000)
    cer, wer = hata_oranlari("Bu saldırı tespit edilemez.", tahmin)
"""

import re
import time
import unicodedata

import numpy as np

import ses_motoru  # noqa: F401  (sklearn taklidi; librosa'dan önce yüklenmeli)
import librosa

VARSAYILAN_MODEL = "openai/whisper-small"


def normallestir(metin: str) -> str:
    """Karşılaştırma için: Türkçe küçük harf (I→ı, İ→i), noktalama yok, tek boşluk."""
    metin = unicodedata.normalize("NFC", metin).replace("I", "ı").replace("İ", "i").lower()
    metin = re.sub(r"[^\w\s]|_", " ", metin)
    return " ".join(metin.split())


def _uzaklik(a, b) -> int:
    """Levenshtein uzaklığı (harf dizisi ya da kelime listesi)."""
    onceki = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        simdiki = [i]
        for j, y in enumerate(b, 1):
            simdiki.append(min(onceki[j] + 1, simdiki[j - 1] + 1, onceki[j - 1] + (x != y)))
        onceki = simdiki
    return onceki[-1]


def hata_oranlari(hedef: str, tahmin: str) -> tuple[float, float]:
    """(CER, WER): harf ve kelime hata oranı, 0 = birebir aynı. Normalleştirilmiş metin üzerinde."""
    h, t = normallestir(hedef), normallestir(tahmin)
    cer = _uzaklik(h, t) / max(1, len(h))
    wer = _uzaklik(h.split(), t.split()) / max(1, len(h.split()))
    return cer, wer


class Whisper:
    def __init__(self, model: str = VARSAYILAN_MODEL, cihaz: str = "cpu"):
        import torch
        import transformers
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        transformers.logging.set_verbosity_error()  # generate() uyarı kalabalığını sustur
        bas = time.time()
        self.cihaz = cihaz
        self.dtype = torch.float16 if cihaz == "cuda" else torch.float32
        self.islemci = WhisperProcessor.from_pretrained(model)
        self.model = WhisperForConditionalGeneration.from_pretrained(model, dtype=self.dtype).to(cihaz).eval()
        self.yukleme_sn = time.time() - bas

    def yaziya_cevir(self, ses: np.ndarray, sr: int) -> str:
        import torch
        ses = np.asarray(ses, dtype=np.float32)
        if ses.ndim > 1:
            ses = ses.mean(axis=1)
        if sr != 16000:
            ses = librosa.resample(ses, orig_sr=sr, target_sr=16000)
        girdi = self.islemci(ses, sampling_rate=16000, return_tensors="pt").input_features
        girdi = girdi.to(self.cihaz, self.dtype)
        # Konuşma olmayan seste Whisper uydurup ("Hımmmm…") yüzlerce token üretebiliyor; süreye göre sınırla.
        sinir = min(440, int(len(ses) / 16000 * 12) + 16)
        with torch.inference_mode():
            ids = self.model.generate(girdi, language="tr", task="transcribe", max_new_tokens=sinir)
        return self.islemci.batch_decode(ids, skip_special_tokens=True)[0].strip()
