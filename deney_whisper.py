"""
Whisper ölçümü: önceki deney kayıtlarını yazıya çevirip anlaşılırlığı (CER/WER) ölçer ve
işlemci (CPU, RAM) ile ekran kartını (CUDA) hız ve sonuç bakımından karşılaştırır.

Çalıştırma:
    python deney_whisper.py                          # en son ab_noktalama_* ve ab_vurgu_* klasörleri, cpu + cuda
    python deney_whisper.py --cihazlar cpu
    python deney_whisper.py --model openai/whisper-medium

GPU ölçümü arayüz (Chatterbox) açıkken yapılırsa "Chatterbox ile birlikte" koşulunu ölçer; rapora yazılır.
Çıktı: cikti/whisper_olcum_TARIH/ (olcumler.csv, rapor.md)
"""

import argparse
import csv
import datetime as dt
import statistics as ist
import subprocess
import sys
import time
from pathlib import Path

import soundfile as sf

import ses_motoru as sm
from dogrulama import VARSAYILAN_MODEL, Whisper, hata_oranlari

KLASOR = Path(__file__).resolve().parent


def son_klasor(desen):
    adaylar = sorted((KLASOR / "cikti").glob(desen))
    return adaylar[-1] if adaylar else None


def klipleri_topla(noktalama: Path | None, vurgu: Path | None, kurallar):
    klipler = []
    if noktalama and (noktalama / "olcumler.csv").exists():
        with open(noktalama / "olcumler.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                klipler.append({"kaynak": "noktalama", "grup": r["deney"], "kosul": r["varyant"], "tohum": r["tohum"],
                                "dosya": noktalama / f"{r['deney']}_{r['varyant']}_t{r['tohum']}.wav",
                                "metin": r["metin"], "okunus": r["okunus"]})
    if vurgu and (vurgu / "olcumler.csv").exists():
        with open(vurgu / "olcumler.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("coken"):
                    continue
                metin = " ".join(r["parcalar"].split(" | "))
                klipler.append({"kaynak": "vurgu", "grup": r["cumle"], "kosul": r["kosul"], "tohum": r["tohum"],
                                "dosya": vurgu / f"{r['cumle']}_{r['kosul']}_t{r['tohum']}.wav",
                                "metin": metin, "okunus": sm.telaffuza_cevir(metin, kurallar)})
    return [k for k in klipler if k["dosya"].exists()]


def gpu_bellek():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip() + " MiB"
    except OSError:
        return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=VARSAYILAN_MODEL)
    ap.add_argument("--cihazlar", nargs="+", default=["cpu", "cuda"])
    ap.add_argument("--noktalama", type=Path, default=son_klasor("ab_noktalama_*"))
    ap.add_argument("--vurgu", type=Path, default=son_klasor("ab_vurgu_*"))
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

    kurallar = sm.telaffuz_yukle(KLASOR / "telaffuz.txt")
    klipler = klipleri_topla(a.noktalama, a.vurgu, kurallar)
    toplam_ses = 0.0
    for k in klipler:
        bilgi = sf.info(str(k["dosya"]))
        k["sure"] = bilgi.frames / bilgi.samplerate
        toplam_ses += k["sure"]
    print(f"{len(klipler)} klip, toplam {toplam_ses:.0f} sn ses")
    cikti = KLASOR / "cikti" / dt.datetime.now().strftime("whisper_olcum_%Y%m%d_%H%M%S")
    cikti.mkdir(parents=True)

    hiz = {}
    for cihaz in a.cihazlar:
        import torch
        if cihaz == "cuda" and not torch.cuda.is_available():
            print("CUDA yok, atlandı")
            continue
        once = gpu_bellek()
        w = Whisper(a.model, cihaz)
        sonra = gpu_bellek()
        if cihaz == "cuda":
            torch.cuda.reset_peak_memory_stats()
        w.yaziya_cevir(sf.read(str(klipler[0]["dosya"]), dtype="float32")[0], 24000)  # ısınma, ölçüme katılmaz
        sureler = []
        for i, k in enumerate(klipler, 1):
            ses, sr = sf.read(str(k["dosya"]), dtype="float32")
            t0 = time.time()
            tahmin = w.yaziya_cevir(ses, sr)
            gecen = time.time() - t0
            sureler.append(gecen)
            cer_m, wer_m = hata_oranlari(k["metin"], tahmin)
            cer_o, wer_o = hata_oranlari(k["okunus"], tahmin)
            # Whisper "Blue Pill"i yazılışıyla da okunuşuyla da yazabilir; hangisine yakınsa onu say
            cer, wer = (cer_m, wer_m) if cer_m <= cer_o else (cer_o, wer_o)
            k.update({f"tahmin_{cihaz}": tahmin, f"cer_{cihaz}": cer, f"wer_{cihaz}": wer, f"sn_{cihaz}": gecen})
            if i % 20 == 0 or i == len(klipler):
                print(f"[{cihaz}] {i}/{len(klipler)}  ort {ist.mean(sureler):.2f} sn/klip")
        hiz[cihaz] = {"yukleme": w.yukleme_sn, "ort": ist.mean(sureler), "medyan": ist.median(sureler),
                      "toplam": sum(sureler), "rtf": sum(sureler) / toplam_ses, "bellek_once": once, "bellek_sonra": sonra,
                      "tepe": (f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (Whisper)" if cihaz == "cuda" else "RAM")}
        del w
        if cihaz == "cuda":
            torch.cuda.empty_cache()

    alanlar = ["kaynak", "grup", "kosul", "tohum", "metin", "okunus", "sure"]
    for c in hiz:
        alanlar += [f"tahmin_{c}", f"cer_{c}", f"wer_{c}", f"sn_{c}"]
    with open(cikti / "olcumler.csv", "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.DictWriter(f, fieldnames=alanlar, extrasaction="ignore")
        w_.writeheader()
        w_.writerows(klipler)

    ana = "cpu" if "cpu" in hiz else next(iter(hiz))
    s = ["# Whisper ölçümü", "", f"- Tarih: {dt.datetime.now():%Y-%m-%d %H:%M}", f"- Model: {a.model}",
         f"- Klipler: {len(klipler)} ({toplam_ses:.0f} sn ses); kaynaklar: {a.noktalama.name if a.noktalama else '-'}, "
         f"{a.vurgu.name if a.vurgu else '-'}", "",
         "## Hız: işlemci (RAM) ve ekran kartı", "",
         "| Cihaz | Model yükleme (sn) | Klip başına ort. (sn) | Medyan (sn) | RTF (işlem/ses süresi) | GPU belleği önce → sonra | Tepe |",
         "|---|---|---|---|---|---|---|"]
    for c, h in hiz.items():
        s.append(f"| {c} | {h['yukleme']:.1f} | {h['ort']:.2f} | {h['medyan']:.2f} | {h['rtf']:.2f} | "
                 f"{h['bellek_once']} → {h['bellek_sonra']} | {h['tepe']} |")
    if "cpu" in hiz and "cuda" in hiz:
        ayni = sum(1 for k in klipler if k["tahmin_cpu"] == k["tahmin_cuda"])
        s += ["", f"İşlemci ve ekran kartı aynı metni yazdı: {ayni}/{len(klipler)} klip. "
              f"Ortalama CER: cpu {ist.mean(k['cer_cpu'] for k in klipler):.3f}, "
              f"cuda {ist.mean(k['cer_cuda'] for k in klipler):.3f}."]
    s += ["", f"## Anlaşılırlık ({ana} sonuçları)", "",
          "CER = harf hata oranı, WER = kelime hata oranı (0 = birebir doğru). Değerler tohumlar üzerinden ortalama; "
          "parantezde hatasız (CER = 0) klip sayısı.", ""]
    for kaynak in ["noktalama", "vurgu"]:
        grup = [k for k in klipler if k["kaynak"] == kaynak]
        if not grup:
            continue
        s += [f"### {kaynak.capitalize()} deneyi", "", "| Cümle | Koşul | CER | WER | hatasız |", "|---|---|---|---|---|"]
        anahtarlar = list(dict.fromkeys((k["grup"], k["kosul"]) for k in grup))
        for g, ko in anahtarlar:
            kk = [k for k in grup if k["grup"] == g and k["kosul"] == ko]
            s.append(f"| {g} | {ko} | {ist.mean(k[f'cer_{ana}'] for k in kk):.3f} | "
                     f"{ist.mean(k[f'wer_{ana}'] for k in kk):.3f} | {sum(k[f'cer_{ana}'] == 0 for k in kk)}/{len(kk)} |")
        s.append("")
    s += ["## En yüksek hatalı 15 klip (Whisper mı yanıldı, model mi? dinleyerek kontrol et)", "",
          "| Dosya | Hedef | Whisper | CER |", "|---|---|---|---|"]
    for k in sorted(klipler, key=lambda k: -k[f"cer_{ana}"])[:15]:
        s.append(f"| {k['dosya'].parent.name}/{k['dosya'].name} | {k['metin']} | {k[f'tahmin_{ana}']} | {k[f'cer_{ana}']:.3f} |")
    (cikti / "rapor.md").write_text("\n".join(s), encoding="utf-8")
    print("Rapor:", cikti / "rapor.md")


if __name__ == "__main__":
    main()
