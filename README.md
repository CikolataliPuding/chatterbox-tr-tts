# chatterbox-tr-tts

Kendi sesinle Türkçe seslendirme üreten yerel bir stüdyo. [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox)
ile ses klonlar, Gradio arayüzüyle çalışır, Whisper ile ürettiği sesi kontrol eder.
Instagram Reels gibi kısa videolar (yazılım, siber güvenlik, güncel olaylar) için tasarlandı; her şey kendi bilgisayarında çalışır.

*A local Turkish voice-cloning and narration studio built on Chatterbox Multilingual, with a Gradio UI and Whisper-based quality checks.*

## Özellikler

- **Ses klonlama:** 10–15 saniyelik bir referans kaydından senin sesinle konuşur.
- **Metin işleme:** cümlelere bölme, `[0.5]` ile elle duraklama, paragraf araları, noktalamaya göre doğal duraklamalar.
- **Telaffuz sözlüğü:** `telaffuz.txt` ile İngilizce terimler ve kısaltmalar (`hack = hek`, `VPN = vi pi en`).
- **Sayıları Türkçe yazıya çevirme:** `2006'da` → "iki bin altıda", `%40` → "yüzde kırk", `1. adım` → "birinci adım".
- **Artık temizleme:** modelin cümle sonunda ürettiği uğultu ve mırıltıyı keser, doğal sönümü korur.
- **Doğal birleştirme:** duraklamalar dijital sessizlik yerine oda sesiyle dolar; iki geçişli loudnorm (-14 LUFS, Reels'e uygun).
- **Whisper doğrulaması:** her parça yazıya çevrilip metinle karşılaştırılır; yanlış okunan parçalar ⚠️ ile işaretlenir.
- **Tek parça düzeltme:** beğenmediğin cümleyi tüm metni baştan üretmeden yeniden üret.
- **SRT altyazı:** CapCut'a doğrudan atılabilecek altyazı dosyası.
- **Sabit tohum:** aynı ayarlarla birebir aynı sesi tekrar üretme (A/B testleri için).

## Gereksinimler

- Windows (Linux/macOS'ta da çalışması beklenir ama denenmedi)
- Python **3.11** (torch 2.6 daha yeni Python sürümlerini desteklemiyor)
- NVIDIA ekran kartı önerilir (4 GB VRAM yeterli); yoksa işlemcide çalışır, çok daha yavaş
- [ffmpeg](https://ffmpeg.org/) (PATH'te olmalı)

## Kurulum

```powershell
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install chatterbox-tts==0.1.7
```

Chatterbox kendi bağımlılıklarını (Gradio, librosa, transformers, numpy<2) birlikte kurar. Sürümler bilerek sabitlendi;
güncellemek uyumsuzluk çıkarabilir. Model dosyaları ve Whisper (whisper-small, ~1 GB) ilk kullanımda Hugging Face'ten iner.

Sonra proje klasörüne `referans.m4a` adıyla kendi ses kaydını koy (aşağıdaki ipuçlarına bak).

## Kullanım

`baslat.bat` dosyasına çift tıkla ya da:

```powershell
python arayuz.py
```

Tarayıcıda `http://127.0.0.1:7860` açılır. Metni yaz, **Parçaları önizle** ile bölünmeyi ve okunuşları gör,
**Seslendir**'e bas. Her üretim `cikti\TARİH_SAAT\` klasörüne kaydedilir (`seslendirme.wav` + `altyazi.srt`).

| Seçenek | Açıklama |
|---|---|
| `--cpu` | Ekran kartını kullanma |
| `--port 7860` | Farklı port |
| `--sahte-model` | Modeli yüklemeden arayüzü dene (geliştirme için) |
| `--tarayici-acma` | Tarayıcıyı otomatik açma |

Ayrıntılı kullanım kılavuzu: [BENIOKU.md](BENIOKU.md)

### Metin işaretleri

```text
Bilgisayarın şu an gerçekten donanımda mı çalışıyor? [0.6] Yoksa bir simülasyonun içinde mi?

2006 yılında Joanna Rutkowska, Blue Pill adında bir saldırı tanıttı.
```

- `[0.6]` → o noktada 0,6 sn duraklama
- boş satır → paragraf arası
- `!` → perdeyi yükseltir; daha canlı okunmasını istediğin cümlelerde kullan
- `**vurgu**` ve BÜYÜK HARF vurgu yapmaz (denendi, bkz. deneyler)

### İyi bir referans kaydı için

Model tınıyı kaydın ilk 10 saniyesinden, konuşma tarzını ilk 6 saniyesinden öğreniyor:

- 10–15 sn, **ilk saniyeden konuşmaya başla** (baştaki sessizlik bu süreyi boşa harcar)
- Seslendirmeyi nasıl istiyorsan öyle konuş: anlatır gibi, okur gibi değil
- Sessiz oda; mikrofonun/telefonun gürültü engelleme ve kapılama (noise gate) özelliklerini kapat
- İstersen 5 sn boş oda sesi kaydet ve arayüzdeki "Oda sesi kaydı" alanına yükle

## Deneyler

Kararların çoğu ölçümle verildi. Tüm sonuçlar ve tablolar: [NOTLAR.md](NOTLAR.md). Özet:

| Deney | Bulgu |
|---|---|
| Noktalama (`.` `?` `!` `,` `…` `—`) | Etkisi küçük; duraklama farkları 40–80 ms. En tutarlı etki `!` (perde +12 Hz, 5/5 tohum) |
| `**vurgu**` (bölme + yüksek heyecan) | Bölme artığı ~7 kat artırıyor, yüksek heyecan ölçülebilir vurgu üretmiyor → özellik kaldırıldı |
| Sayılar | Rakamla yazılan yıl 0/5 doğru okundu, yazıyla 5/5 → sayılar otomatik yazıya çevriliyor |
| Çok kısa parçalar | Chatterbox ≤ 5 token'lık metinde her seferinde çöküyor → kısa cümleler komşusuyla birleştiriliyor |
| Whisper CPU / GPU | Aynı sonuç; GPU ~11× hızlı ama 4 GB VRAM'de Chatterbox'la sıkışık, varsayılan CPU |

Deney betikleri (`deney_*.py`) çok tohumlu, ablasyon tarzı çalışır; her koşul için ortalama ± sapma ve
"kaç tohumda aynı yönde" tutarlılığını raporlar. `--sahte` ile modelsiz denenebilir.

## Proje yapısı

| Dosya | İçerik |
|---|---|
| `ses_motoru.py` | Tüm mantık: metin ayrıştırma, telaffuz, sayılar, temizleme, birleştirme, loudnorm, SRT, model |
| `arayuz.py` | Gradio arayüzü ve Whisper kontrolü |
| `dogrulama.py` | Whisper ile yazıya çevirme ve Türkçe harf/kelime hata oranı (CER/WER) |
| `telaffuz.txt` | Telaffuz sözlüğü (`yazılış = okunuş`) |
| `deney_noktalama.py`, `deney_vurgu.py`, `deney_whisper.py` | Ablasyon deneyleri |
| `ab_testi.txt`, `metin.txt` | Deney ve örnek metinleri |
| `chatterbox_yerel.py` | Eski komut satırı sürümü (kaldırılacak) |

## Bilinen sınırlar

- Çok kısa cümleler (~15 harfin altı) kararsız; model bazen sonunu uzatıyor ya da yanlış okuyor.
- İngilizce özel isimler (ör. "Blue Pill") bazen bozuk okunuyor; Whisper uyarısı bunları yakalar, yeniden üretim çoğu zaman düzeltir.
- Windows'ta **Akıllı Uygulama Denetimi** açıksa scikit-learn'ün bir DLL'i engellenebiliyor; `ses_motoru.py` başındaki küçük bir
  geçici çözüm bunu atlatıyor (librosa o modülü sadece dolaylı yüklüyor).

## Sorumlu kullanım

Bu araç **kendi sesini** klonlamak için yapıldı. Başkasının sesini izni olmadan klonlama ve kimseyi taklit etmek için kullanma.
Chatterbox her çıktıya duyulmayan bir filigran (Resemble AI Perth) ekler.

## Lisans

[MIT](LICENSE). Kullanılan modellerin ve kütüphanelerin kendi lisansları geçerlidir (Chatterbox ve Whisper da MIT lisanslıdır).

## Teşekkür

- [Chatterbox](https://github.com/resemble-ai/chatterbox) — Resemble AI
- [Whisper](https://github.com/openai/whisper) — OpenAI (Hugging Face transformers üzerinden)
- [Gradio](https://www.gradio.app/)
