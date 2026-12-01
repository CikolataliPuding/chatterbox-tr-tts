# Deney notları

Seslendirme kalitesiyle ilgili denemelerden çıkan bulgular. Kurallar ve ortam bilgisi `CLAUDE.md`'de.

## Model davranışı

- Model cümle bitince sık sık devam ediyor: uğultu, mırıltı, hışırtı patlaması. `parcayi_temizle` bunu metin uzunluğundan
  beklenen süreye göre kesiyor (~17 karakter/sn), sonra 200 ms doğal sönüm + 120 ms kosinüs fade bırakıyor. Gerçek kayıtlarla test edildi.
- Yüksek `exaggeration` (0.8) artıkları ve kırpılmayı (clipping) belirgin artırıyor. `**vurgu**` özelliği bu yüzden sorunlu.
- **BÜYÜK HARF vurgusu Türkçede çalışmıyor** (kullanıcı test etti).

## Ses işleme

- Tek geçişli loudnorm ve afftdn duraklamalarda "robotik" sesler yarattı; bu yüzden doğrusal iki geçişli loudnorm kullanılıyor ve gürültü azaltma yok.
- Duraklamalar dijital sıfır yerine oda sesiyle dolduruluyor (kayıt yoksa yumuşatılmış pembe gürültü).
- Bölücü arkasından boşluk gelen her `.!?…` işaretinde böler; cümle içi `...` de bölünür
  (`Sanırım bu... işe yaramayacak.` → `Sanırım bu...` + `işe yaramayacak.`, araya ~0.4 sn oda sesi girer).

## Referans kaydı

- Mevcut `referans.m4a` Razer Barracuda X mikrofonuyla yapıldı: 100 Hz–10 kHz bant ve agresif kapılama (kelime arası -90 dB).
  Klon bu "kesik kelime sonu" davranışını kopyalıyor.
- Telefonla yeni referans + 5 sn oda sesi kaydedilecek. **Oda sesi kaydı henüz yok**; şimdilik yapay pembe gürültü kullanılıyor.

## Noktalama A/B testi (planlandı, yapılmadı)

- Amaç: noktalamanın tonlamaya etkisi var mı? Sonuca göre `**vurgu**` kaldırılacak.
- Yöntem: aynı ayarlar, **sabit tohum 42**, cümleler `ab_testi.txt`'de (her çift aynı cümlenin farklı noktalamalı hali):
  - `.` / `?` / `!` — "Bu saldırı tespit edilemez"
  - düz / `...` — "Sanırım bu işe yaramayacak"
  - düz / `—` — "Kazanan isim Blue Pill"
  - virgülsüz / virgüllü — "Önce yetki alıyor sonra gizleniyor"
  - `.` / `?!` — "Ne yaptın"
- Nasıl: Ayarlar → "Sabit tohum" kutusunu işaretle, tohum 42. Tüm parçalar aynı tohumla üretilir;
  aynı ayar + aynı tohum = birebir aynı ses (sahte modelle doğrulandı). Günlükte "Tohum: sabit 42" yazar.
- Dikkat: `...` çifti adil değil. Bölücü `Sanırım bu...`'yu ayrı parça yapıyor, yani o duraklamayı model değil
  araya giren oda sesi üretiyor. Bölücü düzelmeden bu çiftin sonucu noktalamanın etkisini ölçmez.

## Sonuçlar (2026-11-24, `deney_noktalama.py`, GPU, tohum 42–46, varsayılan ayarlar)

Tam rapor: `cikti/ab_noktalama_20261124_102231/rapor.md` (+ `olcumler.csv`, dinlemek için wav'lar).
Cümleler bölücüden geçmeden tek parça üretildi. n = 5 tohum; "5/5" = fark her tohumda aynı yönde.

| Değişiklik | Duraklama | Perde | Diğer |
|---|---|---|---|
| `.` → `?` (+ "mi") | fark yok | ortalama +6 Hz (3/5); **sonda yükselme yok** (−0,3 st) | hız +0,8 harf/sn (5/5) |
| `.` → `!` | fark yok | **+12 Hz (5/5)** | **artık 2,42 → 0,60 sn (5/5)**: daha temiz bitiş |
| düz → `...` | **+38 ms** (4/5) | −5 Hz | süre +0,13 sn |
| düz → `—` | +83 ms (3/5) | +12 Hz (4/5) | sonda düzenli düşüş (5/5) |
| virgülsüz → `,` | +38 ms (4/5) | **+10 Hz (5/5)** | |
| `.` → `?!` ("Ne yaptın") | +258 ms ama ±1,3 sn sapma | +21 Hz (4/5) | çok kısa cümle, sonuç güvenilmez |

Çıkarımlar:
- Noktalamanın etkisi **küçük**. Duraklama farkları 40–80 ms; kulakla zor fark edilir. Belirgin duraklama için `[0.x]` işareti gerekli.
- `?` soru tonlaması üretmiyor (Türkçe "mi" sorusu zaten düşerek bitebilir; yine de modelin `?`'ye tepkisi yok).
- `!` en tutarlı etki: perde yükseliyor ve model cümle sonunda daha az artık üretiyor.
- `...` modelde neredeyse duraklama yaratmıyor (+38 ms). Uygulamadaki bölücü `bu... işe`'yi bölüp araya ~0,4 sn oda sesi koyuyor;
  yani duyulan duraklamayı aslında bölücü sağlıyor. Bölücüyü "düzeltmek" bu duraklamayı kaldırır.
- Çok kısa cümleler (< ~15 harf) kararsız: "Ne yaptın." için süre 1,8 ± 1,1 sn, ortalama 3 sn artık kesildi.
- 56 üretimin hepsinde Chatterbox "forcing EOS, long_tail" uyarısı verdi: model her cümlede sonu uzatmaya çalışıyor (bkz. `parcayi_temizle`).
- GPU'da aynı tohum: uzunluk aynı, örnek farkı en fazla 0,017 (CUDA çekirdekleri birebir deterministik değil). A/B için yeterli.
- `**vurgu**` bu deneyde ölçülmedi (ayrı deney aşağıda).

## Vurgu ablasyonu (2026-11-24, `deney_vurgu.py --arayuz`, tohum 42–46)

Tam rapor: `cikti/ab_vurgu_20261124_123155/rapor.md`. `**ifade**` iki şey yapıyor: ifadeyi ayrı parçaya bölüyor ve
o parçayı yüksek heyecanla üretiyor. Koşullar bu ikisini ayırdı (yok / sadece bölme / bölme+0.65 / bölme+0.80 / bölmeden tüm cümle 0.65).

**Cümle ortası** (`Bu saldırı **hiçbir antivirüs tarafından** tespit edilemiyor.` → 3 parça):

| Etki | Kesilen artık | Süre | İç duraklama | Perde aralığı |
|---|---|---|---|---|
| Bölme (0.5) | **1,3 → 8,9 sn (5/5)** | +1,77 sn (5/5) | +149 ms (5/5) | +3,4 st (4/5) |
| Bölme + 0.65 (uygulama) | 10,1 sn (5/5) | +1,75 sn | +147 ms | +3,2 st |
| Tüm cümle 0.65, bölmesiz | fark yok | fark yok | fark yok | +2,0 st (4/5) |

Vurgulu parçada heyecan 0.5 → 0.65 (bölme sabit): perde −5 Hz (4/5), aralık −0,5 st, seviye −0,4 dB → **vurgu yönünde ölçülebilir değişim yok**;
tepe +1,3 dB (5/5, kırpılmaya yaklaşıyor), artık +1,2 sn (5/5). 0.80, 0.65'ten daha "vurgulu" değil.

**Bütün cümle vurgulu** (zaten ayrı cümle; bölme bir şey değiştirmiyor): heyecan artınca perde aralığı azaldı (0.80'de −1,9 st, 4/5), tepe +0,8 dB.

**Kısa ifade + noktalama** (`Kazanan isim **Blue Pill**.`): kapanan `**`'tan sonraki `.` tek başına parça oluyor ve
model **15/15 denemede çöktü** (IndexError, Chatterbox `alignment_stream_analyzer`). Arayüzde tüm seslendirme yarıda kalır.
Neden (kaynaktan doğrulandı): `alignment_stream_analyzer.py:142` `A[..., :-5]` dilimi metin ≤ 5 token olunca boş kalıyor.
Token = metin + baş/son. `.` → 4, `Ne.` → 5 (ikisi de her tohumda çöküyor, 1/7/99 denendi); `Evet.` → 6 ve üstü sorunsuz.
Yani çökme **deterministik, tohumdan bağımsız**: ~2 harften kısa her parça çöker.

Çıkarımlar:
- Asıl zararı **bölme** veriyor: kısa cümle parçaları (`Bu saldırı`) modelin uzun süre saçmalamasına yol açıyor
  (parça başına saniyelerce artık); temizlik çoğunu kesse de süre ve dikiş duraklamaları artıyor.
  Not: Chatterbox `punc_norm` noktalaması olmayan metnin sonuna kendisi `.` ekliyor; model `Bu saldırı.` görüyor.
  Yani sorun eksik noktalama değil, parçanın kısalığı (noktalama deneyindeki "kısa cümle kararsız" bulgusuyla tutarlı).
- **Heyecan artışı vurgu üretmiyor**: perde ve seviye yükselmiyor, sadece tepe ve artık artıyor.
- Karar (2026-11-24): `**vurgu**` kaldırıldı; `metni_coz` yıldızları silip metni düz okuyor. Vurgu yerine `!` (perde +12 Hz, 5/5).
- Doğrulama: `kisa/yok` koşulu (1,62 ± 0,16 sn) noktalama deneyindeki aynı cümleyle birebir aynı çıktı; arayüz üzerinden ölçüm tutarlı.
- Arayüzde aynı tohum + aynı parça birebir aynı sesi verdi (`tam` cümlesinde yok = bolme, tüm metrikler eşit).

## Whisper ölçümü (2026-11-24, `deney_whisper.py`, whisper-small, 115 klip / 424 sn)

Tam rapor: `cikti/whisper_olcum_20261124_173635/rapor.md`. Yeni paket yok (transformers 5.2), model 927 MB.

**İşlemci mi ekran kartı mı** (Chatterbox arayüzü GPU'da açıkken):

| Cihaz | Klip başına medyan | RTF | Bellek |
|---|---|---|---|
| CPU (RAM) | 2,33 sn | 0,65 | GPU'ya dokunmaz |
| CUDA | 0,20 sn (~11× hızlı) | 0,06 | +548 MiB → toplam 3840 / 4096 MiB |

- İki cihaz 115/115 klipte birebir aynı metni yazdı; sonuç cihazdan bağımsız.
- GPU'da Chatterbox + Whisper sığdı ama ~250 MB pay kaldı; uzun metinde paylaşılan belleğe (RAM'e) taşma riski var.
  Taşma olursa Chatterbox ~5× yavaşlıyor (vurgu deneyinde görüldü: 30 → 6 it/s).
- Whisper konuşma olmayan seste uyduruyor (sahte sinüs sinyalinde "Hımmmm…", "Altyazı M.K."); `max_new_tokens` süreye göre sınırlandı.

**Anlaşılırlık** (CER = harf hata oranı): ortalama 0,065.
- `.` `?` `!` cümleleri: 15/15 hatasız. Noktalama anlaşılırlığı bozmuyor.
- En çok hata **"Blue Pill"**: "Biyopil", "Glüpe", "Simbliopil", "LOPIL" (10 klipte CER 0,18–0,32). `telaffuz.txt`'de kuralı yok;
  model İngilizce ismi bozuk okuyor ya da Whisper tanımıyor. Telaffuz kuralı + Whisper ile tekrar ölçmek iyi bir sonraki deney.
- Kısa cümle "Ne yaptın" hâlâ zayıf (CER 0,07–0,16; bir klipte "Neye option?").
- "Bilgisayarın" bazı tohumlarda "Bilgi seyirin" duyuldu (t43): tohum seçimiyle düzelebilecek türden hata → "en iyi çekim" fikri anlamlı.
- Vurgu koşulları arasında anlaşılırlık farkı küçük (0,03–0,07); vurgu kararını değiştirmiyor.

**Arayüzde ilk gerçek kullanım** (örnek metin, 5 parça, Whisper işlemcide): 4/5 ✓, toplam 94 sn (Whisper yüklemesi dahil).
İşaretlenen parça: `2006 yılında Joanna Rutkowska, Blue Pill…` → "2000'ol, yanında Joanne Röltkowska, Blue Pin" (%17);
yeniden üretimde "Ebinin 6 yılında Joan Narutkowska Blue Pean" (%18). Tohum değişince düzelmiyor: **rakamlar ve İngilizce isim
sistematik bozuk okunuyor**. Çözüm yeniden üretim değil, metin: sayıları yazıya çevirmek + "Blue Pill" telaffuz kuralı.

## Sayılar ve telaffuz (2026-11-25, doğrudan model, tohum 42–46, Whisper CPU)

Klasör: `cikti/ab_telaffuz_20261125_185505` (wav + olcumler.csv). Metin modele çevirisiz verildi.
"Doğru" = Whisper o kelimeyi yazdı (normalleştirilmiş metinde geçiyor).

| Varyant | CER ort | yıl | Blue Pill | Rutkowska |
|---|---|---|---|---|
| A: `2006 … Blue Pill` (rakamla) | 0,208 | **0/5** | 1/5 | 3/5 |
| B: `iki bin altı …` | 0,088 | **5/5** | 2/5 | 3/5 |
| C: B + `blu pil` | 0,082 | 5/5 | 3/5 | 3/5 |
| D: C + `Rutkovska` | 0,079 | 5/5 | 2/5 | **5/5** |

- **Sayıyı yazıya çevirmek en büyük kazanç**: yıl 0/5 → 5/5, hata oranı %21 → %9. Rakamla model "Gipimin altı",
  "2000 Okiğlinde", "Libin Unat" gibi okuyor. → `sayilari_yaziya` eklendi (okunuşta otomatik).
- `blu pil` okunuşu "Blue Pill"i düzeltmedi (C+D 5/10, B 2/5; n küçük, fark yok). Kalan hatalar ("Lupin", "U-Pin", "Muyupin")
  tohuma bağlı → Whisper uyarısı + yeniden üretim / ileride en iyi çekim. Kural eklenmedi.
- `Rutkovska` soyadı 3/5 → 5/5; zararsız olduğu için `telaffuz.txt`'ye eklendi (kanıt zayıf, n=5).
- Whisper'ın kendisi de birleşik yazabiliyor ("Blue Pilad'ın da", "Bluepill"); kelime kontrolü bu yüzden katı.
