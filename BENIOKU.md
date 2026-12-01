# esuc0des ses stüdyosu

Reels videoları için kendi sesinle Türkçe seslendirme üreten yerel araç (Chatterbox Multilingual + Gradio).

## Açma
`baslat.bat` dosyasına çift tıkla. Model yüklenince tarayıcıda arayüz açılır.
Kapatmak için siyah pencereyi kapat.

Kurulum hazır: `venv\` klasörü (Python 3.11) ve `referans.m4a` bu klasörde durmalı.
`baslat.bat` dosyasını başka klasöre taşıma.

## Kullanım
1. Metni yaz. İşaretler:
   - `[0.5]` → 0.5 sn duraklama
   - boş satır → paragraf arası (uzun duraklama)
   - Örnek: `metin.txt`
2. "Parçaları önizle" ile metnin nasıl bölüneceğini, okunuşları ve duraklamaları gör.
3. İstersen 5 sn'lik sessiz oda kaydını "Oda sesi kaydı" alanına yükle; duraklamalar onunla dolar.
   Yüklemezsen yapay bir arka plan sesi kullanılır.
4. "Seslendir"e bas. Her üretim `cikti\TARIH_SAAT` klasörüne ayrı kaydedilir.
5. Tablodaki "Whisper duydu" sütununa bak: ✓ = metin doğru okunmuş. ⚠️ olan parçayı dinle; bozuksa alttaki
   "Tek parçayı düzelt" bölümünden seçip yeniden üret. Yeniden üretince de bozuk çıkıyorsa sorun kelimede:
   telaffuz sözlüğüne kural ekle. (Sayıları elle yazıya çevirmene gerek yok: `2006`, `%40`, `3,5`, `1. adım`
   kendiliğinden "iki bin altı", "yüzde kırk"… okunur; okunuş sütununda görürsün.)
   (Kontrolü Ayarlar'dan kapatabilirsin; işlemcide parça başına ~2–3 sn ekler.)
6. `seslendirme.wav` ve `altyazi.srt` dosyalarını indirip CapCut'a at.

Telaffuz sözlüğünü "Telaffuz sözlüğü" sekmesinden düzenleyip kaydedebilirsin
(`yazılış = okunuş`; kısaltmaları BÜYÜK harfle yaz, sadece tam kelimeye uyar).

## Aynı sesi tekrar üretmek
Ayarlar → "Sabit tohum" kutusunu işaretle (varsayılan 42). Aynı metin ve ayarlarla her seferinde birebir aynı ses çıkar.
Noktalama denemesi için `ab_testi.txt` içeriğini yapıştırıp bu şekilde seslendir.

## Notlar
- Vurgu işareti yok. `**ifade**` artık vurgu yapmıyor; yıldızlar silinip düz okunur
  (denendi: sesi bozuyordu, bkz. `NOTLAR.md`). BÜYÜK HARF de vurgu yapmıyor.
  Daha canlı okunsun istediğin cümleyi `!` ile bitir; duraklama için `[0.5]` kullan.
- Çok kısa bir cümle (`Ne.`, tek başına `.` gibi, ~2 harf) modeli çökertir; onu yanındaki cümleyle birleştir.
- Ses kayıtları (`.m4a`, `.wav`) ve `cikti\` git'e eklenmez.
- Deney bulguları: `NOTLAR.md`.
