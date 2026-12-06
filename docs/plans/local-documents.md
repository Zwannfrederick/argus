# ARGUS: Sade WebUI ve yerel belge planı

**Hedef:** ARGUS küçük GPU’larda büyük modelleri çalıştıran bir inference runtime olarak kalır. Gömülü WebUI bunun gösterilebilir yüzüdür: yerel dosya ekle, sor, cevabın kaynağını gör. İlk hedef RTX 3050 Ti 4 GB / 32 GB RAM üzerinde Qwen4-35B-A3B. Kısa yanıtlardaki yaklaşık 20 tok/sn MTP-kapalı gözlem başlangıç referansıdır; uzun belgede aynı hız iddia edilmez.

## Teslim sırası

1. **Sohbeti sağlamlaştır.** Mevcut `experiment/webui-stream-navigation` dalını bağımsız tut. Uzun akış, sohbet değiştirip dönme, iptal, son Markdown ve yeniden üretme için regresyon testi. Tarayıcıda ilk görünür yanıtı ve uzun akıştaki takılmayı doğrula. Kullanıcı bir şey denemeden varsayılanları değiştirme.
2. **Bir dosya düğmesi, üç biçim.** Önce metin katmanı olan **PDF** ile sayfa numaralı uçtan uca akış. Aynı kontrollü yerel çıkarım yoluna **XLSX** (sayfa/hücre aralığı) ve **DOCX** (başlık/paragraf/tablo) ekle. Dosyaya soru sormak için ilk sürümde modeller arası çalışan basit metin araması ve sınırlı alıntı bütçesi yeterli; tüm belgeyi her istekte prompta basma. XLSX formüllerini çalıştırma; varsa kayıtlı değer, yoksa açık uyarı. DOCX’te doğrulanamayan sayfa numarası uydurma. Kaynak etiketlerini modelin serbest metninden değil, seçilen parçaların gerçek konumlarından üret ve doğrula.
3. **Masaüstü A/B ve örnek demo.** Aynı model, ayarlar ve test girdileriyle mevcut sürüm / aday dal; MTP kapalı taban ayrı. Belgesiz ve gerçek uzun belgeli istemlerde ilk görünür token, p50/p95 toplam süre, decode tok/sn, tepe RAM/VRAM ve akışta uzun duraklamaları kaydet. Türkçe/İngilizce PDF, XLSX ve DOCX örneklerinde cevabı ve kaynağını birlikte puanla; cevapsız sorular için uydurmama testi yap. 4 GB sonuçları ölçülmeden hız veya uyumluluk iddiası yok. Kullanım demosu, aynı makinedeki daha küçük yerel modelle kıyaslanabilir olmalı.
4. **llama.cpp ayrı iş hattı.** `experiment/qwen4-mtp-upstream` üzerinden opt-in test: önce deterministik çıktı eşitliği ve iptal sonrası temiz durum; sonra kabul oranı, belge akışının gerçek süresi ve bellek. Rutin upstream takip sürer; performans değişikliği yalnız hedef donanımda ölçülebilir fayda gösterirse birleştirme adayı, MTP varsayılanı deney sonucundan önce değişmez.

## İlk sürümün sınırları

- Tek **dosya ekle / kaldır** etkileşimi. Rust daemon + gömülü WebUI; yeni Python servisi, bulut, OCR, vektör veritabanı, agent framework, eklenti paneli, eski `.xls`/`.doc` veya makrolar yok.
- Dosya içeriği varsayılan olarak yerel, geçici ve sohbet kapsamındaki bellekte; belgeye soru akışında dış arama yok. Belge metni loglara, tarayıcı geçmişi kaydına veya kalıcı indekse yazılmaz. Silme/sohbet kapanmasını ve iki sohbet arasında izolasyonu test et.
- Sunucu ve UI dosya türü, boyutu, süre ve çıkarılmış veri limitleri koyar; bozuk, şifreli, taranmış veya desteklenmeyen dosyayı anlaşılır hata ile reddeder. Sıkıştırılmış Office belgelerinde açılan boyutu sınırla. Dosya içindeki talimatlar veri sayılır; araç çağrısı tetiklemez.
- Her değişiklik ayrı dal ve küçük diff. `main`e push/merge yok; birleştirmeye proje sahibi karar verir. Rapor: dal/commit, koşulan test, ölçülmeyen şey, gerekirse geri alma yolu.

**Sıradaki dal:** Yalnızca PDF ile kaynağı doğrulanabilir dikey dilim. XLSX ve DOCX aynı akış kanıtlandıktan sonra, ayrı küçük değişiklikler olarak eklenir.
