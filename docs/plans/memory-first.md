# ARGUS: bellek-önce ürün kararı

**Çekirdek vaat:** Kullanıcı GGUF modelini seçer; ARGUS donanım sınırlarını okuyup modeli, KV cache'i ve çalışma alanını güvenli biçimde yerleştirir. Kendi optimizasyonu ile upstream `--fit` aynı amaca hizmet eden araçlardır. Ölçülmüş ve güvenli olanı kullan; fiziksel olarak sığmayan veya desteklenmeyen modeli sihirli biçimde çalıştırma vaadi verme.

## Mevcut durum (main 13b5628, 2026-12-06)

- **Var:** GGUF/donanım bazlı planlama, Dense/MoE/hybrid/planner yolları, CPU/GPU ağırlık yerleşimi, kullanılabilir RAM/VRAM hesabı, mimariye uygun KV yerleşimi, bazı PLE/SSD lazy-load yolları. Tanınmayan GGUF mimarisinde, GPU uygunsa upstream `--fit` fallback'i var.
- **Var, ama farklı iş:** Native RAM watchdog desteklenen bellek eşlemeli expert ağırlıklarını basınç altında sayfalayabilir; KV aynalama desteklenen yollarda katmanlıdır. Bunlar canlı KV quant/context seçimini veya OOM'dan sonra plan değiştirmeyi sağlamaz. `argus tune` seçili ayarlarla ölçer; varsayılan kurtarma merdiveni değildir.
- **Eksik:** Yönetilen başlangıç yolunda context ve KV veri tipi konfigürasyondan gelir (temiz config `131072` / `q4_0`); planner bunların maliyetini hesaplar ama ortak bir “sığana in” politikası uygulamaz. Bellek kontrolü bazı uygun olmayan planları durdurur. Watchdog aynı config ile yeniden planlar; serbest bellek değişebilir ama sistematik daha küçük context/KV politikası yoktur. Başarısız model değişimindeki geri alma ayrı bir mekanizma.
- **Kanıt ve sınır:** Fiziksel RTX 3050 Ti ile Qwen4-35B-A3B, seçilen 16K kapasite/GPU KV planında yaklaşık 20 tok/sn ve 3,064 MiB tepe VRAM; gerçek promptlar 37–56 token. Bu veri, sıfır ayarla ilk açılışın veya 16K dolu gerçek istemin kanıtı değildir. Referans: [v2.4.0 hardening report](../measurements/v240-phase3-2026-12-04/HARDENING_REPORT.md).

## Önce yapılacak iş: Auto Memory Fit

1. Bir test matrisinde aynı GGUF/hardware için stok llama.cpp varsayılan, stok `--fit`, ARGUS varsayılan ve bilinen çalışan ARGUS ayarını ayrı ölç. MTP ilk turda kapalı; gerçek kısa ve uzun bağlam farklı satırlar. İlk çalıştırma başarısı, etkin context/KV yerleşimi, TTFT, decode, RAM/VRAM, swap/fault ve kaliteyi raporla. Upstream tek başına yeterliyse sırf farklı olmak için özel yol seçme.
2. Opt-in başlangıç deneyi: aynı model ve KV veri tipinde güvenli yerleşimleri dene; otomatik context kullanılıyorsa önceden belirlenmiş alt sınıra kadar context'i küçülterek tekrar planla. En fazla sınırlı sayıda yalnız bellek kaynaklı yeniden deneme. Kullanıcının açıkça sabitlediği context/KV tipini izinsiz düşürme. Sessiz kalite düşüşü, sessiz model değiştirme ve belirsiz süreç hatasında kör tekrar yok.
3. Kullanıcıya etkin model, context, KV tipi ve yeri, RAM/VRAM tahmini ve fallback nedeni göster. Önce simüle bütçelerde ve CPU'da test; fiziksel 4 GB testi olmadan performans sözü yok. Deneyler ayrı dalda; main'e push ve merge yok.

Yerel PDF/Excel/Word yardımcı iş akışı olarak kalır; [önceki belge planı](local-documents.md) beklemede. UI stabilitesi değerlidir, ancak WebUI kapsamı bellek motorunun önüne geçmez.
