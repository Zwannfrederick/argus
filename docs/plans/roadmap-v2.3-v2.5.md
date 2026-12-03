# ARGUS Yol Haritası (`v2.2.1` – `v2.5.0`) ve Phase 4 Karar Kapıları

**Durum:** Onaylandı (2026-12-03) · **Taban Sürüm:** `v2.2.0` (`92af153`)  
**Öncelikli Doğrulama Donanımı:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (`4 GB VRAM`, PCIe Gen3 x4 `3.14 GB/s`) + Intel i5-11300H (`4P/8T`, AVX-512 VNNI) + `32 GiB DDR4` (`42.2 GB/s`).

---

## 1. Ana Ürün Vizyonu ve Sınırlar

ARGUS, **saf, modelden bağımsız, donanımı tanıyan ve kendi kaynaklarını optimize eden bir inference runtime** olarak gelişecektir:

- **Mimari çekirdek korunur:** Native Rust kontrol düzlemi (`argus-core`, `argusd`, `argus-cli`), C++/CUDA veri düzlemi (`llama-server` + `libargus`, sıfır-FFI süreç sınırı) ve sıfır bağımlılıklı ince Python SDK (`argus_cache.ArgusClient`).
- **Kesin kapsam dışı:** Model eğitimi, fine-tuning, uzman adaptör (LoRA/VoC) araştırması ve agent orchestration ARGUS'un parçası değildir; bunlar ayrı AI Research / ürün projeleridir. ARGUS bunları çalıştıracak genel amaçlı, hızlı ve güvenilir inference altyapısını sunar.
- **Donanım iddiası sınırı:** `L40S`, `GB10`, `8–24 GB+` GPU ve unified-memory sistemleri için mimari soyutlamalar hazırlanır; ancak **fiziksel olarak test edilmemiş hiçbir donanım için performans veya uyumluluk iddiası yapılmaz**. Unified memory tespiti tek başına zero-copy performans garantisi sayılmaz.
- **Mevcut doğrulanmış taban (`v2.2.0`, `53ba951`, `[DOĞRULANDI]`):**
  - `Gemma 4 26B A4B (Q4_0)`: `23.4 / 36.9 / 50.0 tok/s` (`K=8/4/2`), `882.4 tok/s` (7.7K P3), `2,393 / 2,479 MiB` VRAM, `13.3 MiB` `argusd` RSS.
  - `Qwen 3.6 35B A3B (Q4_K_S)`: `29.5 / 41.9 / 52.2 tok/s` (`K=8/4/2`), `917.9 tok/s` (7.0K P3), `2,073 / 2,133 MiB` VRAM, `12.6 MiB` `argusd` RSS.

---

## 2. Kilitlenen Mimari Kararlar (2026-12-03)

1. **Öncelikli doğrulama donanımı:** Mevcut yerel RTX 3050 Ti 4 GB + i5-11300H + 32 GB RAM. Büyük GPU / Colab doğrulaması ayrı onayla ve daha sonra yapılır (Colab AI Research'e ayrılmıştır).
2. **OpenAI-uyumlu `/v1/*` Gateway:** `argusd` üzerinden `/v1/chat/completions`, `/v1/models`, `/v1/embeddings` (streaming, `tools`, `tool_choice`, `response_format`, `stop`, `seed` + ARGUS yönlendirme uzantıları) kesin olarak geliştirilecektir.
3. **Önce ölçüm, sonra optimizasyon:** Phase 4 Darboğaz & Expert Dağılımı Audit tamamlanıp sonuçlar onaylanmadan `v2.2.1` veya yeni performans mimarileri uygulanmayacaktır.

---

## 3. Phase 4 — Darboğaz & Expert Dağılımı Audit (Kod Öncesi Kapı) `[PLANNED]`

Yeni performans mimarilerinin önceliğini ve uygulanabilirliğini gerçek ölçümlerle belirleyen 5 suite'lik araştırma aşaması:

| Suite | Kapsam | Zorunlu Ölçümler & Karar Kapısı |
|---|---|---|
| **Suite 1: Level-2 Roofline & Pertürbasyon** | `v2.2.0` temiz tabanında `Gemma 4 Q4_0` ve `Qwen 3.6 Q4_K_S` (`K=8/4/2`) | CPU compute (`mmid_prep`, `mmid_compute`, `barrier`, `other_ops`), efektif DRAM BW, GPU compute (`gpu_pre`, `gpu_post`, `last_gpu_split`, `lm_head`, `logits_d2h`), çakışmasız GPU idle, H2D/D2H, `final_sync`, saf `sampling`, güç/enerji. Kapalı-mod overhead `< 1.5%` ve %100 greedy parity. |
| **Suite 2: `Perf-1` `K=2` Regresyon & Parity** | Sabit `-b 2048 -ub 512` üzerinde `ARGUS_CUDA_GRAPH_EXT=0/1/0` (`ncmoe=30` & `29`) | Bucket bazlı `K=8/4/2` farkı, `GGML_CUDA_GRAPH_DEBUG` sayaçları, önceki `ubatch` konfigürasyon farkının gerçek parity hatasından ayrıştırılması. |
| **Suite 3: Expert Dağılımı & Trace-Replay** | `ARGUS_EXPERT_STATS` + `ARGUS_EXPERT_TRACE` (backend-bağımsız, çift saymasız, `K=2/4/8`, Kod / TR-EN / Math `<think>` / 16K–32K RAG) | İçerik-hash doğrulanmış ayrık Train/Eval izleri üzerinde `256/512/768/1536/4096 MiB` replay; GPU compute buffer, alignment/allocator overhead, P3/KV fırsat maliyeti, promotion/eviction maliyeti, CPU/GPU overlap ve ek split maliyeti dahil muhafazakâr net latency kazancı. **Hit rate tek başına Go için yeterli değildir; muhafazakâr net latency pozitif olmalıdır.** |
| **Suite 4: P3 Crossover & Kuyruk-Batch** | `K=2/4/8` × `64..5200+` token (gerçek batch sınırlarının hemen altı/üstü dahil) | `P3=ON` vs `P3=OFF` (`CPU_REPACK`) kesim noktası, kuyruk-batch ikinci PCIe aktarım maliyeti, greedy parity. |
| **Suite 5: 64K / 128K KV Mirror & PSI** | `ctx = 32K → 64K → 128K` (allocation öncesi bellek & model destek kontrolü) | `S1` mirror kapsamı, `S1+K1` split maliyeti, P3 sonrası `attach` gecikmesi, RAM/swap delta, `/proc/pressure/{cpu,memory,io}` PSI, major faults ve wake-up jitter. Sınırda güvenli abort → `SKIPPED_RESOURCE_LIMIT`. |

**Kalıcı Tanılama Enstrümantasyonu İlkeleri:**
- `ARGUS_EXPERT_STATS`, `ARGUS_EXPERT_TRACE` ve `lm_head`/`logits_d2h`/`sampling` sayaçları `libargus` + `argus.patch` içinde kalıcı, varsayılan **OFF** tanılama altyapısı olarak yaşar.
- Sayaç resetleri yalnızca `POST` endpoint'leri üzerinden yapılır (`GET` saf salt-okuma kalır).
- Trace yazımı decode kritik yolunda blocking disk I/O yapmaz; bounded halka tampon + drop/overflow sayaçları + versiyon/model-fingerprint/endian/record-size başlığı taşır.
- CUDA Graph capture nedeniyle atlanan ölçümler `0.0` değil `unavailable` (`null`) olarak raporlanır.

---

## 4. Sürüm Yol Haritası (`v2.2.1` – `v2.5.0`) `[PLANNED]`

### `v2.2.1` — Stabilizasyon, OpenAI Gateway ve Hızlı Kazanımlar
*Phase 4 sonuçlarının onayından sonra uygulanır:*
- **P3 Hızlı Kazanımları (`N2`):** Kuyruk-batch P3 bypass'ı ve `K`-farkında `p3_min_tokens` crossover eşiği (Phase 4 Suite 4 verisiyle kalibreli).
- **OpenAI-Uyumlu `/v1/*` Gateway (`N1`):** `argusd` üzerinde `/v1/chat/completions`, `/v1/models`, `/v1/embeddings`; SSE streaming, `tools`, `tool_choice`, `response_format`, `stop`, `seed` ve desteklenen tüm parametrelerin doğru aktarımı; Bearer auth, LoRA izolasyonu, iptal, kuyruk ve crash recovery korunarak.
- **Kontrol Düzlemi Temizliği:**
  - `AppState` içinde GGUF layout ve LoRA registry önbelleği (sıcak yolda tekrar disk/HTTP okumasının kaldırılması).
  - Gizli env knob'larının (`ARGUS_VOC_DIR`, `ARGUS_CUDA_GRAPH_EXT`, `ARGUS_DECODE_PROFILE`, `ARGUS_P3_UNREPACK_THREADS`, `dynamic_k_policy`, `ubatch_size`) tipli Rust `ArgusConfig` ve CLI alanlarına taşınması.
  - `argus start --wait` ve başarısızlıkta `llama-server.log` kuyruğuyla anlamlı hata raporlaması.
  - Model-bağımsız `mmproj` eşleştirme (`model_registry.rs` sabit model listesinin kaldırılması).
- **Rust `argus bench` / `argus profile` & Python Tasfiyesi:**
  - Benchmark parity sağlandıktan sonra geçici Python benchmark/audit araçlarının ve eski `argus_cache/adapters/` ile `argus_cache/voc.py` modüllerinin kaldırılması; Python'un yalnızca sıfır-bağımlılıklı ince SDK (`ArgusClient`) olarak kalması.
- **Dokümantasyon Senkronizasyonu:** `docs/architecture.md` ve `integrations/llama.cpp/README.md` dosyalarının `v2.2.x` Rust + `libargus` mimarisiyle birebir eşitlenmesi.

### `v2.3.0` — Self-Tuning Runtime (`Perf-6` + Koşullu `Perf-7` + `N3` + `N6`)
- **`Perf-6` Hardware Auto-Tuning:**
  - Gerçek Linux `sysfs` CPU topolojisi (SMT, P/E-core, NUMA), RAM bant genişliği, PCIe H2D/D2H bant genişliği, Copy Engine sayısı ve GPU yetenek tespiti.
  - `(hw_fingerprint, model_fingerprint, backend_fingerprint)` tabanlı kalibrasyon önbelleği (`~/.argus_runtime/calibration.json`).
  - İki kademeli tasarım: hızlı açılış probu ile isteğe bağlı kapsamlı `argus calibrate` ayrımı (sabit kalibrasyon süresi varsayılmaz).
  - Bellek planlayıcısındaki (`vram_planner.rs`) laptopa özel sabit katsayıların (`240/250/275 MiB`) ölçüme dayalı modele geçirilmesi; güvenli fallback ve OOM recovery korunarak.
- **`N3` GPU-Side Sampling & `K`-Farkında CUDA Graph Politikası:**
  - GPU-side sampling önce yalnızca greedy `argmax` ile doğrulanır; `top_p`, `temperature`, `grammar` ve diğer sampler semantiği bozulmaz.
  - Suite 2 bulgularına göre `K`-farkında adaptif `ARGUS_CUDA_GRAPH_EXT` politikası.
- **`Perf-7` Dynamic Expert Residency *(Yalnızca Phase 4 Go Kapısı Geçerse)*:**
  - **Split-Free Hot-Pin + CPU-on-Miss** mimarisi: decode kritik yolunda reaktif expert PCIe fetch kesinlikle yapılmaz.
  - Promotion/eviction CUDA Graph, pointer ömrü ve DMA güvenliğini koruyarak kritik yol dışında çalışır.
  - Net performans kazancı olmayan donanımlarda (ör. 4 GB kartta net kazanç negatifse) otomatik kapalı kalır.
- **`N6` Upstream Sürdürülebilirlik:** Modülerleştirilmiş `argus.patch` altyapısı ve `IQ4_NL` / `MXFP4` gibi yeni quant formatları için P3 streaming un-repack desteği.

### `v2.4.0` — Adaptive Memory & Predictive Engine (`Perf-9` + `Perf-8` + `N5`) *(Kayıtlı — Şimdilik Uygulanmayacak)*
- **`Perf-9` Adaptive KV Memory:** Recency + sink + hibrit katman (SWA/DeltaNet/full-attn) öncelikli `S1` GPU mirror yerleşimi, asenkron P3 sonrası mirror geri-yükleme, disk-light `Z1` prefix/session KV önbelleği (`iowait` kapılı, decode'da sıfır disk okuması), deneysel opt-in 3-bit Hadamard/TurboQuant KV (ayrı kalite kapısıyla).
- **`N5` Coexistence Denetleyicisi:** Linux PSI (`/proc/pressure/{cpu,memory,io}`) tabanlı dinamik RAM/thread geri çekilmesi; masaüstü akıcılığı ölçülü metrik olarak korunur.
- **`Perf-8` Hardware-Aware Prefetch:** Yalnızca yeterli PCIe bant genişliğine sahip donanımlarda (ölçümle kapılı; Gen3 x4'te kapalı) katmanlar-arası expert prefetch; RAM taşması senaryoları için `io_uring` hazırlığı.

### `v2.5.0` — Server-Grade Inference (`Perf-10` + `Perf-11` + NVMe Streaming) *(Kayıtlı — Şimdilik Uygulanmayacak)*
- **Çoklu İstek İzolasyonu (`-np > 1`):** Global `slot_lock`, tek-context P3 `Cache`, tek-stream `S1` ve context-global `moe_top_k` kilitlerinin kaldırılması; 4 GB tek-kullanıcı profilinde `%0` regresyon şartıyla.
- **`Perf-10` Expert-Aware Continuous Batching:** Eşzamanlı isteklerde ortak LoRA, `moe_top_k` ve prefix gruplaması ile paylaşımlı expert erişimi.
- **`Perf-11` Cost-Aware MoE Speculative Decoding:** Yalnızca maliyet modeli pozitif olduğunda açılan `ngram-mod` / `K=2→K=8` self-speculation / `MoE-Spec` (opt-in + kalite kapısı).
- **Kapasite Odaklı NVMe Expert Streaming & Büyük Donanım Doğrulamaları:** `io_uring` + `iowait` kapılı akış; erişilebilir büyük GPU / sunucu donanımlarında (L40S / GB10 vb.) ayrıca onaylı benchmark defteri.

---

## 5. Genel Mühendislik Kuralları (Tüm Sürümler İçin Bağlayıcı)

1. **Bağımsız Feature Flag + Fallback:** Her optimizasyon varsayılan davranışı bozmadan açılıp kapatılabilir olmalıdır.
2. **Kontrollü A/B/A ve Termal İzleme:** Sabit model/quant/context/batch/sampling konfigürasyonu, Control–Candidate–Control sırası, termal throttling ve GPU clock drift işaretlemesi zorunludur.
3. **Tam İstatistiksel Raporlama:** Ortalama yanında median (p50), p95, varyans/IQR, TTFT, decode `tok/s`, peak VRAM, `VmRSS`, `VmSwap` deltası ve mümkünse GPU güç/enerji (`W`, `J/tok`) raporlanır.
4. **Kalite Kapıları:** Exact optimizasyonlarda logit toleransı + birebir greedy token eşitliği; approximate optimizasyonlarda ayrı görev/perplexity/retrieval değerlendirmesi zorunludur.
5. **Negatif Sonuçların Saklanması:** Kazanç vermeyen karmaşıklık koda alınmaz/budanır; ancak ölçüm bulgusu gelecekte aynı çıkmaza düşülmemesi için ölçüm defterinde saklanır.
6. **4 GB Laptop Güvenlik Kırmızı Çizgisi:** OOM, swap thrashing ve masaüstü kilitlenmesi kabul edilemez; donanım sınırına gelen testler `SKIPPED_RESOURCE_LIMIT` olarak güvenli biçimde durdurulur.
7. **Süreç & Yayın Sınırları:** GPU benchmarkları başka ajanla eşzamanlı çalıştırılmaz; commit ve rollback sınırları korunur; kullanıcı onayı olmadan release, tag veya PyPI yayını yapılmaz.
