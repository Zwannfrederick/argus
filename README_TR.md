<div align="center">

# ARGUS

**Dense, MoE ve Hibrit modeller için heterojen ve bellek-kısıtlı sistemlere optimize edilmiş donanım-uyarlanabilir çıkarım çalışma zamanı.**

**Yerel Rust kontrol düzlemi**, `llama.cpp` için **C++/CUDA `libargus` çekirdekleri**, **kalite-koruyucu donanım otomatik kalibrasyonu (`argus tune`)**, **gömülü sade WebUI**, native **systemd/Waybar** entegrasyonu ve **sıfır bağımlılıklı Python SDK** ile geliştirilmiştir.

[![Rust Control Plane CI](https://github.com/Zwannfrederick/argus/actions/workflows/rust.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/rust.yml)
[![Packaging & Patch Build](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/argus-cache.svg)](https://pypi.org/project/argus-cache/)

[English](README.md) · [Mimari](docs/architecture.md) · [v2.6.0 HEA Defteri](docs/measurements/v260-2026-12-06/SUMMARY.md) · [Auto Memory Config](docs/auto-memory-config-experiment.md) · [Yerel Belge Sohbeti](docs/LOCAL_DOCUMENT_CHAT.md) · [KV Kanıt Aracı](docs/kv-tier-evidence.md) · [OpenAI Uyumluluğu](docs/openai-compatibility.md) · [v2.5.0 Doğrulama](docs/measurements/v250-2026-12-06/SUMMARY.md) · [Sürüm Geçmişi](CHANGELOG.md)

</div>

---

## ARGUS Nedir?

**ARGUS**, `llama.cpp` üzerinde çalışan genel amaçlı, modelden bağımsız ve donanım-farkında bir çıkarım çalışma zamanıdır (pure inference runtime). Model ailesi adına gömülü sabit kurallar yerine GGUF dosyasının **bileşimsel tensör topolojisini** (`ModelCapabilities`) ve makinenin **gerçek donanım topolojisini** (`hw_discovery`) okuyarak kaliteyi bozmayan en güvenli yerleşim ve yürütme politikasını otomatik seçer.

MoE optimizasyonları (`P3` asenkron DMA prefill, `CPU_REPACK`, katmanlı `K1`/`S1` KV aynası, dinamik `moe_top_k`, Native VoC) artık genel amaçlı bir motorun mimariye özgü modülleridir:

- **Desteklenen Mimari Sınıfları:** Dense Transformer, Sparse MoE, Hibrit Attention + MoE, Hibrit Attention + SSM/DeltaNet, Saf SSM/Recurrent (RWKV-7, Mamba vb.), Çok Modlu Görsel (`mmproj`), Dedicated Embedding (`nomic-bert`, `bert`) ve bilinmeyen yeni GGUF mimarileri için güvenli upstream **`--fit`** geri dönüşü.
- **Çalışma Anında Sıfır Python Zorunluluğu:** Daemon (`argusd`, ~12 MiB RSS, OS `flock` tekil süreç koruması), CLI (`argus` — `tune`, `bench`, `doctor`, `profile`, `replay`, `status --waybar` dahil 17 komut), donanım keşfi, evrensel planlayıcı, yetenek-kapılı OpenAI `/v1/*` gateway ([`docs/openai-compatibility.md`](docs/openai-compatibility.md) matrisi kapsamında) ve gömülü sade WebUI tamamen native Rust ikilileri olarak çalışır (Python'suz `PATH` testinde doğrulandı; Python hiç kurulmamış temiz OS imajı henüz test edilmedi).
- **Evrensel Donanım Keşfi ve Otomatik Kalibrasyon (`argus tune`):** Fiziksel/mantıksal çekirdekler, hibrit P/E yapısı, L1/L2/L3 önbellekler, NUMA, SIMD ISA, üst PCIe root port'a göre kırpılmış gerçek PCIe bant genişliği tavanı, NVML VRAM/sıcaklık, RAM/swap, Linux PSI ve DDR bant genişliği ölçülür; D3cold uykusundaki GPU'lar gereksiz uyandırılmaz. Kalibrasyon verileri 10 alanlı kompozit anahtarla `calibration_store.json` dosyasında atomik tutulur; bozuk JSON `.corrupt.<ts>` olarak karantinaya alınır.
- **Üretim Korumaları ve Auto Memory Config (`v2.5.0`):** İsteğe bağlı `--num-ctx auto` ve `--kv-cache-type auto` (KV'yi sessizce kayıplı quant'a düşürmez, açık ayarları değiştirmez) + `llama-server` başlamadan önce sığmayacak modelleri gerekçesiyle reddeden `memory_fit_preflight` ön kontrolü; `mmproj` VRAM koruma kapısı (`--no-mmproj-offload`); non-MoE modellerde HTTP `400` (`unsupported_for_model_architecture`); geçici `0600` `backend.key` (`401`); temiz `<2 s` kapanış (`0` coredump).
- **Gömülü WebUI — Yerel Belge Sohbeti ve Doğrudan OpenAI Web Araçları (`v2.5.0`):** Yalnızca bellekte işlenen sınırlı **PDF / XLSX / DOCX** belge önizlemesi (1 MiB sınırı, OCR'sız borulu `pdftotext`, yalnızca kayıtlı XLSX değerleri, gerçek DOCX paragraf numaraları, `localStorage`/dışa aktarma kaydı yok, belge sohbetinde web araçları otomatik kapalı) ve normal sohbetlerde yerel OpenAI function-calling **`web_search` + SSRF-korumalı `web_fetch`** araç döngüsü.

---

## Backend Uyumluluğu ve Doğrulanmış Donanım Kapsamı (`v2.6.0`)

| Backend / Donanım | Rejimler | Durum | Kanıt Defteri |
|---|---|---|---|
| **NVIDIA CUDA (RTX 3050 Ti 4 GB, T4 16 GB, L4 24 GB, A100 40 GB)** | `R1` / `R2` / `R3` | **DOĞRULANDI** | [v2.6.0 HEA RTX 3050 Ti Defteri](docs/measurements/v260-2026-12-06/SUMMARY.md) · [v2.5.0 Defteri](docs/measurements/v250-2026-12-06/SUMMARY.md) · [v2.4.0 Faz II (T4/L4/A100)](docs/measurements/v240-phase2-2026-12-04/REPORT.md) |
| **Yalnızca CPU (`x86_64` AVX2 portable / AVX-512 native)** | `R0` | **DOĞRULANDI** | [Faz I CPU A/B](docs/measurements/v240-2026-12-04/SUMMARY.md) · [Faz III P0](docs/measurements/v240-phase3-2026-12-04/HARDENING_REPORT.md) |
| **Intel Vulkan UMA (`Iris Xe`, Mesa ANV)** | `R4` | **DOĞRULANDI** | [Faz I Vulkan `/dev/dri`](docs/measurements/v240-2026-12-04/SUMMARY.md) |
| **AMD ROCm / HIP (`gfx942` MI300X Wave64, `gfx1100` Wave32)** | `R3` / `R2` | **`COMPILE_VERIFIED / HW_PENDING`** | [ROCm MI300X Planı](docs/plans/rocm-mi300x-validation-plan.md) · `scripts/rocm_headless_bench.sh` *(fiziksel MI300X doğrulaması tamamlanmadan üretime hazır değildir)* |
| **NVIDIA Blackwell (`B200` / `RTX 50xx`) ve Apple Metal** | — | **`TEST EDİLMEDİ`** | Fiziksel donanımda henüz test edilmedi |

---

## Ölçülen Performans (`v2.6.0` HEA Doğrulama, `v2.5.0` ve `v2.4.0` Çoklu GPU)

### `v2.6.0` Yenilikleri ve Doğrulanmış RTX 3050 Ti Bulguları ([tam HEA ölçüm defteri](docs/measurements/v260-2026-12-06/SUMMARY.md))

- **P0 — Qwen4 QSA Indexer (`mem_idx`) GPU Yerleşim Düzeltmesi (`llama-memory-hybrid-idx.cpp`):**
  - `-nkvo` altında Qwen4 DeltaNet durumu (`mem_recr`, `63.1 MiB`) zaten `CUDA0` üzerindeyken `mem_idx` (`80–160 MiB`) CPU RAM'e düşüp token başına `164.2 MiB` (`16K`) / `320.3 MiB` (`32K`) PCIe H2D kopyasına yol açıyordu. VRAM bütçe-kapılı GPU `mem_idx` yerleşimi (`ARGUS_IDX_GPU_OPT=0` bit-exact CPU fallback'i korur) H2D'yi **`337.5 KiB/tok`** (`486×–972×` daha az) düzeyine indirerek `Qwen4-35B-A3B` (`f16` KV, `-nkvo`, `ncmoe=40`) decode hızını **`16K`'da `23.42 tok/s`** (**`2.37×`** vs `v2.5.0` `9.90 tok/s`, **`+8.9%`** vs Stock GPU KV `21.50 tok/s`) ve **`32K`'da `22.94 tok/s`** (**`3.87×`** vs `v2.5.0` `5.93 tok/s`; Stock GPU KV 4 GB VRAM'de OOM verir) düzeyine çıkardı.
- **P1 — Paralel Heterojen Tam Attention (HEA) + GPU LSE Birleştirme:**
  - Seri GPU→CPU `prior` beklemesini kaldırarak `hetero_overlap` üzerinden GPU S1 ve CPU K1 kısmi sonuçlarını eşzamanlı çalıştırır; yeni `merge_two_partials` CUDA çekirdeği kararlı FP32 log-sum-exp birleştirmesini doğrudan VRAM içinde yapar (`4.89e-8`–`4.66e-7` hata vs `float64` referans, `0.13–0.18 ms/tok` merge maliyeti).
  - **Temiz Dense taşması (`qwen2.5-0.5b`, `16K`, `12,074` prompt tok, `24/24` katman overlap):** seri S1/K1'e göre **`+%10.4` ile `+%24.1`** arası hızlanma (`87.5%` bant genişliği dengesinde `107.37 → 133.26 tok/s`; `%100` GPU-only `164.43 tok/s` ile sıfır gereksiz taşma).
  - **Doğal 4 GB MoE taşması (`gemma-4-26B`, `131K f16`, `75,160` prompt tok, `mirror=45,312/131,072`, `s1_split=55`, `CPU_REPACK`):** `5/5` global katmanda %100 GPU overlap (`hea_gpu=8.996 ms`, `d2h_sync` `16.32 → 6.68 ms = -9.63 ms/tok`, split `82 → 72/tok`, `11.17 → 11.66 tok/s` medyan / `11.83` pik, bit-exact `3942c596df757931`).
- **P2 — Adaptif HEA Maliyet Modeli (`argus_hea_planner.h`) ve Dense VRAM Fırsat-Maliyeti Planlayıcısı (`dense.rs`):**
  - `gpu_only` (sığan KV'yi asla taşırmaz), `parallel_hea`, `serial_s1` ve `cpu_k1` arasında gerçek GPU/CPU bant genişliği ve EMA gözlemleriyle otomatik seçim yapar (sabit `%82/%18` kuralı kullanmaz).
  - Kısmi GPU Dense modellerde (`tencent_UI-Mate-9B`, `32K f16`, 4 GB VRAM) kullanılmayan KV VRAM'ini **+4 GPU katmanına** + kompakt S1 aynasına + Paralel HEA'ya aktararak **`512` tok'ta `+%20.6`** (`8.26 → 9.96 tok/s`) ve **`7,904` tok taşmada `+%54.5` (`1.54×`)** (`6.81 → 10.52 tok/s`, `s1_split=30`, `-14.4%` TTFT) hızlanma sağlar.
  - **Phase-Sharing Korundu:** `gemma-4-26B` `131K q4_0` (`15,389` prompt tok) `131,072/131,072` ayna, `19.29 tok/s`, `23.8–28.5 s` TTFT (`10.4×` vs Stock `-nkvo` `295.7 s`) ile `v2.5.0`'a bit-exact kaldı; `262,144` (`256K`) `q4_0` 4 GB VRAM'de açılıp `21.29 tok/s` ile çalıştı.
- **P3 — Özel Hücre-Bazlı Karma Hassasiyetli KV (`NO-GO`):**
  - 8 politikalı tam-sözlük KL/logit/iğne/matematik-kod-mantık değerlendirmesi (`Qwen2.5-0.5B`, `Gemma 4 E4B`, `Gemma 4 26B`), yerel `q8_0` (`%53.1` KV, `7/7 ExactGen`, `KL=0.0005`) ve `-ctk q8_0 -ctv q4_0` çözümlerinin özel `sink`/`recent`/`layer-sensitive` yaklaşımları kesin olarak domine ettiğini kanıtladı; üretim koduna eklenmedi.
- **WebUI Akış Navigasyonu, Çevrimdışı KAT VoC ve Topluluk Donanım Raporu:**
  - Sohbet değiştirirken canlı SSE akışını koruyan WebUI düzeltmesi (`app.js`), eşleşmeli Clopper-Pearson KAT VoC risk değerlendiricisi (`scripts/eval_kat_paired_risk.py`), tek komutla anonim paylaşılabilir donanım benchmark raporu (`argus bench --share` → `argus.hardware_report.v1` JSON + GitHub Discussions Markdown kartı) ve depo konsolidasyonu (`main` dışındaki tüm dallar temizlendi; arşivler `archive/*` etiketleriyle korundu) entegre edildi.

### `v2.5.0` Yenilikleri ve Doğrulanmış RTX 3050 Ti Bulguları ([tam ölçüm defteri](docs/measurements/v250-2026-12-06/SUMMARY.md))

- **Auto Memory Config ve Başlatma Öncesi Bellek Reddi (`--num-ctx auto`, `--kv-cache-type auto`):**
  - `Qwen4-35B-A3B` üzerinde (4 GB RTX 3050 Ti, MTP kapalı, `lazy_mode="on"`), yalnız `--num-ctx auto` + açık `--kv-cache-type q4_0` kombinasyonu `32,768` ayrılan context'te (`70` / `3,923` ölçülen prompt token) **`20.50 tok/s`** ve `3,318 MiB` pik VRAM ile açık baz ölçüme (`22.21` ön / `19.48` ısınmış arka `tok/s`, `a45af7ddc9b10a3b`) **bit-exact** eşit kaldı. Not: `--kv-cache-type auto` sessiz kayıplı düşürme yapmadan sıkıştırmasız `f16` seçtiği için 4 GB Qwen4'te `-nkvo` taşmasına (`5.93–8.29 tok/s`) girer; 4 GB Qwen4 kullanıcıları `--num-ctx auto` ile açık `--kv-cache-type q4_0` kullanmalıdır.
  - Küçük/farklı geometrili GGUF'larda (`stories15M` `head_dim=48` → `128`, `qwen2.5-0.5b` → `32,768`, `gemma-4-E4B` → `32,768`) model temiz başladı (`stories15M` ve `qwen2.5-0.5b`'de stok `--fit on` ile bit-exact çıktı), sentetik `1.2 TB` / `60 GiB` aşırı büyük metadata ve uyumsuz açık codec testlerinde ise `llama-server` **hiç başlatılmadan** gerekçesiyle reddedildi.
- **KV Yerleşim Kanıt Aracı (`scripts/compare_kv_tiers.py`) — Yeni Sıcak/Soğuk Politika `NO-GO`:**
  - `gemma-4-26B_q4_0-it` (`K=8`, `q4_0` KV) üzerinde yapılan **60 taze-sunucu RTX 3050 Ti ölçümünde**, eşit `8K` kapasitede `native` daha düşük TTFT verdi (`5,876.7 ms` vs `6,046.9 ms` `s1-same` / `6,055.4 ms` `s1-f16`, `4,171` tok needle'da 9/9 bit-exact `99678da13eb9`). Sabit bütçeli `64K–131K` sınırında (`15,388` tok prompt) mevcut `s1-same` `64K`'da `p3_bufs=2`'yi, `131K`'da ise `%100` aynayı (`131,072/131,072`, `720 MiB`, **`23.71 s` TTFT = `native` `93.81 s`'den `3.96×` hızlı**) korurken zorunlu FP16 `s1-f16` `64K`'da prefill'i `-15.5%` düşürdü ve `131K`'da aynayı `%36.9`'a (`48,384/131,072`, `+224 MiB` VRAM) daralttı. **Yeni sıcak/soğuk KV politikası etkinleştirilmedi**; yalnızca çevrimdışı kanıt doğrulayıcısı eklendi.
- **Yerel Belge Sohbeti (PDF/XLSX/DOCX) ve Doğrudan OpenAI Web Araçları:**
  - Canlı Chrome (CDP) + `gemma-4-E4B` testlerinde gerçek PDF, XLSX ve DOCX dosyalarından doğru sayfa/hücre/paragraf referansı alındı; bozuk/OCR'sız-boş/1 MiB üstü/makrolu 5/5 dosya reddedildi; `localStorage`, yeni sohbet, dışa aktarma ve yerel dışı ağ isteği sızıntısı sıfır (`15/15` loopback) doğrulandı; akış iptali ve toparlanma çalıştı; normal sohbetlerde OpenAI `web_search` araç çağrısı canlı doğrulandı.

### Öne Çıkan Sonuç: Gerçek 3-Shard `Qwen4-35B-A3B` (`32.90 GB`) — 4 GB VRAM Canlı Doğrulama

Tüketici seviyesi **NVIDIA RTX 3050 Ti Laptop GPU (4 GiB VRAM, PCIe Gen3 ×4)** + **Intel i5-11300H (4P/8T)** + **32 GiB DDR4** üzerinde ARGUS `v2.4.0`, gerçek 3-shard `Qwen4-35B-A3B-Q4_K_M` (`32.90 GB` disk, `10.99 GiB` PLE N-gram tablosu) modelini **`16,384` ayrılan context kapasitesi** (`37–56` tok ölçülen çok turlu sohbet promptları) ile **`20.39–20.83 tok/s`** decode hızında, **`3,064 MiB` pik VRAM (`730 MiB` boş)** kullanarak çalıştırır; **`10.99 GiB` PLE tablosu SSD üzerinde lazy kalır** (`20.0 GiB` ilk SSD okuması, 3 turlu sohbette yalnızca `+40.8 MiB` ek okuma), akış iptali temiz toparlanır ve kapanış **`0.465 s`** (`0` coredump) sürer.

### `v2.4.0` Çoklu Donanım `Qwen4-35B-A3B` ve Regresyon Tablosu ([Faz II](docs/measurements/v240-phase2-2026-12-04/REPORT.md) · [Faz III](docs/measurements/v240-phase3-2026-12-04/HARDENING_REPORT.md))

> **Context Şeffaflığı:** Her satırda **Ayrılan Context Kapasitesi (`-c`)** ile koşu sırasında gerçekten işlenen **Ölçülen Prompt Context Uzunluğu** ayrı sütunlarda verilmiştir.

| Donanım (Rejim) | Model ve Yerleşim | Ayrılan Ctx (`-c`) | Ölçülen Prompt Ctx | Decode (`tok/s`) | Prefill (`tok/s`) | Pik VRAM / Host RSS | Parity ve Güvenilirlik |
|---|---|---:|---:|---:|---:|---:|---|
| **RTX 3050 Ti 4 GB (`R1 CUDA`)** | **`Qwen4-35B-A3B`** (3-shard `32.9 GB`), `ncmoe=40`, `kv=gpu`, PLE lazy | `16,384` | `37–56 tok` (3 tur) | **`20.39–20.83`** | `984–1,285 ms` TTFT | **`3,064 MiB`** (`730` boş) / `19.3 GiB` | İptal OK (`"15"`), `0.465 s` kapanış, PLE lazy SSD (`+40.8 MiB`) |
| **RTX 3050 Ti 4 GB (`R1 CUDA`)** | **`Qwen4-35B-A3B`** (3-shard `32.9 GB`), `ncmoe=40`, `kv=gpu`, PLE lazy | `4,096` | `37–56 tok` (3 tur) | **`16.97–17.30`** | `1,517–1,992 ms` TTFT | **`2,980 MiB`** / `19.2 GiB` | `0.815 s` kapanış, `20/20` CUDA native PASS |
| **Tesla T4 16 GB (`R2 CUDA`, `12 GiB` RAM)** | **`Qwen4-35B-A3B`**, `ncmoe=16`, `kv=gpu` *(vs `ncmoe=14, -nkvo`: `12.31`)* | `16,384` | `4,838 tok` (pp4k) | **`13.73`** (`+11.5%`) | `41.25` | **`13,447 MiB`** (`-824` vs `-nkvo`) / `8.2 GiB` | Kalibre edilmiş Birleşik RAM+VRAM Admission Guard |
| **NVIDIA L4 24 GB (`R3` / `R2 CUDA`)** | **`Qwen4-35B-A3B`**, `ncmoe=0`, `kv=gpu` *(opsiyonel MTP `n=1..2`: `51.5–76.4`)* | `32,768` | `2,437` / `4,838` / **`27,574 tok`** | **`54.68`** (`1.07×` stock) | **`2,115`** (`1.48×`) / `2,112` (27.6K) | **`20,638 MiB`** / `2.1 GiB` | Bit-exact parity, 27.6K `needle_ok`, `-np 4` iptal izolasyonu |
| **A100-SXM4 40 GB (`R3 CUDA`)** | **`Qwen4-35B-A3B`**, `ncmoe=0`, `kv=gpu` *(opsiyonel MTP `n=2`: `113.5–137.4`)* | `32,768` / `65,536` | `2,437` / `4,838` / **`55,112 tok`** | **`98.07`** (`0.995×` stock) | **`3,490`** (4K) / **`3,527`** (55.1K) | **`20,900`** / **`21,248 MiB`** (`+0.07%` tahmin) / `2.3 GiB` | Bit-exact parity, 55.1K `needle_ok`, `-np 4` iptal izolasyonu |
| **RTX 3050 Ti 4 GB (`R1` Regresyon)** | `gemma-4-26B_q4_0-it` (`ncmoe=30, p3=cal`) | `32,768` | kısa decode (`K=8/4/2`) | **`22.75 / 36.25 / 50.81`** | (`+8.3%..+11.4%` vs `v2.3.0`) | `2,412 MiB` / `13.6 GiB` | Sıfır regresyon, `0.314 s` kapanış |
| **RTX 3050 Ti 4 GB (`R1` Regresyon)** | `Qwen3.6-35B-A3B-Q4_K_S` (`ncmoe=40, p3=cal`) | `32,768` | kısa decode (`K=8/4/2`) | **`29.71 / 41.27 / 54.65`** | (`+8.3%..+14.5%` vs `v2.3.0`) | `2,098 MiB` / `18.5 GiB` | Sıfır regresyon, `1.016 s` kapanış |
| **Intel Iris Xe Vulkan (`R4 UMA`) / CPU (`R0`)** | `qwen2.5-0.5b-instruct-q4_k_m` (`/dev/dri` Mesa ANV 25.2.8 / CPU) | `4,096` | kısa decode | **`56.61` (Vk) / `56.21` (CPU)** | — | UMA (`p3=false, kv_mirror=0`) | Bit-exact parity |

### Bilinen Sınırlamalar ve Açık Korumalar (`v2.4.0`)
- **Adaptive MTP (`ARGUS_ADAPTIVE_MTP=0`) Varsayılan Kapalıdır:** Faz II A100/L4 ölçümleri tek katmanlı Qwen4 MTP için optimum noktanın `n=1..2` olduğunu (`+25%..+59%`), düşük `moe_top_k` + MTP birleşiminin ise logit dağılım kayması nedeniyle kabul oranını çökerttiğini (`%14.3–%30.2`) kanıtladı. Düşük K + MTP varsayılan olarak engellenir (`ARGUS_MTP_ALLOW_LOW_K=1` yalnızca açık deneysel override içindir).
- **Qwen4 P3 Layer-Major Prefill Bilinçli Olarak Kapalıdır:** `qwen4exp.cpp` ve `llama-context.cpp` kod denetiminde 4 yapısal uyumsuzluk kanıtlandığı için (`argus_pass` dilimleme yokluğu, `4×` HC residual genişliği, `il>0` PLE `ubatch.token==nullptr` bozulması, `llama_memory_hybrid_idx_context::argus_seek()` eksikliği) P3 hem C++ hem Rust planlayıcıda (`planner/moe.rs`) kapalı tutulur.
- **Qwen4 Native VoC Gate:** `8192` boyutlu eğitilmiş bir gate bulunmadığından boyut dönüştürme veya rastgele projection yapılmaz; açık `unsupported_dim_mismatch` (`projection_applied: false`) fallback döner.
- **AMD ROCm (`COMPILE_VERIFIED / HW_PENDING`) ve Test Edilmemiş Donanımlar:** ROCm 6.3.3 `hipcc` derlemesi (`gfx942`/`gfx1100`) doğrulanmıştır ancak fiziksel MI300X testleri beklenmektedir; **NVIDIA Blackwell (`B200`/`RTX 50xx`)** ve **Apple Metal** **`TEST EDİLMEDİ`** durumundadır.
- **Stokastik MTP `N=32` Tohum Testi:** Mod çökmesi olmadığını doğrulayan (`32/32` benzersiz) kaba bir smoke testidir; `N=32` Wilson güven aralığı (`~7.7%` SE) yüksek güçlü dağılım eşdeğerliği kanıtı yerine geçmez.

### `v2.3.0` 7 Modelli Çoklu Mimari Referans Tablosu ([ham JSON ölçüm defteri](docs/measurements/v230-2026-12-03/SUMMARY.md))

**NVIDIA RTX 3050 Ti Laptop GPU (4 GiB, PCIe Gen3 ×4 ~3.2 GB/s)** + **Intel Core i5-11300H (4P/8T, AVX-512 VNNI)** + **32 GiB DDR4** referans baseline'ı (`temperature=0, seed=42`):

| Mimari Sınıfı | Model (Boyut) | Yerleşim ve Bayraklar | Decode / Hız | Prefill | Pik VRAM | Greedy Parity |
|---|---|---|---:|---:|---:|:---:|
| **Embedding** | `nomic-embed-text-v1.5.Q8_0` (139 MiB, `nomic-bert`) | Full-GPU `ngl=13/12`, oto `--embeddings --pooling mean` | **133.0 req/s** (`7.52 ms`, CPU `41.12 req/s`) | — (`dim=768`) | 600 MiB | N/A |
| **Saf Recurrent** | `rwkv7-1.5B-world-f16-q4_k` (1.25 GiB, `rwkv7`, 0 KV, `12.38 MiB` O(1) state) | Full-GPU `ngl=25/24`, `ctx=16384` | **103.05 tok/s** (IQR `0.34`) | 302.4 tok/s | 1,606 MiB | **PASS** (+iptal izolasyonu) |
| **Küçük Dense** | `qwen2.5-0.5b-instruct-q4_k_m` (0.46 GiB, `qwen2`, 24L) | Full-GPU `ngl=25/24` / CPU-only `ngl=0` `mmap` | **239.66** / **56.82 tok/s** | 1,288.4 tok/s (CPU) | 526 MiB (CPU) | **PASS** |
| **Attn+SWA-Dense + Vision** | `gemma-4-E4B-it-Q4_K_M` (4.64 GiB + 946 MiB `mmproj` CPU) | Tuned `ngl=42/42`, `mmap`, `--no-mmproj-offload` | **39.95 tok/s** (`--fit`: `39.91`) | **1,042.6 tok/s** | 3,498 MiB | **PASS** |
| **Hibrit-Recurrent-Dense + Vision** | `tencent_UI-Mate-9B-Q4_K_M` (5.50 GiB + 876 MiB `mmproj` CPU) | Safe `ngl=13/32` (`50.3 MiB` state) / `--fit` (`15/32`) | **8.23–8.70 tok/s** | **115.4–117.6 tok/s** | 3,236–3,522 MiB | **PASS** |
| **Attn+SWA-MoE + Vision** | `gemma-4-26B_q4_0-it` (13.45 GiB + 1.2 GiB `mmproj` CPU) | `HeteroMoe`, `ncmoe=30`, `CPU_REPACK`, `p3buf=2`, `p3=cal`, `S1`, 32K | **20.79 / 33.46 / 45.62 tok/s** (`K=8/4/2`) | 57.4 / 113.0 / 201.1 tok/s | 2,754 MiB | **PASS** (0 regresyon) |
| **Hibrit-Recurrent-MoE + Vision** | `Qwen3.6-35B-A3B-Q4_K_S` (18.52 GiB + 614 MiB `mmproj` CPU) | `HeteroMoe`, `ncmoe=40`, `CPU_REPACK`, `p3buf=2`, `p3=cal`, `S1`, 32K | **25.94 / 38.11 / 48.85 tok/s** (`K=8/4/2`) | 73.4 / 121.1 / 195.7 tok/s | 2,492 MiB | **PASS** (`+0.2%..+3.1%`) |

### Deneysel Mühendislik Bulguları (Pozitif ve Negatif)
- **Dense/Hibrit `CPU_REPACK` (`--load-mode none --no-host`) — `Safe` Varsayılanı İçin `NO-GO`:** MoE'ye özgü `P3` DMA akışı olmadan `mmap`'i kapatmak, CUDA toplu prefill offload yolunu engellediği için **`-19.1%` ile `-60.2%` arasında prefill regresyonuna** yol açtı (`qwen2.5-0.5b` CPU `1,288 → 820`, `gemma-4-E4B` `ngl=40` `750 → 486` / CPU `171.5 → 68.3`, `UI-Mate-9B` `103.8 → 46.8 tok/s`) ve decode'da en fazla `+0.1%..+4.5%` etki verdi. Dense/Hibrit/Saf SSM `Safe` varsayılanı `mmap` olarak korunmuştur ve `argus tune` `>= 0.85×` prefill koruma kapısı uygular.
- **Fiziksel P-Core (`-t 4`) vs SMT (`-t 8`) — Doğrulanan `GO`:** Fiziksel çekirdek varsayılanı tüm non-MoE mimarilerde SMT'yi geçti (`gemma-4-E4B` `+11.2%`, `UI-Mate-9B` `+44.2%`, `qwen2.5-0.5b` `+47.5%`, `rwkv7-1.5B` CPU **`7.1×`**).
- **Partial-GPU `ARGUS_RS_GPU_OPT=1` (`UI-Mate-9B` `ngl=13/32`):** Decode'da nötr (`8.28` vs `8.23 tok/s`), prefill'de `-10%` daha yavaş (`103.8` vs `115.4 tok/s`); Partial-GPU Hibrit-Dense modellerde kapalı tutulur.
- **Temiz Kapanış:** Açık `argus_kv_shutdown()` / `argus_expert_cache_shutdown()` + tek `SIGTERM` + `KillMode=mixed` düzeltmesiyle kapanış süresi `>25.4 s` / `13.45 s + coredump` seviyesinden **`0.79–1.93 s` (`0` coredump)** seviyesine indi.
- **MoE P3 Prefill ve Gürültü Şeffaflığı ([v2.2.1 defteri](docs/measurements/v221-2026-12-03/README.md)):** Kalibrasyonsuz temiz kurulum güvenli fallback ile `>=512` token'da `~1.7×–1.9×` kazanım korur; yerel `p3_profiles.json` kalibrasyonu ile 24/24 noktada Gemma 4 26B `1.01×–2.10×`, Qwen 3.6 35B `1.06×–3.44×` ölçüldü. Kapalı-mod `<1.5%` enstrümantasyon kapısı canlı masaüstü termal drift (`80–81.4°C`) nedeniyle `NOISE_LIMITED_CANNOT_PROVE_1_5PCT` durumundadır.

---

## Mimari

```mermaid
flowchart LR
    UI["Gömülü Sade WebUI<br/>(HTML/JS, yetenek-kapılı)"] --> D
    CLI["argus CLI (17 komut)<br/>tune · bench · doctor · plan · waybar"] --> D
    OAI["OpenAI İstemcileri<br/>(/v1/* kapsamlı + mimari-kapılı)"] --> D
    SDK["Python SDK<br/>(argus_cache.ArgusClient, stdlib)"] --> D

    subgraph Rust["Rust Kontrol Düzlemi (~12 MiB RSS, Sıfır Python)"]
        D["argusd (Axum HTTP/SSE + flock tekil)<br/>backend.key İzolasyon · Önbellek · Kuyruk · Rollback"]
        C["argus-core<br/>ModelCapabilities · hw_discovery · Evrensel PlacementPlan<br/>CalibrationStore · Multi-LoRA"]
        D --- C
    end

    D <-->|"HTTP / SSE (Sıfır-FFI sınırı)"| S

    subgraph Cpp["C++ / CUDA / Vulkan / HIP Hesaplama Düzlemi (llama-server + libargus)"]
        S["llama-server (1579b02 + argus.patch)<br/>qwen4exp · PLE Lazy · Açık Kapanış · Native VoC · Opt-In MTP · Multi-LoRA"]
        K["libargus Çekirdekleri (Backend HAL)<br/>P3 Async DMA (MoE) · K1/S1 Katmanlı KV · Dense+MoE Dynamic RAM<br/>Hetero Overlap · Level-1/2 Dense+MoE Profiler"]
        S --- K
    end
```

---

## Hızlı Başlangıç

### 1. Rust Kontrol Düzlemi ve CLI Kurulumu

```bash
git clone https://github.com/Zwannfrederick/argus.git
cd argus
./scripts/install_argus.sh
# Opsiyonel kullanıcı systemd servisi (tek argusd.service, KillMode=mixed):
ARGUS_INSTALL_SYSTEMD=1 ./scripts/install_argus.sh
```

### 2. `libargus` ile `llama-server` Derleme

[`scripts/build_backend.sh`](scripts/build_backend.sh) betiğiyle `--profile portable` (AVX2 temel profil, AVX-512 kapalı, çoklu CUDA `75;80;86;89`, `argus_build_fingerprint.json` üretir) veya `--profile native` (yerel makineye özel) profilini seçerek sabit `llama.cpp` `1579b02545274244eb159d204218d8dfab37baf0` sürümünü derleyin:

```bash
# Dağıtılabilir AVX2 taşınabilir release derlemesi:
bash scripts/build_backend.sh cuda --profile portable

# Yerel donanıma özel optimize derleme (-DGGML_NATIVE=ON):
bash scripts/build_backend.sh auto --profile native
```

### 3. Tanıla, Planla, Kalibre Et ve Başlat

```bash
argus doctor                                  # CPU topolojisi, root-port PCIe tavanı, GPU'lar, PSI ve kalibrasyon
argus inspect model.gguf                      # Bileşimsel ModelCapabilities analizi
argus plan --model model.gguf --num-ctx auto --kv-cache-type auto  # Otomatik context/KV + başlatma öncesi bellek reddi
argus tune --model model.gguf --mode fast     # Kalite-koruyucu DDR/PCIe + aday kalibrasyonu -> calibration_store.json
argus start --model model.gguf --num-ctx auto --wait               # argusd + gözetimli llama-server (hata durumunda rollback)
argus bench --check-parity                    # Mimariye duyarlı chat/embedding/MoE benchmark + greedy parity
argus bench --share --model model.gguf        # Tek komutla donanım benchmark'ı + anonim JSON/Markdown raporu
argus status --waybar                         # Saf Rust Waybar JSON çıktısı (D3cold korumalı, sıfır Python/jq)
argus chat                                    # İnteraktif terminal sohbeti
argus web                                     # Gömülü sade WebUI'ı aç (http://127.0.0.1:8090)
```

### Topluluk Donanım Benchmark Paylaşımı (Tek Komutla Anonim Rapor)

Kendi donanımınızda tek komutla CPU/DDR/GPU/PCIe topolojisi ve gerçek inference ölçümü alıp anonim raporu [GitHub Discussions](https://github.com/Zwannfrederick/argus/discussions) bölümüne bırakabilirsiniz:

```bash
# Bağımsız tek komut (geçici llama-server'ı otomatik planlar, ölçer ve temizler):
argus bench --share --model /yol/model.gguf

# Halihazırda çalışan argusd servisine karşı:
argus bench --share

# Yalnızca ham anonim JSON veya modelsiz donanım + DDR bant genişliği testi:
argus bench --share --model /yol/model.gguf --json > report.json
argus bench --share --hardware-only --markdown
```

> **Gizlilik (tamamen yerel, otomatik gönderim yok):** Hiçbir veri ağa gönderilmez. `argus.hardware_report.v1` izinli alan listesi yerel dosya yollarını (yalnızca dosya adı kalır), kullanıcı/makine adlarını, IP'leri, PCI bus ID'lerini, parmak izlerini, API token'larını ve prompt/çıktı metinlerini tamamen temizler.

### İnce Python SDK (Opsiyonel, Sıfır Bağımlılık)

```bash
pip install argus-cache
```

```python
from argus_cache import ArgusClient

client = ArgusClient("http://127.0.0.1:8090")
st = client.status()
print(st["model_capabilities"]["architecture_class"], st["vram"])

for event in client.chat_stream(
    [{"role": "user", "content": "PCIe Gen3 x4 darboğazını 3 maddede özetle."}],
    routing="auto",
):
    if event.event == "token":
        print(event.data["text"], end="", flush=True)
```

---

## Destek ve Topluluk

ARGUS, boş zamanlarımda geliştirdiğim bağımsız ve deneysel bir açık kaynak projesidir. Hata bildirimleri, tekrarlanabilir donanım benchmark'ları ve katkılar her zaman memnuniyetle karşılanır. Destek en iyi çaba (best-effort) esasına göre sağlanır ve garanti edilen bir yanıt süresi yoktur. Özel mesaj yerine lütfen [GitHub Issues](https://github.com/Zwannfrederick/argus/issues) veya [Discussions](https://github.com/Zwannfrederick/argus/discussions) kanallarını kullanın.

## Lisans

Apache 2.0 — bkz. [LICENSE](LICENSE).
