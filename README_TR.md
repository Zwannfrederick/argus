<div align="center">

# ARGUS

**Dense, MoE ve Hibrit modeller için heterojen ve bellek-kısıtlı sistemlere optimize edilmiş donanım-uyarlanabilir çıkarım çalışma zamanı.**

**Yerel Rust kontrol düzlemi**, `llama.cpp` için **C++/CUDA `libargus` çekirdekleri**, **kalite-koruyucu donanım otomatik kalibrasyonu (`argus tune`)**, **gömülü sade WebUI**, native **systemd/Waybar** entegrasyonu ve **sıfır bağımlılıklı Python SDK** ile geliştirilmiştir.

[![Rust Control Plane CI](https://github.com/Zwannfrederick/argus/actions/workflows/rust.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/rust.yml)
[![Packaging & Patch Build](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/argus-cache.svg)](https://pypi.org/project/argus-cache/)

[English](README.md) · [Mimari](docs/architecture.md) · [OpenAI Uyumluluğu](docs/openai-compatibility.md) · [v2.3.0 Çoklu Mimari Ölçümleri](docs/measurements/v230-2026-12-03/SUMMARY.md) · [v2.2.1 MoE Defteri](docs/measurements/v221-2026-12-03/README.md) · [Geçiş Rehberi](docs/MIGRATION_v2.2.md) · [Sürüm Geçmişi](CHANGELOG.md)

</div>

---

## ARGUS Nedir?

**ARGUS**, `llama.cpp` üzerinde çalışan genel amaçlı, modelden bağımsız ve donanım-farkında bir çıkarım çalışma zamanıdır (pure inference runtime). Model ailesi adına gömülü sabit kurallar yerine GGUF dosyasının **bileşimsel tensör topolojisini** (`ModelCapabilities`) ve makinenin **gerçek donanım topolojisini** (`hw_discovery`) okuyarak kaliteyi bozmayan en güvenli yerleşim ve yürütme politikasını otomatik seçer.

MoE optimizasyonları (`P3` asenkron DMA prefill, `CPU_REPACK`, katmanlı `K1`/`S1` KV aynası, dinamik `moe_top_k`, Native VoC) artık genel amaçlı bir motorun mimariye özgü modülleridir:

- **Desteklenen Mimari Sınıfları:** Dense Transformer, Sparse MoE, Hibrit Attention + MoE, Hibrit Attention + SSM/DeltaNet, Saf SSM/Recurrent (RWKV-7, Mamba vb.), Çok Modlu Görsel (`mmproj`), Dedicated Embedding (`nomic-bert`, `bert`) ve bilinmeyen yeni GGUF mimarileri için güvenli upstream **`--fit`** geri dönüşü.
- **Çalışma Anında Sıfır Python Zorunluluğu:** Daemon (`argusd`, ~12 MiB RSS, OS `flock` tekil süreç koruması), CLI (`argus` — `tune`, `bench`, `doctor`, `profile`, `replay`, `status --waybar` dahil 17 komut), donanım keşfi, evrensel planlayıcı, yetenek-kapılı OpenAI `/v1/*` gateway ([`docs/openai-compatibility.md`](docs/openai-compatibility.md) matrisi kapsamında) ve gömülü sade WebUI tamamen native Rust ikilileri olarak çalışır (Python'suz `PATH` testinde doğrulandı; Python hiç kurulmamış temiz OS imajı henüz test edilmedi).
- **Evrensel Donanım Keşfi ve Otomatik Kalibrasyon (`argus tune`):** Fiziksel/mantıksal çekirdekler, hibrit P/E yapısı, L1/L2/L3 önbellekler, NUMA, SIMD ISA, üst PCIe root port'a göre kırpılmış gerçek PCIe bant genişliği tavanı, NVML VRAM/sıcaklık, RAM/swap, Linux PSI ve DDR bant genişliği ölçülür; D3cold uykusundaki GPU'lar gereksiz uyandırılmaz. Kalibrasyon verileri 10 alanlı kompozit anahtarla `calibration_store.json` dosyasında atomik tutulur; bozuk JSON `.corrupt.<ts>` olarak karantinaya alınır.
- **Üretim Korumaları:** `mmproj` VRAM koruma kapısı (`--no-mmproj-offload`) sayesinde görsel projektör `-ngl`, `p3buf=2` veya `CPU_REPACK`'i bozmaz; non-MoE modellerde MoE parametreleri HTTP `400` (`unsupported_for_model_architecture`) ile açıkça reddedilir; geçici `0600` `backend.key` doğrudan `llama-server` erişimini engeller (`401`); temiz kapanış `<2 s` sürer ve coredump üretmez.

---

## Ölçülen Performans (`v2.3.0`)

### Doğrulanan Donanım Kapsamı ve Test Edilmemiş Platformlar
- **Yalnızca şu donanımda doğrulandı:** **NVIDIA RTX 3050 Ti Laptop GPU (4 GiB GDDR6, anakart PCIe Gen3 ×4 ~3.2 GB/s tavan)** + **Intel Core i5-11300H (4P/8T, AVX-512 VNNI)** + **32 GiB DDR4** (Linux, `nice -n 5`, eşit kalite `temperature=0, seed=42`).
- **Test Edilmemiş Platformlar (`[TEST EDİLMEDİ]` — performans iddiası YOKTUR):** `>=8 GiB` VRAM GPU'lar (L40S, RTX 4090, GB10 vb.), AMD ROCm, Intel/AMD Vulkan, Apple Metal, unified-memory (UMA) sistemleri ve çoklu GPU kurulumlarında yalnızca mimari soyutlamalar mevcuttur; bu donanımlarda henüz ölçüm yapılmamıştır.

### 7 Modelli Çoklu Mimari Ölçüm Tablosu ([ham JSON ölçüm defteri](docs/measurements/v230-2026-12-03/SUMMARY.md))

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

    subgraph Cpp["C++ / CUDA Hesaplama Düzlemi (llama-server + libargus)"]
        S["llama-server (5bacb7c + argus.patch)<br/>Açık Kapanış · Native VoC · Dynamic K · Multi-LoRA"]
        K["libargus Çekirdekleri<br/>P3 Async DMA (MoE) · K1/S1 Katmanlı KV · Dense+MoE Dynamic RAM<br/>Hetero Overlap · Level-1/2 Dense+MoE Profiler"]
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

[`integrations/llama.cpp/argus.patch`](integrations/llama.cpp/argus.patch) yamasını sabit `llama.cpp` `5bacb7c868a2bc98682de15f447fc1ce17c9c49c` sürümüne uygulayın:

```bash
git -C /path/to/llama.cpp apply /path/to/argus/integrations/llama.cpp/argus.patch
cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build-cuda \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" \
  -DGGML_NATIVE=ON -DARGUS_CORE_DIR=/path/to/argus/argus_cache/csrc
cmake --build /path/to/llama.cpp/build-cuda --target llama-server -j"$(nproc)"
```

### 3. Tanıla, Planla, Kalibre Et ve Başlat

```bash
argus doctor                                  # CPU topolojisi, root-port PCIe tavanı, GPU'lar, PSI ve kalibrasyon
argus inspect model.gguf                      # Bileşimsel ModelCapabilities analizi
argus plan --model model.gguf                 # Analitik Safe yerleşim planı
argus tune --model model.gguf --mode fast     # Kalite-koruyucu DDR/PCIe + aday kalibrasyonu -> calibration_store.json
argus start --model model.gguf --wait         # argusd + gözetimli llama-server (hata durumunda rollback)
argus bench --check-parity                    # Mimariye duyarlı chat/embedding/MoE benchmark + greedy parity
argus status --waybar                         # Saf Rust Waybar JSON çıktısı (D3cold korumalı, sıfır Python/jq)
argus chat                                    # İnteraktif terminal sohbeti
argus web                                     # Gömülü sade WebUI'ı aç (http://127.0.0.1:8090)
```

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

## Lisans

Apache 2.0 — bkz. [LICENSE](LICENSE).
