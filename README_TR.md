<div align="center">

# ARGUS

**4 GB tüketici GPU'sunda 26B–35B Mixture-of-Experts LLM'leri 23–52 tok/s hızında çalıştırın.**

**Yerel Rust kontrol düzlemi**, `llama.cpp` için **C++/CUDA `libargus` çekirdekleri**, **gömülü sade Ollama tarzı WebUI** ve **sıfır bağımlılıklı Python SDK** ile donanım-farkında adaptif MoE inference motoru.

[![Rust Control Plane CI](https://github.com/Zwannfrederick/argus/actions/workflows/rust.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/rust.yml)
[![Packaging & Patch Build](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/argus-cache.svg)](https://pypi.org/project/argus-cache/)

[English](README.md) · [Mimari](docs/architecture.md) · [OpenAI Uyumluluğu](docs/openai-compatibility.md) · [Geçiş Rehberi (v2.2)](docs/MIGRATION_v2.2.md) · [Ölçümler (v2.2.1)](docs/measurements/v221-2026-12-03/README.md) · [Sürüm Geçmişi](CHANGELOG.md)

</div>

---

## ARGUS Nedir?

**Gemma 4 26B A4B** ve **Qwen 3.6 35B A3B** gibi seyrek Mixture-of-Experts (MoE) modelleri token başına parametrelerinin yalnızca küçük bir bölümünü kullanır; ancak standart çalışma zamanları 4–8 GB tüketici GPU'larında PCIe prefill darboğazı, KV-cache OOM ve uyumsuz CPU/GPU zamanlaması yüzünden kilitlenir.

**ARGUS**, sıradan bir tüketici dizüstü veya masaüstü GPU'sunu hızlı ve öngörülebilir bir yerel MoE çalışma zamanına dönüştürür:

- **Çalışma anında sıfır Python zorunluluğu:** Daemon (`argusd`, ~12 MiB RSS), CLI (`argus` + native `bench`/`profile`/`replay`), VRAM/RAM planlayıcı, OpenAI `/v1/*` gateway ([`docs/openai-compatibility.md`](docs/openai-compatibility.md) matrisi kapsamında), NVML telemetri ve sade sohbet WebUI'ı tamamen native Rust ikilileri olarak çalışır (Python'suz `PATH` ortamında doğrulandı; Python hiç kurulmamış taze işletim sistemi imajı henüz ayrıca test edilmedi).
- **CPU/GPU Expert Orkestrasyonu:** VRAM/RAM bütçesini otomatik planlar (`balanced`, `decode`, `prefill`, `coexist`), attention ve paylaşılan katmanları GPU'da tutar, prefill sırasında host MoE katmanlarını çift tamponlu asenkron PCIe DMA ile aktarır (varsayılan ON coalescing, kalibrasyonsuz güvenli fallback ve opsiyonel fingerprint anahtarlı `p3_profiles.json` ile) ve CPU MoE decode aşamasını oran-kapılı `Q4_0_8x8` / `Q4_K_8x8` `CPU_REPACK` + heterojen GPU/CPU örtüşmesiyle hızlandırır.
- **İstek Bazında Adaptif Hesaplama:** Modeli yeniden yüklemeden aktif uzman sayısını (`K=2`, `K=4`, `K=8`, katman bazlı kum saati profili veya `llama-server` içi native C++ **Value-of-Compute (VoC)** otomatik yönlendirme) seçin.
- **Güvenli Multi-LoRA ve Üretim Korumaları:** Tensor boyutu ve taban model parmak izi doğrulamalı LoRA hot-swap, istek bazlı LoRA izolasyonu, LoRA/K değişiminde otomatik KV sıfırlama, `0600` geçici `backend.key` ile doğrudan `llama-server` bypass engeli (`401`), `argus start --wait` başlatma rollback'i, backend çökme kurtarma ve D3cold korumalı GPU telemetrisi.

---

## Tek Bakışta Performans

**Yalnızca** standart bir tüketici dizüstü bilgisayarında ölçüldü (**RTX 3050 Ti 4 GB VRAM** + **Intel i5-11300H** + **32 GiB DDR4**, `ctx = 32,768`, `KV = q4_0`, uçtan uca Rust `argusd` üzerinden). `>=8 GiB` GPU'lar (L40S, GB10 vb.) ve unified-memory sistemleri henüz **test edilmemiştir** (`[TEST EDİLMEDİ]`); bu donanımlar için performans iddiası yapılmaz.

### `v2.2.1` Kontrollü A/B/A Özeti ([tam ölçüm defteri](docs/measurements/v221-2026-12-03/README.md))
- **P3 Adaptif Prefill (`430–3,661` token, `K=8/4/2`):**
  - *Out-of-box (kalibrasyonsuz temiz kurulum, `p3_profiles.json` yok):* Varsayılan ON `ARGUS_P3_COALESCE=1` ve güvenli fallback (`CPU_REPACK` `512` tok, `mmap` `256` tok) çift geçişli DMA'yı kaldırır (`>=512` token'da `~1.7×–1.9×`).
  - *Yerel fingerprint kalibrasyonu (`~/.argus_runtime/p3_profiles.json`) ile:* Gemma 4 26B `Q4_0` üzerinde **`1.01×–2.10×`**, Qwen 3.6 35B `Q4_K_S` üzerinde **`1.06×–3.44×`** (ölçülen 24/24 nokta).
- **Decode A/B/A (`128`-token prompt, `64`-token üretim, `argusd` OpenAI SSE):**
  - Gemma 4 26B `Q4_0`: **`20.92 / 32.91 / 44.85 tok/s`** (`K=8/4/2`, `2,756 MiB` pik VRAM; `45.5°C → 60.5°C` soğuk-başlangıç farkıyla `A_avg`'ye göre `-4.30% / -2.11% / -2.58%`).
  - Qwen 3.6 35B `Q4_K_S`: **`25.34 / 38.03 / 47.36 tok/s`** (`K=8/4/2`, `2,494 MiB` pik VRAM; `A_avg`'ye göre `-1.12% / -0.26% / -2.00%`).
  - Tarihsel `v2.2.0` tek-koşu soğuk tavan (`53ba951`): Gemma 4 `23.4 / 36.9 / 50.0 tok/s`, Qwen 3.6 `29.5 / 41.9 / 52.2 tok/s` ([v2.2.0 raporu](docs/measurements/v220-2026-12-02/README.md)).
- **64K Uzun Bağlam & Parity:** Her iki modelde `65,536/65,536` (`%100`) `S1` GPU KV aynası, `0` OOM; Gemma 4 2×2 P3 `repack` vs `mmap` parity farkı `0.000000` (136/136 token).
- **Kapalı-Mod Kapısı:** Canlı masaüstü termal drift (`80–81.4°C`, `-8.5% / -11.7%`) nedeniyle `<1.5%` enstrümantasyon pertürbasyon kapısı **`NOISE_LIMITED_CANNOT_PROVE_1_5PCT`** durumundadır.

---

## Mimari

```mermaid
flowchart LR
    UI["Gömülü Sade WebUI<br/>(HTML/JS, XSS korumalı)"] --> D
    CLI["argus CLI<br/>(13 komut + chat + doctor)"] --> D
    SDK["Python SDK<br/>(argus_cache.ArgusClient, stdlib)"] --> D

    subgraph Rust["Rust Kontrol Düzlemi (~12 MiB RSS, Sıfır Python)"]
        D["argusd (Axum HTTP/SSE)<br/>Kuyruk · İptal · LoRA İzolasyonu · Rollback"]
        C["argus-core<br/>GGUF Parser · VRAM/RAM Planlayıcı · NVML/sysfs Telemetri"]
        D --- C
    end

    D <-->|"HTTP / SSE (Sıfır-FFI sınırı)"| S

    subgraph Cpp["C++ / CUDA Hesaplama Düzlemi (llama-server + libargus)"]
        S["llama-server (5bacb7c + argus.patch)<br/>Native C++ VoC · Dynamic K · Multi-LoRA"]
        K["libargus Çekirdekleri<br/>P3 2-Thread Async DMA · Q4_0/Q4_K Un-Repack<br/>K1/S1 Katmanlı KV · GPU Hadamard · Hetero Overlap"]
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
```

Veya doğrudan Cargo ile derleyin:

```bash
cargo build --manifest-path rust/Cargo.toml --release
# rust/target/release/argusd (~7.5 MB) ve rust/target/release/argus (~4.8 MB) üretilir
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

### 3. Tanıla, Başlat ve Sohbet Et

```bash
argus doctor                  # CUDA/NVML, CPU SIMD, RAM/VRAM, backend ve konfigürasyon denetimi
argus plan --model model.gguf # Adaptif VRAM/RAM ve P3 planını önizle
argus start                   # argusd + gözetimli llama-server servisini başlat
argus chat                    # İnteraktif terminal sohbeti (/k, /lora, /model, /stats)
argus web                     # Gömülü sade WebUI'ı aç (http://127.0.0.1:8090)
```

### İnce Python SDK (Opsiyonel)

```bash
pip install argus-cache
```

```python
from argus_cache import ArgusClient

client = ArgusClient("http://127.0.0.1:8090")
print(client.status()["vram"])

for event in client.chat_stream(
    [{"role": "user", "content": "Seyrek MoE yönlendirmesini 3 maddede özetle."}],
    routing="auto",   # "auto" (Native VoC) | "fast" (K=2) | "balanced" (K=4) | "deep" (K=8) | "hourglass"
):
    if event.event == "token":
        print(event.data["text"], end="", flush=True)
```

---

## Temel Özellikler

| Alan | Yetenekler |
|---|---|
| **Adaptif Bellek Planlayıcı** | 4 VRAM profili (`balanced`, `decode`, `prefill`, `coexist`), bağlı embedding hesabı, `-nkvo` ortak P3/KV arenası, oran-kapılı `Q4_0` ve `Q4_K` `CPU_REPACK` (`>=%80` repack uyumlu MoE baytı + çalışma anı AVX2/AVX-512/NEON + `>=6 GiB` boş RAM koruması) ve elastik host RAM watchdog. |
| **Hızlı PCIe Prefill (P3)** | Çift tamponlu asenkron DMA (`2 × 2 MiB` pinned bounce ring), 2-thread paralel `Q4_0_8x8` / `Q4_K_8x8` / `Q4_K_8x4` un-repack, kooperatif Copy-Engine yield ve `0 MiB` boşta VRAM maliyeti (`slot[1]` sadece prefill anında kiralanır). |
| **Dinamik Hesaplama ve Native VoC** | İstek bazlı `moe_top_k`, katman bazlı `moe_top_k_layers`, `llama-server` içi sıfır-bağımlılıklı C++ Native VoC (`--argus-voc-dir` / `ARGUS_VOC_DIR`, [Gemma-4-26B-A4B-QAT-KAT-v1](https://huggingface.co/ZwannFrederick/Gemma-4-26B-A4B-QAT-KAT-v1) uyumlu) ve deneysel opt-in `dynamic_k_policy` (`post_think` / `confidence`, varsayılan KAPALI). |
| **Multi-LoRA ve Güvenlik** | GGUF tensor boyutu + taban model parmak izi uyumluluk doğrulaması, istek bazlı LoRA izolasyonu, LoRA/K değişiminde otomatik KV sıfırlama, sınırlı istek kuyruğu ve akış iptali, başarısız model geçişinde rollback ve varsayılan `localhost` bağlaması. |
| **Donanım Telemetrisi ve CLI** | D3cold korumalı çoklu-GPU `sysfs` → dinamik `libnvidia-ml.so.1` NVML → `nvidia-smi` → CPU-only fallback. `--json` destekli 13 native CLI komutu (`start`, `stop`, `restart`, `status`, `plan`, `chat`, `web`, `list`, `ps`, `inspect`, `logs`, `doctor`, `version`). |
| **Gömülü Sade WebUI** | Doğrudan `argusd` içine gömülü (ayrı web sunucusu gerekmez): model/profil/K/LoRA seçimi, görsel girdi, durdur ve yeniden üret, XSS korumalı Markdown + kod kopyalama, Markdown dışa aktarım, kompakt donanım/profiler çekmecesi ve kota-güvenli sohbet geçmişi. |

---

## Lisans

Apache 2.0 — bkz. [LICENSE](LICENSE).
