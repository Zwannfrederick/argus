<div align="center">

# ARGUS

**4 GB tüketici GPU'sunda 26B–35B Mixture-of-Experts LLM'leri 23–52 tok/s hızında çalıştırın.**

**Yerel Rust kontrol düzlemi**, `llama.cpp` için **C++/CUDA `libargus` çekirdekleri**, **gömülü sade Ollama tarzı WebUI** ve **sıfır bağımlılıklı Python SDK** ile donanım-farkında adaptif MoE inference motoru.

[![Rust Control Plane CI](https://github.com/Zwannfrederick/argus/actions/workflows/rust.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/rust.yml)
[![Packaging & Patch Build](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/argus-cache.svg)](https://pypi.org/project/argus-cache/)

[English](README.md) · [Mimari](docs/architecture.md) · [Geçiş Rehberi (v2.2)](docs/MIGRATION_v2.2.md) · [Ölçümler](docs/measurements/v220-2026-12-02/README.md) · [Sürüm Geçmişi](CHANGELOG.md)

</div>

---

## ARGUS Nedir?

**Gemma 4 26B A4B** ve **Qwen 3.6 35B A3B** gibi seyrek Mixture-of-Experts (MoE) modelleri token başına parametrelerinin yalnızca küçük bir bölümünü kullanır; ancak standart çalışma zamanları 4–8 GB tüketici GPU'larında PCIe prefill darboğazı, KV-cache OOM ve uyumsuz CPU/GPU zamanlaması yüzünden kilitlenir.

**ARGUS**, sıradan bir tüketici dizüstü veya masaüstü GPU'sunu hızlı ve öngörülebilir bir yerel MoE çalışma zamanına dönüştürür:

- **Çalışma anında sıfır Python zorunluluğu:** Daemon (`argusd`, ~12 MiB RSS), CLI (`argus`), VRAM/RAM planlayıcı, NVML telemetri ve sade sohbet WebUI'ı tamamen native Rust ikilileri olarak çalışır.
- **CPU/GPU Expert Orkestrasyonu:** VRAM/RAM bütçesini otomatik planlar (`balanced`, `decode`, `prefill`, `coexist`), attention ve paylaşılan katmanları GPU'da tutar, prefill sırasında host MoE katmanlarını çift tamponlu asenkron PCIe DMA ile aktarır ve CPU MoE decode aşamasını oran-kapılı `Q4_0_8x8` / `Q4_K_8x8` `CPU_REPACK` + heterojen GPU/CPU örtüşmesiyle hızlandırır.
- **İstek Bazında Adaptif Hesaplama:** Modeli yeniden yüklemeden aktif uzman sayısını (`K=2`, `K=4`, `K=8`, katman bazlı kum saati profili veya `llama-server` içi native C++ **Value-of-Compute (VoC)** otomatik yönlendirme) seçin.
- **Güvenli Multi-LoRA ve Üretim Korumaları:** Tensor boyutu ve taban model parmak izi doğrulamalı LoRA hot-swap, istek bazlı LoRA izolasyonu, LoRA/K değişiminde otomatik KV sıfırlama, backend çökme kurtarma, başarısız model geçişinde otomatik rollback ve D3cold korumalı GPU telemetrisi.

---

## Tek Bakışta Performans

Temiz kod ağacında (`53ba951`) standart bir tüketici dizüstü bilgisayarında ölçüldü (**RTX 3050 Ti 4 GB VRAM** + **Intel i5-11300H** + **32 GiB DDR4**, `ctx = 32,768`, `KV = q4_0`, uçtan uca Rust `argusd` üzerinden):

| Model | Aktif Uzmanlar (`K=8` / `K=4` / `K=2`) | Uzun Prefill (7K+ tok, P3 DMA) | Boşta / Pik VRAM | `argusd` RSS |
|---|---|---|---|---|
| **Gemma 4 26B A4B (`Q4_0`)** | **`23.4` / `36.9` / `50.0 tok/s`** | **`882.4 tok/s`** (7,769 tok) | `2,393 / 2,479 MiB` | `13.3 MiB` |
| **Qwen 3.6 35B A3B (`Q4_K_S`)** | **`29.5` / `41.9` / `52.2 tok/s`** | **`917.9 tok/s`** (7,019 tok) | `2,073 / 2,133 MiB` | `12.6 MiB` |

Öne çıkan diğer doğrulanmış ölçümler ([tam ölçüm defteri](docs/measurements/v220-2026-12-02/README.md)):
- **`Q4_K` `CPU_REPACK` (`Perf-2`):** Qwen 3.6 35B `Q4_K_S` üzerinde `K=8` decode **`+31.8%`** (`20.30 → 26.75 tok/s`), P3 GPU prefill un-repack **bit-exact** (`cos = 1.0000000000`, `max_abs_diff = 0.0`).
- **2-Thread Paralel P3 Un-Repack (`Perf-3`):** Ek VRAM harcamadan Gemma 4 `Q4_0` uzun bağlam prefill **`+5.2%`**, Qwen 3.6 `Q4_K_S` **`+2.2%`**.
- **64K / 128K Uzun Bağlam (`-nkvo`):** `K1`/`S1` katmanlı KV aynalarıyla stok host CPU attention'a kıyasla 64K'da **`6.6×`**, 128K'da **`6.0×`** daha hızlı decode.
- **Native C++ VoC (`Perf-4`):** `llama-server` içinde tek HTTP isteğiyle otomatik yönlendirme; kolay `K=2` turlarında **`%99.5` KV paylaşımı (`424/426`)**, `K=8 + thinking` eskalasyonunda sıfır `K=2` KV sızıntısı.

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
