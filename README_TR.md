<div align="center">

<img src="assets/branding/zwaan.png" width="160" alt="Zwaan Inference kuğu maskotu">

# Zwaan Inference

**Rust, C++ ve CUDA ile geliştirilmiş donanıma uyarlanabilir LLM çıkarım motoru — yerel GGUF yürütme ve heterojen bellek yönetimi.**

[![CI](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml)
[![Lisans: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Sürüm](https://img.shields.io/github/v/release/zwaan-labs/zwaan-inference?include_prereleases)](https://github.com/zwaan-labs/zwaan-inference/releases)
[![C99 ABI](https://img.shields.io/badge/C%20ABI-v1%20(libllama%20yok)-0a1633.svg)](include/zwaan_engine.h)

[Neden Zwaan?](#neden-zwaan) · [Hızlı Başlangıç](#hızlı-başlangıç) · [Donanım Matrisi](#donanım-destek-matrisi) · [Performans](#performans-özeti) · [Mimari](#mimari) · [Dokümantasyon](#dokümantasyon) · [Yol Haritası](#yol-haritası) · [English](README.md)

</div>

---

> **Geçiş Notu (ARGUS -> Zwaan Inference):** Önceki adıyla **ARGUS**, artık [Zwaan Labs](https://github.com/zwaan-labs) organizasyonu altında **Zwaan Inference** olarak geliştirilmektedir. Geçiş sürecinde eski `argus` / `argusd` ikili dosyaları, `ARGUS_*` ortam değişkenleri, `~/.argus_runtime` dizini ve `argus_cache` Python içe aktarımları korunur. Ayrıntılar: [ARGUS'tan Geçiş Rehberi](docs/development/migration-from-argus.md).

## Neden Zwaan?

Tüketici sınıfı ekran kartları (4–8 GB VRAM), kolayca sığan küçük modeller ile PCIe darboğazına veya OOM hatasına takılan büyük MoE / uzun bağlamlı modeller arasında sıkışır. Zwaan üç somut mühendislik problemine odaklanır:

- **Dinamik donanım farkındalıklı planlama:** Bellek ayırmadan önce GGUF meta verisini, fiziksel GPU topolojisini (CUDA/Vulkan arası PCI bus tekilleştirme), sistem RAM'ini, swap, cgroup limitlerini ve Linux PSI metriklerini okur; sığmayacak planları yükleme ortasında çökmek yerine gerekçeli bütçe raporuyla reddeder.
- **Yerel (native) yürütme kontrolü:** Kendi C99 ABI'sine ([`include/zwaan_engine.h`](include/zwaan_engine.h)), GGUF yükleyicisine, buffer pool'una, KV önbelleğine, BPE tokenizer'ına ve yürütme yaşam döngüsüne sahiptir; desteklenen modellerde `libllama` bağımlılığı olmadan doğrudan GGML hesaplama altyapısı üzerinde çalışır.
- **Düşük VRAM heterojen bellek optimizasyonları:** Kısıtlı VRAM'li GPU'larda büyük MoE modelleri için katman öncelikli çift tamponlu prefill (P3), dinamik RAM residency kontrolü ve kademeli host/GPU KV yerleşimi sunar.

## Hızlı Başlangıç

### 1. Rust CLI ve Daemon Derleme (`zwaan`, `zwaand`)

```bash
git clone https://github.com/zwaan-labs/zwaan-inference.git
cd zwaan-inference
cargo build --manifest-path rust/Cargo.toml --release --bins
```

`~/.local/bin` kurulumu için (eski `argus`/`argusd` takma adları için `--with-legacy-aliases` ekleyin):

```bash
./scripts/install_zwaan.sh
```

### 2. GGUF Model İnceleme ve Donanım Planı Önizleme

```bash
zwaan plan --model /yol/model.gguf
```

### 3. Yerel In-Process Çalıştırma (`libllama` Yok, Qwen2 Dense)

`libzwaan_native_{core,runtime,engine}.so` kütüphanelerini derledikten sonra ([Kaynaktan Derleme](docs/installation/building-from-source.md)):

```bash
zwaan chat --engine inprocess --engine-backend native --model /yol/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

### 4. OpenAI Uyumlu Daemon Başlatma (`zwaand`)

```bash
zwaan start --model /yol/model.gguf --num-ctx auto
```

Sıfır dış bağımlılıklı Python SDK kullanımı:

```python
from zwaan import ZwaanClient

client = ZwaanClient("http://127.0.0.1:8090")
for ev in client.chat_stream([{"role": "user", "content": "KV önbellek sayfalama mantığını 3 cümlede açıkla."}]):
    if ev.event == "token":
        print(ev.data["text"], end="", flush=True)
```

## Desteklenen Mimariler

| Mimari / Aile | Yerel Motor (`libzwaan_native_engine`) | Referans Adaptör (`llama.cpp` geçiş) | Notlar |
| --- | --- | --- | --- |
| **Qwen2 Dense** (`F16`, `Q4_0`, `Q4_K_M`) | **Destekleniyor (`VERIFIED`)** | Destekleniyor | İlk yerel dikey dilim; `Qwen2.5-0.5B-Instruct` üzerinde bit-birebir doğrulandı |
| **Gemma 4 Dense / MoE** (`26B`, `E4B`) | Planlandı (G4+) | **Destekleniyor (`VERIFIED`)** | P3 katman öncelikli prefill ve S1/K1 KV kademeleri dahil |
| **Qwen4 Hibrit MoE** (`35B-A3B`, DeltaNet + QSA + PLE) | Planlandı (G4+) | **Destekleniyor (`VERIFIED`)** | Tembel PLE tabloları + QSA GPU indeksleyici; Qwen4 oto-P3 isteğe bağlı |
| **Genel Dense / MoE / SSM / Embedding GGUF** | Planlandı (G4+) | Destekleniyor | Geçiş süresince referans adaptör üzerinden geniş GGUF kapsamı |

> Yerel yürütme hiçbir zaman sessizce referans backend'e düşmez. Desteklenmeyen mimariler açık hata mesajıyla `ZWAAN_STATUS_UNSUPPORTED` döndürür.

## Donanım Destek Matrisi

| Donanım / Backend | Durum | Doğrulama Kapsamı |
| --- | --- | --- |
| **NVIDIA CUDA (RTX 3050 Ti 4 GB, SM 8.6)** | **Destekleniyor (`VERIFIED`)** | Ana test GPU'su; yerel Qwen2 + referans Gemma-4 / Qwen4 |
| **NVIDIA CUDA (T4 / L4 / A100)** | **Destekleniyor (`VERIFIED`)** | Referans backend ve Colab profilleme koşuları ile doğrulandı |
| **CPU x86_64 (Linux, AVX2)** | **Destekleniyor (`VERIFIED`)** | Yerel GGUF yükleyici, tokenizer, Qwen2 CPU yürütme, Rust CI |
| **Intel Dahili GPU (Vulkan UMA)** | **Deneysel (keşif `VERIFIED`)** | UMA sınıflandırma ve PCI tekilleştirme doğrulandı; P3/S1 RAM->RAM kopyaları kapalı |
| **AMD ROCm / HIP** | **Yalnızca derleme (donanımda `NOT TESTED`)** | HIP uyumluluk katmanı derleniyor; fiziksel donanım doğrulaması bekleniyor |
| **NVIDIA Blackwell (SM 10.0/12.0)** | **`NOT TESTED`** | Henüz fiziksel donanım erişimi yok |
| **Apple Silicon (Metal)** | **`NOT TESTED`** | Backend türü tanımlı; macOS/Metal henüz test edilmedi |

Ayrıntılar: [Donanım Uyumluluk Matrisi](docs/hardware/compatibility.md).

## Performans Özeti

Zwaan; **Yerel Motor**, **Yamalı Referans Motor** ve **Ham Upstream `llama.cpp`** sonuçlarını birbirine karıştırmadan, soğuk ve sıcak önbellek koşullarını ayrı raporlar. Aşağıdaki ölçümlerin tamamı **RTX 3050 Ti Laptop GPU (4 GB VRAM, SM 8.6), 32 GiB RAM, Linux x86_64** üzerinde alınmıştır.

### 1. Yerel Motor vs. Ham Upstream `llama.cpp` (`1579b02`) — `Qwen2.5-0.5B-Instruct` (`VERIFIED`)

Eşleştirilmiş 3 kollu karşılaştırma (`ngl=99`, `F16` KV, `256` prompt / `64` decode token, kol başına 3 tekrar). Ham veri: [`p0_baseline_matched.json`](docs/measurements/g3p-perf-sprint/p0_baseline_matched.json).

| İş Yükü (Önbellek Durumu) | Metrik | Ham `llama.cpp` | Yamalı Referans | Zwaan Yerel (`0` `libllama`) |
| --- | --- | ---: | ---: | ---: |
| `Q4_0` `256p/64d` (sıcak) | Model yükleme (medyan) | `1.509,7 ms` | `1.474,4 ms` | **`255,6 ms`** (`5,9×`) |
| `Q4_0` `256p/64d` (sıcak) | Prefill / Decode | `6.563,9` / `279,6 tok/s` | `6.374,4` / `289,7 tok/s` | **`6.609,5`** / **`284,5 tok/s`** |
| `Q4_K_M` `256p/64d` (sıcak) | Model yükleme (medyan) | `1.453,3 ms` | `586,7 ms` | **`310,9 ms`** (`4,7×`) |
| `Q4_K_M` `256p/64d` (sıcak) | Prefill / Decode | `3.652,7` / `256,8 tok/s` | `3.103,3` / `251,4 tok/s` | `3.192,3` / `247,8 tok/s` |
| `Q4_K_M` `256p/64d` (**soğuk** disk) | Yükleme / Prefill | `1.610,3 ms` / `3.001,3 tok/s` | `1.501,6 ms` / `2.393,8 tok/s` | `1.461,7 ms` / `1.188,4 tok/s` |

*Kapsam açıklaması:* Bu yerel sonuçlar **yalnızca `Qwen2.5-0.5B-Instruct`** için geçerlidir (`801/801` ara aşama ve `72/72` KV katmanı `0.00e+00` bit-birebir, `22/22` tokenizer eşliği; bkz. [`g3-final-report.md`](docs/measurements/g3-native-inference/g3-final-report.md)). Sıcak yükleme hızlanması soğuk disk okumasına birebir yansımaz; soğuk prefill ve `Q4_K_M` iyileştirmeleri G3-P sprintinde sürmektedir.

### 2. Düşük VRAM Heterojen MoE Prefill (Yamalı Referans Motor — Aynı İkili A/B, `VERIFIED`)

Bu ölçümler **aynı yamalı referans ikilisi üzerinde P3 KAPALI (batch-major) vs. P3 AÇIK (layer-major)** karşılaştırmasıdır; ham upstream `llama.cpp` karşılaştırması **değildir**. Ham rapor: [`g0-paired-verification.md`](docs/measurements/g0-correctness-and-safety/g0-paired-verification.md).

| Model ve Yapılandırma (4 GB VRAM) | Önbellek | P3 KAPALI (Batch-Major) | P3 AÇIK (Layer-Major Oto) | Sıcak Decode | Tepe VRAM | Doğruluk |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Gemma-4-26B` `Q4_0`, `32K Q8_0` KV, `7.466p` | Sıcak | `115,52 s` (`64,7 tok/s`) | **`10,44 s`** (`715,7 tok/s`, **`11,07×`**) | `19,76–20,97 tok/s` | `2.924 MiB` | `5/5` hash eşliği |
| `Qwen4-35B-A3B` `Q4_K_M`, `16K Q8_0` GPU KV, `7.390p` | Sıcak | `59,17 s` (`125,0 tok/s`) | **`21,62 s`**\* (`342,0 tok/s`, **`2,74×`**) | `18,52–19,66 tok/s` | `3.594 MiB` | `7/7` hash eşliği |
| `Qwen4-35B-A3B` `Q4_K_M`, `16K Q8_0` GPU KV, `7.390p` | **Soğuk** | `78,23 s` (`94,5 tok/s`) | **`42,23 s`** (`175,1 tok/s`, **`1,85×`**) | `21,10 tok/s` | `3.594 MiB` | Birebir eşlik |

*\*Sıcak Qwen4 P3 koşularından 1/3'ü masaüstü swap olayı (`+445,9 MiB` swap artışı) nedeniyle `35,62 s` aykırı değer vermiştir; dar RAM stres testleri tamamlanana kadar Qwen4 P3 isteğe bağlı kalır.*

## Mimari

```mermaid
flowchart TD
    subgraph Consumers["Kullanıcı Arayüzleri"]
        CLI["zwaan CLI"]
        DAEMON["zwaand Daemon (OpenAI /v1/* + SSE)"]
        PY["zwaan Python SDK (yalnızca stdlib)"]
        CABI["C99 Açık ABI (include/zwaan_engine.h)"]
    end

    subgraph ControlPlane["Rust Kontrol Katmanı (rust/)"]
        HW["Donanım Keşfi (PCI tekilleştirme, VRAM/RAM/PSI/cgroup)"]
        PLAN["Yürütme ve Bellek Planlayıcı"]
        FFI["Güvenli RAII FFI Köprüsü (Send + !Sync)"]
        HW --> PLAN --> FFI
    end

    subgraph NativeEngine["Zwaan Yerel Motoru (libllama YOK)"]
        NABI["libzwaan_native_engine.so (35 C ABI sembolü)"]
        NRT["libzwaan_native_runtime.so (Graf, KV, Tokenizer)"]
        NCORE["libzwaan_native_core.so (GGUF Yükleyici, BufferPool, Residency)"]
        NABI --> NRT --> NCORE
    end

    subgraph Reference["Geçici Referans Adaptör"]
        REF["libzwaan_engine.so / llama-server (Doğrulama Referansı)"]
    end

    subgraph Substrate["Değiştirilebilir Hesaplama Altyapısı"]
        GGML["libggml (CUDA / CPU / Vulkan / HIP)"]
    end

    CLI --> ControlPlane
    DAEMON --> ControlPlane
    PY --> DAEMON
    CABI --> NABI
    FFI -->|"--engine-backend native"| NABI
    FFI -.->|"--engine-backend reference"| REF
    NRT --> GGML
    NCORE --> GGML
    REF --> GGML
```

Ayrıntılar: [Mimari Genel Bakış](docs/architecture/overview.md) ve [Bellek Planlaması](docs/architecture/memory-planning.md).

## Yerel ve Referans Yürütme

Yürütme **taşıma biçimi** (`--engine subprocess|inprocess`) ile motor **implementasyonu** (`--engine-backend reference|native`) birbirinden tamamen ayrıdır:

| Mod | Bayraklar | `libllama` Kullanır mı? | Rol |
| --- | --- | --- | --- |
| **Yerel In-Process** | `--engine inprocess --engine-backend native` | **Hayır** (`readelf`/`ldd`/`nm` ile doğrulandı) | Bağımsız Zwaan motoru (şu an Qwen2 dense; G4+ ile genişleyecek) |
| **Referans In-Process** | `--engine inprocess --engine-backend reference` | Evet (`libzwaan_engine.so`) | Doğrudan C ABI geçiş yolu ve diferansiyel doğrulama |
| **Referans Subprocess** *(mevcut varsayılan)* | `--engine subprocess --engine-backend reference` | Evet (`llama-server`) | Yerel kapsam genişlerken tüm GGUF mimarileri için kararlı yol |

## Benchmark Metodolojisi

- Soğuk (temizlenmiş page cache) ve sıcak (RAM yerleşik page cache) koşular her zaman ayrı ölçülür ve raporlanır.
- Çoklu tekrarlarda medyan, aralık ve aykırı değerler gizlenmeden paylaşılır.
- Sayısal doğruluk (katman düzeyi fark, KV durumu, çıktı hash'i ve tokenizer eşliği) her performans iddiasının ön koşuludur.
- Ayrıntılar: [Benchmark Metodolojisi](docs/benchmarks/methodology.md) ve [`docs/measurements/`](docs/measurements/README.md).

## Kurulum ve Geliştirme

[Kaynaktan Derleme Rehberi](docs/installation/building-from-source.md) şunları kapsar:
- Yalnızca yerel derleme (`-DZWAAN_BUILD_REFERENCE=OFF`, `libllama` gerektirmez)
- Geçici referans backend derlemesi (sabitlenmiş `llama.cpp` revizyonu `1579b02545274244eb159d204218d8dfab37baf0`)
- Rust kontrol katmanı ve Python SDK geliştirici kurulumu (`pip install -e .`)
- Test çalıştırma: [Test Rehberi](docs/development/testing.md)

## Dokümantasyon

- [Hızlı Başlangıç](docs/getting-started/quickstart.md) · [Sorun Giderme](docs/getting-started/troubleshooting.md)
- [Kaynaktan Derleme](docs/installation/building-from-source.md)
- [Mimari Genel Bakış](docs/architecture/overview.md) · [Bellek Planlaması](docs/architecture/memory-planning.md)
- [C99 ABI Referansı](docs/api/c-abi.md)
- [Donanım Uyumluluğu](docs/hardware/compatibility.md)
- [Benchmark Metodolojisi](docs/benchmarks/methodology.md)
- [ARGUS'tan Geçiş](docs/development/migration-from-argus.md) · [v3.0.0 Sürüm Stratejisi](docs/roadmap/release-strategy-v3.md)
- [RFC Şablonu](docs/rfc/0000-template.md)

## Yol Haritası

- **G0–G3 (Tamamlandı):** Doğruluk/güvenlik kapıları, backend-bağımsız C99 ABI, yerel GGUF yükleyici ve buffer pool, Qwen2 dense (`F16`/`Q4_0`/`Q4_K_M`) üzerinde ilk `libllama`-bağımsız yerel çıkarım.
- **G3-P (Devam Ediyor):** Yerel prefill/decode performansını ham upstream `llama.cpp` düzeyine çekme ve kuantize KV kalitesi (Walsh-Hadamard rotasyonu).
- **G4 (Planlandı):** Yerel MoE ve hibrit mimari desteği (Gemma 4, Qwen4) ve yerel P3 katman öncelikli aktarım.
- **G5 (Planlandı):** Üretim derlemelerinden `llama.cpp` bağımlılığının tamamen çıkarılması.

*Gelecek Zwaan Labs ekosistem fikirleri* (henüz aktif repo değildir): `Feather` (quantization), `Wing` (donanım kernelleri), `Beak` (tokenization/sampling), `Nest` (model depolama), `Flock` (dağıtık çıkarım), `Pond` (benchmark), `Glide` (hafif sunum), `Cygnet` (uç cihazlar). Bileşenler yalnızca yeniden kullanım ve bakım maliyeti gerekçelendirdiğinde ayrılacaktır.

## Katkıda Bulunma

Katkılar, donanım raporları ve tekrarlanabilir benchmark'lar memnuniyetle karşılanır. Başlamadan önce [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) ve [GOVERNANCE.md](GOVERNANCE.md) belgelerini inceleyin.

Topluluk tartışmaları [GitHub Discussions](https://github.com/zwaan-labs/zwaan-inference/discussions) üzerinde yürütülür:
[Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports) ·
[Performance Research](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/performance-research) ·
[Architecture RFCs](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/architecture-rfcs) ·
[Contributor Coordination](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/contributor-coordination) ·
[Experimental Features](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/experimental-features) ·
[Roadmap](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/roadmap) ·
[Q&A](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/q-a).

## Teşekkürler

Zwaan Inference, değiştirilebilir hesaplama katmanı olarak [GGML](https://github.com/ggml-org/ggml) kullanır ve [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) formatını korur. [llama.cpp](https://github.com/ggml-org/llama.cpp), yerel geçiş sürecinde geçici referans implementasyon ve diferansiyel doğrulama aracı olarak kullanılmaktadır.

## Lisans

[Apache License 2.0](LICENSE) ile lisanslanmıştır.
