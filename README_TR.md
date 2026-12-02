# ARGUS (`libargus` + ARGUS Studio)

**`llama.cpp` için otonom C++/CUDA KV-cache ve MoE bant genişliği orkestratörü; yerel masaüstü asistan yığını (ARGUS Studio, OS-First Hermes 2.0 ve Hyprland Hızlı Sor) ile birlikte.**

KV önbelleğini ve MoE uzman ağırlıklarını tek bir cihaza sabitlemek veya tüketici GPU'larında dakikalara varan soğuk prefill beklemek yerine `libargus`, belleği faz-paylaşımlı GPU VRAM / host RAM katmanları, dinamik RAM baskı denetimi ve diske kalıcı KV slotlarıyla yönetir — tüm optimizasyonları exact (kayıpsız) tutarak ve gerçek donanımda doğrulayarak.

**Durum: v1.0.0.** RTX 3050 Ti Laptop (4 GB VRAM, PCIe Gen3 x4, 4 çekirdekli Intel i5-11300H, 32 GiB RAM) üzerinde ölçülen sonuçlar:
- **Birleşik `llama.cpp-next` (`5bacb7c`) + `libargus` Motoru (`Qwen3.6-35B-A3B`, 64K `-nkvo -ctk q4_0 -ctv q4_0`):**
  Tek bir birleşik CUDA binary'si `qwen35moe`, `gemma4`, `inkling2_loop` ve yoğun (dense) modelleri çalıştırır. Aynı binary üzerinde `ARGUS_AUTO=1` + `ARGUS_P3_COALESCE=1`, 2,865 token'lık prefill'i `P3` katman-öncelikli yürütme (`498 MiB` faz-paylaşımlı arena) ile **`2.89×`** hızlandırır (`105.78 → 305.73 tok/s`, `27.09 s → 9.37 s`); decode'u `S1` GPU aynası (`65,536/65,536` hücre, `360 MiB` VRAM) + `ARGUS_HETERO_OVERLAP` ile **`2.45×`** hızlandırır (`8.50 → 20.83 tok/s`); aktif olmayan `1,521.9 MiB` GGUF sayfasını RAM'den geri kazanır ve kirli-ayna dosya-tabanlı slot geri yükleme sonrasında needle doğruluğunu eksiksiz korur ([v1.0 ölçümleri](docs/measurements/v100-2026-11-24/README.md)).
- **32K–128K Dolu Bağlamda 35B MoE (`Qwen3.6-35B-A3B` Q4_K_M, `--cpu-moe`):**
  Stock GPU KV'nin 64K ve 128K'da OOM olduğu noktada `libargus` (`S1` + `K1` + `P2`) **64K'da `6.6×`** (`12.31` vs `1.86 tok/s`) ve **128K'da `6.0×`** (`6.18` vs `1.02 tok/s`) daha hızlı decode sağlar; `P3` ise 32K/64K prefill süresini **`1.93× / 1.86×`** kısaltır ([M1](docs/measurements/v080-m1-2026-09-27/README.md), [P3](docs/measurements/v080-prefill-2026-09-28/README.md), [Heterojen](docs/measurements/v080-libargus-2026-10-27/hetero_architecture_report.md)).
- **Looped-MoE Öncelikli RAM Sabitleme + Kalıcı KV Slotları (`Inkling-2-Mini-Unbound-v2`, 32K + Vision):**
  `argus_dynamic_ram.cpp`, 3× tekrarlı loop-core katmanlarını RAM'de ilk sabitler ve son bırakır (`24/24L [loop-core]`, `784.3 MiB` GGUF sayfası geri kazanıldı, `2,496 / 4,096 MiB` VRAM). `SlotCacheManager` (`--slot-save-path`, 4 GiB LRU), sıcak önek geri yüklemesi (`56.4 ms`) ile Studio ilk tur süresini **`138.72 s` → `38.94 s` (`3.56×`, `-99.8 s`)** seviyesine, oturum dönüş prefill'ini ise **`66.8×`** daha az token'a (`2,620 → 27`, `58.6 ms` geri yükleme) indirir. Hermes 2.0 OS-First araçları Vision açmadan aktif pencere/seçili metni **`8.84 ms`**, panoyu **`0.94 ms`** içinde okur ([v1.0 ölçümleri](docs/measurements/v100-2026-11-24/README.md)).

[![packaging](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml/badge.svg)](https://github.com/Zwannfrederick/argus/actions/workflows/packaging.yml)

English documentation: [README.md](README.md)

---

## Bir bakışta durum

Her sayı kayıtlı bir koşuya veya gerileme durumunda kırılan bir teste dayanır. Ölçülmemiş alanlar açıkça **Ölçülmedi** olarak belirtilmiştir.

| İddia | Durum | Kanıt |
|---|---|---|
| Birleşik `llama.cpp-next` (`5bacb7c`) + `argus.patch`, tek CUDA binary'sinde `qwen35moe`, `gemma4`, `inkling2_loop` ve yoğun modelleri canlı `GET /props` `"argus"` telemetrisiyle çalıştırır | Kanıtlandı | [`integrations/llama.cpp/argus.patch`](integrations/llama.cpp/argus.patch), [`test_native_libargus.py`](tests/test_native_libargus.py) |
| `K1` exact gruplanmış SIMD CPU decode (`f32`/`f16`/`q8_0`/`q4_0`), `float64` referansına `2e-6` yakınlığında ve `{1,2,3,4,8}` iş parçacığında bit-özdeştir | Kanıtlandı (10 geometri, SIMD + skaler) | [`test_ggml_decode_attention.cpp`](tests/cpp/test_ggml_decode_attention.cpp) |
| `S1` bölünmüş decode (GPU `f16` ayna + CPU `K1`) ve `C1` karışık hassasiyetli write-through; `seq_rm`, `llama_state_set_data` ve kirli-ayna `llama_state_seq_load_file` (`POST /slots/0?action=restore`) boyunca tutarlıdır | Kanıtlandı (22 adımlı E2E + 64K Qwen3.6 canlı slot geri yükleme) | [`test_llama_kv_tiers.cpp`](tests/cpp/test_llama_kv_tiers.cpp), [`qwen36_unified_ab.json`](docs/measurements/v100-2026-11-24/qwen36_unified_ab.json) |
| Birleşik `Qwen3.6-35B-A3B` 64K (`-nkvo -ctk q4_0 -ctv q4_0`): `ARGUS_AUTO=1` vs stock `-nkvo` | Kanıtlandı: **`2.89×` prefill** (`305.73` vs `105.78 tok/s`), **`2.45×` decode** (`20.83` vs `8.50 tok/s`), slot restore sonrası needle korundu | [`v1.0 ölçümleri`](docs/measurements/v100-2026-11-24/README.md) |
| Stock GPU KV'nin OOM olduğu 64K & 128K dolu `Qwen3.6-35B-A3B` decode | Kanıtlandı: 64K'da **`6.6×`** (`12.31` vs `1.86 tok/s`), 128K'da **`6.0×`** (`6.18` vs `1.02 tok/s`); 128K canlı P3 prefill **Ölçülmedi** | [`M1 raporu`](docs/measurements/v080-m1-2026-09-27/README.md), [`P3 raporu`](docs/measurements/v080-prefill-2026-09-28/README.md) |
| `Inkling-2-Mini` (32K + Vision) looped-MoE öncelikli RAM sabitleme, kalıcı slot ve Hermes OS-First `<10 ms` bağlam | Kanıtlandı: **`3.56×` Turn-1** (`138.72 s → 38.94 s`), oturum dönüşünde **`66.8×` daha az prefill token** (`58.6 ms`), `8.84 ms` OS bağlamı | [`inkling2_slot_persistence.json`](docs/measurements/v100-2026-11-24/inkling2_slot_persistence.json) |
| Upstream `--moe-cache-mib` (PCIe Gen3 x4 üzerinde) | **Deneysel olarak reddedildi** (`1.70 tok/s` vs `9.5 tok/s` taban = `5.6×` daha yavaş decode; kapalı tutulur) | [`v1.0 ölçümleri`](docs/measurements/v100-2026-11-24/README.md) |
| Desteklenmeyen attention özellikleri veya `-np > 1` yükleme sırasında stock `llama.cpp` KV'ye düşer | Kanıtlandı | [`test_unsupported_model_falls_back_to_stock_kv_at_load`](tests/test_native_libargus.py) |
| `Gemma-4-26B-A4B` 32K–128K uçtan uca koşular ve 262K uzun bağlam hızı | **Ölçülmedi** | — |

---

## `llama.cpp`'yi `libargus` ile Derlemek

Sabitlenmiş `5bacb7c868a2bc98682de15f447fc1ce17c9c49c` commit'ine tek birleşik [`integrations/llama.cpp/argus.patch`](integrations/llama.cpp/argus.patch) yamasını uygulayın (ayrıntılar: [`integrations/llama.cpp/README.md`](integrations/llama.cpp/README.md)):

```bash
git -C /path/to/llama.cpp apply /path/to/ARGUS/integrations/llama.cpp/argus.patch
cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build-cuda \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" \
  -DGGML_NATIVE=ON -DARGUS_CORE_DIR=/path/to/ARGUS/argus_cache/csrc
cmake --build /path/to/llama.cpp/build-cuda --target llama-server -j"$(nproc)"
```

### Temel Yapılandırma (`argus_config.h`)

| Değişken | Değerler | Anlamı |
|---|---|---|
| `ARGUS_AUTO` | `1` / `on` / `0` / `off` | Otonom mod: `K1`, `S1` (`auto` VRAM aynası), `P2`, `P3`, `MADV_RANDOM`, `ARGUS_HETERO_SCHED` ve `ARGUS_HETERO_OVERLAP`'ı etkinleştirir. |
| `ARGUS_KV_CPU_ATTENTION` | `k1` / `stock` | Host KV (`-nkvo`) üzerinde exact gruplanmış SIMD CPU decode attention. |
| `ARGUS_KV_VRAM_BYTES` / `ARGUS_KV_VRAM_MARGIN` | `auto` veya bayt (`256 MiB` marj) | `S1` F16 GPU ayna bütçesi ve boş VRAM koruma payı. |
| `ARGUS_PREFILL` / `ARGUS_P3_COALESCE` | `layers`, `1` | `P3` katman-öncelikli MoE prefill ve checkpoint birleştirme. |
| `ARGUS_DYNAMIC_RAM` / `ARGUS_RAM_RESERVE_MIB` | `1` / `0`, `3456` MiB | 512 MiB histerezisli elastik MoE RAM yöneticisi ve looped-MoE çekirdek önceliklendirmesi. |

---

## Yerel Masaüstü Yığını: ARGUS Studio, Hermes 2.0 ve Hızlı Sor

| Bileşen | Port / Tetikleyici | Özellikler |
|---|---|---|
| `llama-server` (`ARGUS-next + libargus`) | `:8080` | OpenAI API, `--slot-save-path`, `--metrics`, `--sleep-idle-seconds`, otomatik `-nkvo` OOM koruması, `/props` `"argus"` telemetrisi |
| **ARGUS Studio** | `:8090` | 2 keskin mod (`⚡ Operatör & Asistan` + `🔬 Araştırma & Çalışma`), kalıcı KV slot yöneticisi, çok turlu Vision KV prefix istikrarı, Türkçe `ı`-duyarlı SQLite FTS5 BM25 sohbet araması, taranmış PDF OCR (`tur+eng`), Python sandbox içinde salt-okunur oturum dosyaları, Study Deck SQLite kalıcılığı, tek tık çalışma klasörü yer imleri, canlı VRAM/RAM/libargus/slot göstergeleri |
| **Hermes 2.0 (OS-First)** | `pc_system_context` | Vision açmadan `<10 ms` Hyprland aktif pencere, Wayland pano/seçili metin, SwayNC/Mako bildirimleri ve MPRIS medya kontrolü; GUI tıklamalarında adaptif frame-diff bekleme |
| **Global Hızlı Sor** | `scripts/argus_quick_ask.py --popup` | Rofi sorusu + canlı pencere/seçili metin/pano → yüzer `kitty` akış penceresi → `[c]` kopyala / `[s]` tam oturumu Studio'da aç |

Hyprland kısayolu (`~/.config/hypr/hyprland.conf` veya Lua yapılandırması):
```ini
bind = SUPER SHIFT, A, exec, /path/to/ARGUS/scripts/argus_waybar.sh quick-ask
```

---

## Doğrulama Paketleri

```bash
# 1. Python birim, Studio, adaptör ve hijyen testleri
.venv/bin/python -m pytest -q --ignore=tests/test_native_libargus.py

# 2. Yerel llama.cpp-next C++/CUDA kernel, slot-restore ve telemetri testleri
ARGUS_TEST_CUDA=1 \
ARGUS_LLAMA_CPP_DIR="$PWD/scratch/llama.cpp-next" \
ARGUS_LLAMA_BUILD=build-cuda \
ARGUS_TEST_GGUF="$PWD/scratch/models/stories15M.gguf" \
ARGUS_TEST_QUANT_GGUF="$PWD/scratch/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  .venv/bin/python -m pytest -v tests/test_native_libargus.py
```

## Bilinen Sınırlar

- **Tek KV akışı (`-np 1`):** Çoklu akış (`-np > 1`, birleşik önbellek olmadan) veya MLA/ALiBi/soft-capping/sink kullanan modeller yükleme sırasında stock `llama.cpp` KV'ye düşer.
- **S1 GPU başlık boyutları:** `d` $\in \{64, 128, 256, 512\}$; diğer boyutlar CPU `K1`'e düşer.
- **Tek test makinesi:** Ölçümler i5-11300H + RTX 3050 Ti Laptop (4 GB VRAM, PCIe Gen3 x4) üzerinde alınmıştır.

## Lisans

ARGUS, [Apache 2.0 Lisansı](LICENSE) altında lisanslanmıştır.
