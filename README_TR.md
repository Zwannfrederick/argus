# ARGUS (`libargus` + Adaptif MoE Çalışma Zamanı)

**Tüketici donanımı (4 GB VRAM + 32 GB RAM) için `llama.cpp` tabanlı donanım-farkında adaptif hesaplama & bellek optimizasyon motoru ve sade Ollama tarzı yerel sohbet arayüzü.**

ARGUS, yerel seyrek MoE çıkarımını dört net optimizasyon ekseninde çözer:
- **Compute:** istek başına (`moe_top_k`) ve katman başına (`moe_top_k_layers`) aktif uzman seçimi, düşünme bütçesi yönlendirmesi.
- **Memory:** esnek RAM bekçisi (`Dynamic RAM Watchdog`), GPU'ya taşınan GGUF sayfalarının OS önbelleğinden geri kazanımı ve kayıpsız `K1`/`S1`/`C1` kademeli KV önbelleği.
- **Bandwidth:** faz-paylaşımlı `P3` katman-öncelikli MoE prefill, GPU paylaşımlı-MLP ↔ CPU yönlendirmeli-MoE paralelleştirmesi (`qwen35moe`, `gemma4`) ve sıfır-ek-yüklü decode roofline profilleyici (`ARGUS_DECODE_PROFILE=1|2`).
- **Capability:** `preserve_kv` ile tek-geçişli `11 KB` VoC yönlendirme (`argus_cache/voc.py`) ve GGUF tensör/boyut doğrulamalı çoklu LoRA kaset hot-swap (`argus_cache/adapters/lora.py`, harici dizinler `ARGUS_LORA_DIRS` / `extra_dirs` üzerinden).

Uyumlu adaptif-hesaplama adaptörü ve VoC kapısı: **[ZwannFrederick/Gemma-4-26B-A4B-QAT-KAT-v1](https://huggingface.co/ZwannFrederick/Gemma-4-26B-A4B-QAT-KAT-v1)**.

İngilizce belge: [README.md](README.md) · Mimari: [docs/architecture.md](docs/architecture.md) · v2.1.0 Ölçümleri: [docs/measurements/v210-2026-12-02/README.md](docs/measurements/v210-2026-12-02/README.md)

---

## Doğrulanmış v2.x Sonuçları (RTX 3050 Ti 4 GB + 32 GiB DDR4)

| Yetenek | Ölçülen Kanıt (`gemma-4-26B_q4_0-it` + `gemma4_kat_v1` / Multi-LoRA) | Referans |
|---|---|---|
| **v2.1.0 Donanım Verimliliği (`8c5fd11`, temiz ağaç)** | GPU Hadamard `Q4_0` KV-rotasyonu bölünmeleri **`87 → 62`**'ye düşürür (`31` CPU / `31` GPU, **`30/30`** overlap); `CPU_REPACK` (`--load-mode none --no-host`) ile **`22.52 / 35.50 / 48.10 tok/s`** (`balanced -ncmoe 30`) ve **`23.28 / 37.18 / 49.17 tok/s`** (`decode -ncmoe 29`, `2,995 MiB` VRAM); çift tamponlu asenkron `P3` DMA (`ARGUS_P3_BUFFERS=2`) 4.766 tokende **`450.19 tok/s`** (`mmap`, **`1.33×`**) ve **`439.31 tok/s`** (`CPU_REPACK`, **`1.76×`**, `v2.0.1` `mmap p3buf=1`'e göre **`+%30.0`**) hızına ulaşır — **`12/12` birebir eşitlik** ve **0 MiB kalıcı boşta VRAM maliyeti** (`slot[1]` sadece prefill sırasında kiralanır ve anında serbest bırakılır); `--moe-cache-mib 512` (`152` split, `-%15..18` yavaşlama) ampirik olarak reddedildi | [v2.1.0 Ölçümleri](docs/measurements/v210-2026-12-02/README.md) |
| **v2.0.1 Decode Roofline Profilleyici & Çoklu LoRA (3 Kaset)** | `ARGUS_DECODE_PROFILE=1\|2` (`0` ring taşması, ortalama `+0.14%` ölçüm sapması): `K=8`'de CPU MoE `%72.6` (`41.08/56.60 ms`, `%92.4` `MUL_MAT_ID`, bariyer sadece `%2.1`); `K=2`'de GPU bekleyişi başa geçer (`11.33/24.45 ms`, `%46.4`); `overlap=1` teorik `3.63–3.65 ms` üst sınırın `%91–95`'ini gerçekleştirir; LoRA `+2.9 ms` GPU HW (`+1.65–1.81 ms` duvar saati, kalanı overlap'te gizli); 3 uyumluluk-doğrulanmış kaset **`2,525 MiB`** VRAM (`7.08 ms` hot-swap, çapraz LoRA `cache_n=0`, `A→B→A` ve eşzamanlı istek izolasyonu %100 birebir, 12 döngüde `+9.4 MiB` RSS / `+6 MiB` VRAM) | [v2.0.1 Ölçümleri](docs/measurements/v201-2026-12-02/README.md) |
| **Gemma 4 `ARGUS_HETERO_OVERLAP` (kayıpsız)** | **`K=8`: `16.95 → 19.43 tok/s` (`+14.6%`)**, **`K=4`: `26.23 → 29.05` (`+10.8%`)**, **`K=2`: `34.82 → 38.78` (`+11.4%`)** — tüm `K`'larda birebir greedy eşitliği (`true`) | [v2.0.0 Ölçümleri](docs/measurements/v200-2026-12-02/README.md) |
| **Tek-Geçişli `preserve_kv` VoC + `P3`** | 666 tokenlik istemde **`664/666` (`%99.7`) KV yeniden kullanımı**, toplam süre **`10.83s → 5.42s` (`2.00×`)**, `K` yükseltmede `cache_n=0` (sıfır KV sızıntısı); `P3` `--embeddings` altında birebir (`cos=1.000000`) | [v2.0.0 Ölçümleri](docs/measurements/v200-2026-12-02/README.md) |
| **Katman Profili (`4/8/4` Kum Saati) & Bellek** | **`23.20 tok/s` (`K=8`'e göre `+19.4%`)**, 4/4 matematik (`23.44 tok/s`); `ARGUS_AUTO=1` **`2,445 / 4,096 MiB` VRAM**, `30/30` katman RAM'de sabit + `923 MiB` geri kazanım | [v2.0.0 Ölçümleri](docs/measurements/v200-2026-12-02/README.md) |

---

## Hızlı Başlangıç

### 1. `libargus` ile `llama-server` Derleme

[`integrations/llama.cpp/argus.patch`](integrations/llama.cpp/argus.patch) yamasını sabitli `5bacb7c868a2bc98682de15f447fc1ce17c9c49c` revizyonuna uygulayın:

```bash
git -C /path/to/llama.cpp apply /path/to/ARGUS/integrations/llama.cpp/argus.patch
cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build-cuda \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" \
  -DGGML_NATIVE=ON -DARGUS_CORE_DIR=/path/to/ARGUS/argus_cache/csrc
cmake --build /path/to/llama.cpp/build-cuda --target llama-server -j"$(nproc)"
```

### 2. Gemma 4 26B QAT + KAT-LoRA v1 + Tek-Geçişli VoC (4 GB VRAM)

```bash
ARGUS_AUTO=1 ARGUS_P3_COALESCE=1 ./llama-server \
  -m gemma-4-26B_q4_0-it.gguf \
  --lora gemma4_kat_v1.gguf \
  --mmproj mmproj-gemma-4-26B-BF16.gguf --no-mmproj-offload \
  -c 32768 -ngl 99 -ncmoe 30 -fa on -nkvo -ctk q4_0 -ctv q4_0 \
  -np 1 -t 4 -tb 6 -b 512 -ub 512 --load-mode mmap --no-warmup \
  --embeddings --pooling last --port 8080
```

### 3. Sade Sohbet Arayüzü ve CLI

```bash
# Sade Ollama tarzı sohbet arayüzü (http://127.0.0.1:8090)
python -m argus_cache.webui.server --upstream http://127.0.0.1:8080/v1 --port 8090

# Servis yönetimi ve VoC destekli terminal sohbet
./scripts/argus_ctl.sh start
./scripts/argus_ctl.sh status
./scripts/argus_ctl.sh chat --voc
```

---

## Doğrulama

```bash
# Python runtime, VoC, sade WebUI & paketleme testleri
.venv/bin/python -m pytest -q --ignore=tests/test_native_libargus.py

# Yerel C++/CUDA çekirdek, slot-restore & /props telemetri testleri
ARGUS_TEST_CUDA=1 \
ARGUS_LLAMA_CPP_DIR="$PWD/scratch/llama.cpp-next" \
ARGUS_LLAMA_BUILD=build-cuda \
ARGUS_TEST_GGUF="$PWD/scratch/models/stories15M.gguf" \
ARGUS_TEST_QUANT_GGUF="$PWD/scratch/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  .venv/bin/python -m pytest -v tests/test_native_libargus.py

# Gemma 4 26B QAT donanım A/B benchmark & decode roofline profilleyici (VRAM korumalı)
.venv/bin/python benchmarks/bench_argus.py --voc-dir /yol/voc --lora-dir /yol/loras
.venv/bin/python benchmarks/profile_decode.py --lora-dir /yol/loras
```

## Lisans

Apache 2.0 — [LICENSE](LICENSE).
