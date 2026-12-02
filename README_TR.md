# ARGUS (`libargus` + Adaptif MoE Çalışma Zamanı)

**Tüketici donanımı (4 GB VRAM + 32 GB RAM) için `llama.cpp` tabanlı donanım-farkında adaptif hesaplama & bellek optimizasyon motoru ve sade Ollama tarzı yerel sohbet arayüzü.**

ARGUS, yerel seyrek MoE çıkarımının asıl fiziksel darboğazı olan **DDR4 ve PCIe bant genişliğini** iki eksenden birden çözer:
1. **Bellek & Bant Genişliği Katmanı (`libargus`, C++/CUDA):** Faz-paylaşımlı `P3` katman-öncelikli MoE prefill, kayıpsız `S1/K1/C1` nicemlenmiş KV katmanları, GPU paylaşımlı-MLP ↔ CPU yönlendirmeli-MoE paralelleştirmesi (`qwen35moe` & `gemma4`) ve masaüstünü dondurmayan esnek RAM bekçisi (`Dynamic RAM Watchdog`).
2. **Adaptif Hesaplama Katmanı (`Gemma-4-26B-A4B-QAT-KAT-v1` + Tek-Geçişli `VoC` + Dinamik `moe_top_k`):** 128 uzmanlı DDR4 MoE'de performansı `-10..-19%` düşüren spekülatif çözümleme (MTP) yerine, tek çalışan `llama-server` üzerinde istek başına (`moe_top_k ∈ {2, 4, 8}`) ve katman başına (`moe_top_k_layers`) aktif uzman sayısını `11 KB` öz-denetimli VoC kapısıyla dinamik seçer; `preserve_kv` ile çift prefill'i kaldırır ve çoklu LoRA hot-swap destekler.

Resmi adaptif-hesaplama adaptörü ve VoC kapısı: **[ZwannFrederick/Gemma-4-26B-A4B-QAT-KAT-v1](https://huggingface.co/ZwannFrederick/Gemma-4-26B-A4B-QAT-KAT-v1)**.

İngilizce belge: [README.md](README.md) · Mimari: [docs/architecture.md](docs/architecture.md) · v2.0 Ölçümleri: [docs/measurements/v200-2026-12-02/README.md](docs/measurements/v200-2026-12-02/README.md)

---

## Doğrulanmış v2.0.0 Sonuçları (RTX 3050 Ti 4 GB + 32 GiB DDR4)

| Yetenek | Ölçülen Kanıt (`gemma-4-26B_q4_0-it` + `gemma4_kat_v1`) | Referans |
|---|---|---|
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

# Gemma 4 26B QAT + KAT-v1 donanım A/B benchmark
.venv/bin/python benchmarks/bench_argus.py
```

## Lisans

Apache 2.0 — [LICENSE](LICENSE).
