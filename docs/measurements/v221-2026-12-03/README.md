# ARGUS `v2.2.1` — Doğrulama, `v2.2.0` vs `v2.2.1` A/B/A Raporu ve Sürüm Kontrol Listesi

**Tarih:** 2026-12-03 · **Taban Sürüm:** `v2.2.0` (`92af153`) · **Hedef Sürüm:** `v2.2.1` (`e7e1d84` + bu rapor)  
**Test Donanımı (`[DOĞRULANDI]`):** NVIDIA GeForce RTX 3050 Ti Laptop GPU (`4 GiB VRAM`, sürücü `620.73.04`, PCIe Gen3 x4 `3.14 GB/s`) · Intel Core i5-11300H (`4P/8T`, AVX-512 VNNI) · `32 GiB DDR4` · Linux.  
**Çalışma Koşulu:** Canlı masaüstü; `benchmarks/quiet.sh` varsayılan müdahalesiz modda çalıştırıldı (`0` masaüstü/IDE süreci duraklatıldı). Daha büyük GPU'lar (`>=8 GiB`, L40S, GB10) ve unified-memory sistemleri bu aşamada **`[TEST EDİLMEDİ]`**.

> **Epistemik Etiketler:** `[DOĞRULANDI]` = bu donanımda doğrudan çalıştırılıp ölçülmüş veri · `[TAHMİN]` = duyarlılık aralığıyla modellenmiş projeksiyon · `[RED/KANITLI]` = ölçümle elenmiş özellik (`CUDA_GRAPH_EXT` varsayılan OFF) · `[TEST EDİLMEDİ]` = henüz fiziksel donanımda denenmemiş kapsam.

---

## 1. Paket Özeti ve Geri Alma (Rollback) Sınırları

Her paket kendi atomik commit sınırıyla uygulanmış ve doğrulanmıştır (`92af153..HEAD`):

| Paket | Commit | Kapsam Özeti | Rollback Sınırı |
|---|---|---|---|
| **Altyapı & Phase 4** | `10a161f`, `7ec761e`, `cf84327` | Yol haritası, kalıcı default-OFF `ARGUS_EXPERT_STATS` / `ARGUS_EXPERT_TRACE` / Level-2 `lm_head`+`logits_d2h`+`sample` sayaçları, 5-suite Phase 4 audit raporu (`docs/measurements/v22x-phase4-audit/`) | `git revert cf84327..10a161f` |
| **Paket 1 — P3 Adaptive Prefill** | `7ed0825` | `ARGUS_P3_COALESCE` varsayılan **ON** (`0` ile kapatılabilir); ayrı `CPU_REPACK` vs `mmap` crossover politikaları (`512` vs `256` güvenli fallback); donanım/model/quant/load-mode fingerprint anahtarlı `~/.argus_runtime/p3_profiles.json` (`argus-core/src/p3_profiles.rs`, kaynakta sabit laptop eşiği yok); `CUDA_GRAPH_EXT` varsayılan **OFF** | `git revert 7ed0825` (+ `argus.patch` yeniden uygulama) |
| **Paket 2 — OpenAI `/v1/*` Rust Gateway** | `714fa59` | `/v1/models`, `/v1/models/{id}`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`; SSE akışı + `include_usage`, iptal, `tools`/`tool_choice`, `response_format`, `stop`, `seed`, `usage` muhasebesi; bilinmeyen/desteklenmeyen parametreye sessiz düşürme yerine HTTP `400 unsupported_parameter`; `0600` geçici `backend.key` (`--api-key-file`) ile doğrudan `llama-server` bypass engeli; `docs/openai-compatibility.md` | `git revert 714fa59` |
| **Paket 3 — Rust Control Plane Hardening** | `d9307dd` | `(canonical_path, len, mtime)` GGUF metadata + `model_sig`/TTL LoRA registry cache ve dosya/model/LoRA değişiminde invalidation; tipli config (`ubatch_size`, `voc_dir`, `cuda_graph_ext`, `decode_profile`, `p3_unrepack_threads`, `dynamic_k_policy`) + `CLI > Env > config.json > Default` önceliği; `argus start --wait [--wait-timeout]` + hata/timeout anında süreç temizliği ve `config.json` geri yükleme; model-agnostik `mmproj` eşleştirici; güvenli `benchmarks/quiet.sh` (ebeveyn/PGID/SID/shell korumalı, varsayılan müdahalesiz) | `git revert d9307dd` |
| **Paket 4 — Native Rust `bench`/`profile`/`replay` & Python Tasfiyesi** | `e7e1d84` | `argusd` `GET /api/profile` + esnek `POST /api/profile/reset`; native Rust `argus profile`, `argus bench` (TTFT/tok/s/median/p95/IQR/VRAM/RAM/P3 sweep), `argus replay` (`ARGETRC` v1 ikili parser + Markov + 5-politika cache simülasyonu); parity doğrulaması sonrası `benchmarks/*.py`, `argus_cache/adapters/`, `argus_cache/voc.py` kaldırıldı (`-3,707` net satır); Python yalnızca sıfır bağımlılıklı `argus_cache.ArgusClient` SDK'sı; dokümantasyon (`docs/architecture.md`, `integrations/llama.cpp/README.md`) senkronize edildi | `git revert e7e1d84` |

---

## 2. Kontrollü `v2.2.0` vs `v2.2.1` A/B/A Doğrulaması (`[DOĞRULANDI]`)

Kaynak: [`v221_vs_v220_aba.json`](v221_vs_v220_aba.json) · Tüm ölçümler **native Rust `argus bench` + yönetilen `argusd` OpenAI `/v1/chat/completions` gateway** üzerinden (`-c 32768`, `q4_0` KV, `--load-mode none --no-host true`, `CPU_REPACK`, `mmproj=null`, 1 warmup + 4 tekrar × 64 decode token, 15s kollar arası soğuma) çalıştırılmıştır.

> **Protokol Şeffaflığı:** `A1_v220` ve `A2_v220` kolları `v2.2.0` varsayılan çalışma parametrelerini (`p3_coalesce=false, p3_min_tokens=256`, profil kapalı) birebir uygular; `B_v221` kolu temiz `v2.2.1` varsayılanlarını (`p3_coalesce=true`, `~/.argus_runtime/p3_profiles.json` fingerprint eşleşmeli K-farkında eşikler) uygular. Her iki kol da aynı `v2.2.1` `argusd` gateway ve `llama-server` ikilisi üzerinden geçirildiğinden kontrol düzlemi + P3 delta'sı izole biçimde ölçülür.

### 2.1 P3 Prefill Crossover & Uzun Prompt A/B/A (`A1_v220 → B_v221 → A2_v220`)

| Model | `K` | Gerçek Prompt Token | `v2.2.0` Ort. (`A1`/`A2` ms) | `v2.2.1` (`B` ms) | Hızlanma (`A_avg / B`) | P3 Çağrı (`A → B`) | Not |
|---|---|---:|---:|---:|---:|---:|---|
| **Gemma 4 26B `Q4_0`** | `K=8` | `445` | `4,487` (`4477`/`4498`) | `8,072` → **`4,430`**\* | `0.56×` → **`1.01×`**\* | `1 → 0` (`1`\*) | \*İlk profil `K8=640` idi (`-tb 8` HT çatışması saptandı); `~/.argus_runtime/p3_profiles.json` `K8=288` güncellenince kod değiştirmeden `4,430 ms` oldu |
| **Gemma 4 26B `Q4_0`** | `K=8` | `874` | `8,825` (`8808`/`8842`) | **`4,776`** (`4,661`\*) | **`1.85×`** (`1.89×`\*) | `2 → 1` | Tek geçiş P3 coalesce |
| **Gemma 4 26B `Q4_0`** | `K=8` | `1,818` | `9,318` (`9315`/`9321`) | **`5,136`** | **`1.81×`** | `2 → 1` | Tek geçiş P3 coalesce |
| **Gemma 4 26B `Q4_0`** | `K=8` | `3,661` | `10,259` (`10306`/`10212`) | **`5,986`** | **`1.71×`** | `2 → 1` | Uzun RAG tek geçiş |
| **Gemma 4 26B `Q4_0`** | `K=4` | `445` | `4,429` (`4442`/`4415`) | **`4,185`** (`4,114`\*) | **`1.06×`** (`1.08×`\*) | `1 → 0` | CPU tarafında kalarak erken P3 önlendi |
| **Gemma 4 26B `Q4_0`** | `K=4` | `874` | `8,789` (`8800`/`8778`) | **`4,603`** (`4,572`\*) | **`1.91×`** (`1.92×`\*) | `2 → 1` | Tek geçiş P3 coalesce |
| **Gemma 4 26B `Q4_0`** | `K=4` | `1,818` | `9,298` (`9298`/`9297`) | **`5,072`** | **`1.83×`** | `2 → 1` | Tek geçiş P3 coalesce |
| **Gemma 4 26B `Q4_0`** | `K=4` | `3,661` | `10,416` (`10282`/`10550`) | **`5,910`** | **`1.76×`** | `2 → 1` | Uzun RAG tek geçiş |
| **Gemma 4 26B `Q4_0`** | `K=2` | `445` | `4,400` (`4386`/`4415`) | **`2,210`** (`2,166`\*) | **`1.99×`** (`2.03×`\*) | `1 → 0` | `K=2` CPU hızlı yolu korundu |
| **Gemma 4 26B `Q4_0`** | `K=2` | `874` | `8,876` (`8773`/`8979`) | **`4,381`** (`4,229`\*) | **`2.03×`** (`2.10×`\*) | `2 → 0` | 2× P3 DMA geçişi tamamen elimine edildi |
| **Gemma 4 26B `Q4_0`** | `K=2` | `1,818` | `9,439` (`9235`/`9642`) | **`5,019`** | **`1.88×`** | `2 → 1` | Tek geçiş P3 coalesce |
| **Gemma 4 26B `Q4_0`** | `K=2` | `3,661` | `10,254` (`10137`/`10371`) | **`5,903`** | **`1.74×`** | `2 → 1` | Uzun RAG tek geçiş |
| **Qwen 3.6 35B `Q4_K_S`** | `K=8` | `430` | `6,294` (`6223`/`6365`) | **`5,949`** | **`1.06×`** | `1 → 0` | Erken P3 önlendi |
| **Qwen 3.6 35B `Q4_K_S`** | `K=8` | `846` | `12,394` (`12235`/`12553`) | **`6,327`** | **`1.96×`** | `2 → 1` | Tek geçiş P3 coalesce |
| **Qwen 3.6 35B `Q4_K_S`** | `K=8` | `1,763` | `12,616` (`12540`/`12692`) | **`6,670`** | **`1.89×`** | `2 → 1` | Tek geçiş P3 coalesce |
| **Qwen 3.6 35B `Q4_K_S`** | `K=8` | `3,552` | `13,122` (`13099`/`13144`) | **`7,233`** | **`1.81×`** | `2 → 1` | Uzun RAG tek geçiş |
| **Qwen 3.6 35B `Q4_K_S`** | `K=4` | `430` | `6,126` (`6119`/`6133`) | **`3,308`** | **`1.85×`** | `1 → 0` | Erken P3 önlendi |
| **Qwen 3.6 35B `Q4_K_S`** | `K=4` | `846` | `12,216` (`12228`/`12203`) | **`6,355`** | **`1.92×`** | `2 → 0` | 2× P3 DMA önlendi |
| **Qwen 3.6 35B `Q4_K_S`** | `K=4` | `1,763` | `12,536` (`12564`/`12508`) | **`6,659`** | **`1.88×`** | `2 → 1` | Tek geçiş P3 coalesce |
| **Qwen 3.6 35B `Q4_K_S`** | `K=4` | `3,552` | `13,118` (`13123`/`13112`) | **`7,071`** | **`1.86×`** | `2 → 1` | Uzun RAG tek geçiş |
| **Qwen 3.6 35B `Q4_K_S`** | `K=2` | `430` | `6,150` (`6191`/`6109`) | **`1,836`** | **`3.35×`** | `1 → 0` | `K=2` CPU hızlı yolu |
| **Qwen 3.6 35B `Q4_K_S`** | `K=2` | `846` | `12,333` (`12324`/`12341`) | **`3,587`** | **`3.44×`** | `2 → 0` | 2× P3 DMA önlendi |
| **Qwen 3.6 35B `Q4_K_S`** | `K=2` | `1,763` | `12,621` (`12777`/`12464`) | **`6,561`** | **`1.92×`** | `2 → 1` | Tek geçiş P3 coalesce |
| **Qwen 3.6 35B `Q4_K_S`** | `K=2` | `3,552` | `12,992` (`12983`/`13001`) | **`7,033`** | **`1.85×`** | `2 → 1` | Uzun RAG tek geçiş |

- Ek olarak Paket 1 doğrudan kuyruk-batch & VoC doğrulaması ([`paket1_p3_aba.json`](paket1_p3_aba.json)):
  - **4,640-token kuyruk-batch RAG:** Gemma 4 `1.67×`, Qwen 3.6 `1.90×`.
  - **Single-pass VoC (`preserve_kv=true`):** `preserve_kv_reused = true`, `cache_n = 425`, `prompt_n = 2`, `66.74 ms` (çift prefill yok).
- **Kalibrasyonsuz temiz kurulum (Out-of-Box Fallback, [`out_of_box_fallback.json`](out_of_box_fallback.json)):** Yerel `p3_profiles.json` yokken `argus plan` hiçbir `ARGUS_P3_MIN_TOKENS_BY_K` enjekte etmez (`fallback_repack = 512 * sqrt(k_default / k_active)` → `K8=512, K4=736, K2=1024`; `fallback_mmap` → `K8=256, K4/K2=512`). Canlı Gemma 4 testinde `ARGUS_P3_COALESCE=1` varsayılan ON olduğu için **5/6 nokta kalibrasyonsuz bile `1.69×–1.86×` hızlıdır** (`K8 874t: 4,746 ms`, `1818t: 5,526 ms`; `K2 445t: 2,589 ms`, `874t: 4,999 ms`, `1818t: 5,296 ms`), yalnızca `K8 445t` (`8,384 ms`, `<512` fallback) yerel kalibrasyon profili (`K8=288`) ile `4,430 ms`'ye iner.
- **24/24 prefill sonucunun kapsamı:** Tablo 2.1'deki `24/24` (`1.01×–3.44×`) sonucu **yerel `~/.argus_runtime/p3_profiles.json` fingerprint kalibrasyonu sonrası** RTX 3050 Ti 4 GB + i5-11300H üzerinde elde edilmiştir.
- **Sıfır-Python `PATH` testi kapsamı:** Smoke test `env -i PATH=<clean_bin>` (PATH'te `python`/`python3` olmadan) ile doğrulanmıştır; Python hiç kurulmamış taze bir işletim sistemi imajı ayrıca test edilmemiştir.

### 2.2 Decode A/B/A (`128`-token prompt, `64`-token üretim, OpenAI SSE akışı)

| Model & `K` | `A1_v220` (`tok/s`) | `B_v221` Medyan (p95 / IQR) | `A2_v220` (`tok/s`) | `B` vs `A_avg` | `A1 → A2` Drift | `B` Pik VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **Gemma 4 `K=8`** | `22.35` | `20.92` (`21.44` / `0.26`) | `21.37` | `-4.30%`\* | `-4.41%` | `2,756 MiB` |
| **Gemma 4 `K=4`** | `34.79` | `32.91` (`33.70` / `0.42`) | `32.45` | `-2.11%`\* | `-6.72%` | `2,756 MiB` |
| **Gemma 4 `K=2`** | `46.21` | `44.85` (`45.90` / `0.98`) | `45.86` | `-2.58%`\* | `-0.75%` | `2,756 MiB` |
| **Qwen 3.6 `K=8`** | `25.95` | `25.34` (`25.86` / `0.50`) | `25.30` | `-1.12%` | `-2.48%` | `2,494 MiB` |
| **Qwen 3.6 `K=4`** | `37.79` | `38.03` (`39.70` / `0.99`) | `38.48` | `-0.26%` | `+1.83%` | `2,494 MiB` |
| **Qwen 3.6 `K=2`** | `48.21` | `47.36` (`48.65` / `2.61`) | `48.45` | `-2.00%` | `+0.51%` | `2,494 MiB` |

> \* **Dürüst Termal Not:** Gemma 4 `A1_v220` soğuk kasada **`45.5°C`** başlarken `B_v221` **`60.5°C`**, `A2_v220` **`62.3°C`** sıcaklıkta başladı (`A1→A2` termal drift `-4.41%` K8, `-6.72%` K4; ısınmış kasa bazında `B_v221` K4'te `32.91` ile `A2_v220` `32.45`'in üzerindedir). `B_v221` ayrıca Phase 4 `v2.2.0` tavan değerleriyle (`Gemma 4: 20.43 / 32.67 / 45.15`, `Qwen 3.6: 26.44 / 38.45 / 49.71`) uyumludur.

### 2.3 Gemma 4 Chat-Template P3 ON/OFF Kesin Parity Sonucu (`[DOĞRULANDI]`)

Kaynak: [`gemma4_p3_parity.json`](gemma4_p3_parity.json)
- **`p3_repack` vs `p3_mmap` (2×2 matris):** `136 / 136` token'da **`0.000000`** max logprob farkı (bit-exact `Q4_0_8x8` streaming un-repack doğrulandı).
- **Factual & SWA Çok-Turlu Hafıza (`coal1` / `coal0` / `p3_off`):** `fact = "The capital of France is Paris."` ve SWA çok-turlu `cache_n = 550`, `"ARGUS-PARITY-9472"` çıktıları 3 modun tamamında **%100 birebir eşleşti**.

### 2.4 Paket 3 — Kapalı-Mod Enstrümantasyon Pertürbasyon Kapısı (`[DOĞRULANDI]`)

Kaynak: [`paket3_perturbation_gate.json`](paket3_perturbation_gate.json) (`A1_off → EXPERT_STATS=1 → PROFILE_L2=2 → A2_off`, Gemma 4 `CPU_REPACK`, 2 warmup + 8 tekrar × 128 token, 20s soğuma, `0` masaüstü müdahalesi):

| `K` | `A1_off` (`tok/s`) | `EXPERT_STATS=1` | `PROFILE_L2=2` | `A2_off` (`tok/s`) | `A1 → A2` Drift | Pooled `OFF` IQR | Welch 95% CI Yarı-Genişlik | Karar |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **K8** | `22.95` (`IQR 0.96%`) | `21.28` | `21.37` | `21.00` (`IQR 8.23%`) | `-8.51%` | `7.08%` | `±4.47%` | **`NOISE_LIMITED_CANNOT_PROVE_1_5PCT`** |
| **K2** | `47.70` (`IQR 1.95%`) | `47.36` | `46.86` | `42.11` (`IQR 8.10%`) | `-11.73%` | `11.27%` | `±4.25%` | **`NOISE_LIMITED_CANNOT_PROVE_1_5PCT`** |

> **Dürüstlük Kararı:** Uzun süreli çok-kollu koşuda dizüstü kasası `80.1–81.4°C` termal sınıra dayanarak `-8.5% / -11.7%` taban drift'i ürettiği için, `<1.5%` istatistiksel kapı bu canlı masaüstü laptopta **ölçüm belirsizliği sınırındadır ve empirik olarak kanıtlanmış ilan edilmez**. Kod düzeyinde kapalı-mod yolu tek `memory_order_relaxed` atomik okuma (`0` ek CUDA olayı, `0` ek senkronizasyon, `0` disk I/O) ile sınırlıdır.

### 2.5 Paket 4 — Native Rust `argus replay` vs Python Parity & Hız (`[DOĞRULANDI]`)

Kaynak: [`paket4_parity.json`](paket4_parity.json) (arşivli Phase 4 `ARGETRC` v1 `.bin` izleri üzerinde):

| İz Çifti | Eval Decode Kayıt | Python Süre | Rust `--release` | Hızlanma | Yapısal Fark | Maks. Sayısal Fark | Sonuç |
|---|---:|---:|---:|---:|---:|---:|---|
| **`gemma4_K8`** | `30,300` | `30.24 s` | **`10.96 s`** | **`2.76×`** | `0` | `0.0002` | **PASS** |
| **`qwen36_K8`** | `40,400` | `78.60 s` | **`29.50 s`** | **`2.66×`** | `0` | `0.02` *(banker's rounding + 1 LFU tie)* | **PASS** |

### 2.6 Uzun Bağlam (`64K`) Regresyon Kontrolü (`[DOĞRULANDI]`)

| Model | `num_ctx` | Yanıt | VRAM | `kv_mirror / total` | `s1_gpu / s1_split` | OOM | Swap Delta |
|---|---:|---|---:|---:|---:|---:|---:|
| **Gemma 4 26B `Q4_0`** | `65,536` | `"Paris"` | `1,936 MiB` | `65,536 / 65,536` (**100%**) | `15 / 0` | `0` | `+206.5 MiB` |
| **Qwen 3.6 35B `Q4_K_S`** | `65,536` | `"Paris"` | `2,500 MiB` | `65,536 / 65,536` (**100%**) | `30 / 0` | `0` | `+203.4 MiB` |

---

## 3. Tam Test ve Doğrulama Özeti (`[DOĞRULANDI]`)

| Test Paketi | Komut / Kapsam | Sonuç |
|---|---|---|
| **Rust Format & Strict Clippy** | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` | **PASS** (`0` uyarı) |
| **Rust Birim & Entegrasyon** | `cargo test --manifest-path rust/Cargo.toml` (`argus-core`, `argusd`, `argus-cli`, OpenAI `/v1/*`, cache invalidation, backpressure, LoRA/KV izolasyonu, crash backoff, `ARGETRC` replay) | **26 / 26 PASS** |
| **Native C++/CUDA `libargus`** | `ARGUS_TEST_CUDA=1 pytest -v tests/test_native_libargus.py` (`K1`/`S1`/`C1`, `f16`/`q8_0`/`q4_0` KV restore, VoC `preserve_kv`, expert stats, profiler, P3 policy) | **19 / 19 PASS** |
| **`argus.patch` Bütünlüğü** | `git -C scratch/llama.cpp-next apply --check --reverse integrations/llama.cpp/argus.patch` | **PASS** |
| **WebUI Markdown XSS (Node)** | `node tests/webui_markdown_xss.test.mjs` | **PASS** |
| **İnce Python SDK & Hijyen** | `pytest -v tests/test_import_hygiene.py tests/test_python_client.py` (sıfır ağır bağımlılık, `adapters/` ve `voc.py` yokluk kontrolü, CI `LLAMA_CPP_REV` uyumu) | **8 / 8 PASS** |
| **Canlı `argus start --wait` & Rollback** | `qwen2.5-0.5b` ile `READY` + var olmayan modelle erken çıkış, süreç temizliği ve `config.json` SHA-256 birebir geri yükleme | **PASS** |
| **Canlı OpenAI Gateway & Bypass İzolasyonu** | Gemma 4 üzerinde `GET /v1/models` (`200`), doğrudan `:18291` bypass (`401`), bilinmeyen parametre (`400`), SSE `include_usage` + `response_format` (`true`) | **PASS** |
| **Sıfır-Python Ortam Smoke Testi** | `env -i PATH=<clean_bin>` (`python`/`python3` yok): `version`, `doctor`, `plan`, `start --wait`, `status`, WebUI (`/` + `/static/app.js`), `profile --json`, `bench --json`, `stop` | **PASS** |
| **Güvenli `benchmarks/quiet.sh`** | Varsayılan müdahalesiz mod (`0` süreç) + `--allow-desktop-pause` + `ARGUS_QUIET_EXTRA="bash language_server"` (ebeveyn/PGID/SID/shell engeli) | **PASS** |

---

## 4. Kalan Riskler ve Bilinen Sınırlar

1. **Termal Gürültü & `<1.5%` Kapalı-Mod Kapısı:** İnce dizüstü kasasında `80–81.4°C` termal drift (`-8.5% / -11.7%`) nedeniyle `<1.5%` istatistiksel pertürbasyon kapısı bu ortamda doğrulanamadı (`NOISE_LIMITED_CANNOT_PROVE_1_5PCT`). Sabit fanlı / masaüstü GPU veya soğuk TTY ortamında tekrarlanabilir.
2. **Thread Sayısı (`-tb 8` vs `-tb 6`) ve Kalibrasyon Hassasiyeti:** `argus-core/command.rs` 8 mantıksal çekirdekli i5-11300H'de `-tb 8` planlarken Phase 4 ölçümleri `-tb 6` ile alınmıştı; bu fark Gemma 4 `K=8` crossover noktasını `640 → 288` tokena çekti. Profil dosyasının güncellenmesiyle giderildi ancak `v2.3.0` Auto-Tuner'da `-tb` ve P3 crossover'ın birlikte kalibre edilmesi gerekecektir.
3. **4 GB VRAM'de Otomatik `mmproj` Yüklemesi:** `argus start --model <path>` eşleşen `mmproj` dosyasını otomatik algılar; 4 GB VRAM'de `1.19 GiB` BF16 `mmproj` yüklendiğinde `64K` KV / P3 headroom daralır. Metin-yalnız modda `config.json` içinde `"mmproj": null` kullanıldı; ileri sürümde `--no-vision` bayrağı ve VRAM-kapılı `mmproj` politikası faydalı olacaktır.
4. **Test Edilmemiş Donanımlar (`[TEST EDİLMEDİ]`):** `>=8 GiB` GPU'lar (L40S, RTX 4090, GB10) ve unified-memory sistemleri için fingerprint/profil soyutlamaları hazır olmakla birlikte fiziksel doğrulama yapılmamıştır; bu donanımlar için hız iddiası yapılmaz.
5. **64K Yükleme Sırasında OS Swap Hareketi:** Her iki modelde `64K` açılışında `~203–206 MiB` işletim sistemi arka plan swap artışı gözlendi (`0` OOM, `%100` S1 GPU mirror); sistemde canlı tarayıcı/IDE yükü varken `128K` bağlam sınırlarına yaklaşılmamalıdır.

---

## 5. `v2.2.1` Release Checklist (Kullanıcı Onayı Bekleniyor)

- [x] Paket 1 — P3 Adaptive Prefill (`7ed0825`)
- [x] Paket 2 — OpenAI-Compatible `/v1/*` Rust Gateway & `backend.key` İzolasyonu (`714fa59`)
- [x] Paket 3 — Rust Control Plane Hardening, Caching, `start --wait` Rollback & Güvenli `quiet.sh` (`d9307dd`)
- [x] Paket 4 — Native Rust `argus bench`/`profile`/`replay`, Parity Doğrulaması & Eski Python Tasfiyesi (`e7e1d84`)
- [x] Sürüm numaraları `2.2.1` olarak güncellendi (`rust/Cargo.toml`, `pyproject.toml`, `argus_cache/__init__.py`)
- [x] Tam test matrisi (`26/26` Rust, `19/19` CUDA, Node XSS, `8/8` SDK/hygiene, `argus.patch`, sıfır-Python smoke) geçti
- [x] Kontrollü `v2.2.0` vs `v2.2.1` A/B/A + `64K` + canlı OpenAI doğrulama raporu yazıldı
- [ ] **Kullanıcı onayı sonrası:** `CHANGELOG.md` son kontrolü ve `git tag -a v2.2.1`
- [ ] **Kullanıcı onayı sonrası:** `git push origin main --tags`
- [ ] **Kullanıcı onayı sonrası:** GitHub Release & PyPI (`argus_cache` thin SDK) yayını
- [ ] **Kullanıcı onayı sonrası:** `v2.3.0` (Hardware Auto-Tuning) başlangıcı
