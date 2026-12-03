# ARGUS Phase 4 — Darboğaz, Expert Dağılımı, P3 Crossover ve Uzun Bağlam Audit Raporu

**Tarih:** 2026-12-03 · **Taban Commit:** `7ec761e` (`v2.2.0` + kalıcı default-OFF Phase 4 tanılama enstrümantasyonu)  
**Test Donanımı:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (`4 GiB VRAM`, sürücü `620.73.04`, PCIe Gen3 x4 `3.14 GB/s` ölçülmüş) · Intel Core i5-11300H (`4P/8T`, AVX-512 VNNI) · `32 GiB DDR4` (`42.2 GB/s` ölçülmüş tavan) · Linux.  
**Çalışma Koşulu:** Canlı masaüstü (`benchmarks/quiet.sh` bu oturumda kasıtlı çalıştırılmadı çünkü `quiet.sh` ebeveyn `language_server` sürecini `SIGSTOP` ile donduruyor). Masaüstü gürültüsü, termal drift ve varyans tüm tablolarda şeffaf biçimde raporlanmıştır.

> **Epistemik Etiketler:** `[DOĞRULANDI]` = bu makinede doğrudan çalıştırılıp ölçülmüş gerçek veri · `[TAHMİN]` = gerçek izler üzerinde modellenmiş/duyarlılık aralığı verilmiş projeksiyon · `[RED/KANITLI]` = ölçümle elenmiş veya mevcut donanımda `NO-GO` kararı verilmiş öneri · `[TEST EDİLMEDİ]` = bu aşamada fiziksel donanımda denenmemiş kapsam (ör. L40S, GB10, 8–24+ GB GPU'lar).

---

## 1. Tekrarlanabilirlik ve Model Geometrisi

Tüm ham JSON ölçüm defterleri bu dizinde saklanır (`suite1_roofline.json` – `suite5_kv_psi.json`). 1.2 GiB ham ikili `.bin` izleri ve sunucu logları git geçmişini şişirmemek için `scratch/phase4-raw/` altına taşınmıştır ve aşağıdaki komutlarla birebir yeniden üretilebilir:

```bash
.venv/bin/python benchmarks/phase4_audit.py --suite roofline    --models both --out-dir docs/measurements/v22x-phase4-audit
.venv/bin/python benchmarks/phase4_audit.py --suite perf1       --models gemma4 --out-dir docs/measurements/v22x-phase4-audit
.venv/bin/python benchmarks/phase4_audit.py --suite expert      --models both --out-dir docs/measurements/v22x-phase4-audit
.venv/bin/python benchmarks/phase4_audit.py --suite p3          --models both --out-dir docs/measurements/v22x-phase4-audit
.venv/bin/python benchmarks/phase4_audit.py --suite p3_coalesce --models both --out-dir docs/measurements/v22x-phase4-audit
.venv/bin/python benchmarks/phase4_audit.py --suite kv_psi      --models both --out-dir docs/measurements/v22x-phase4-audit
```

### Kesin GGUF Expert Geometrisi (`[DOĞRULANDI]`)

| Model | Dosya Boyutu | `n_ctx_train` | Katman / Expert / `K` | Toplam Expert Ağırlığı | `blk.0` Tüm Expertler | Tek Expert Boyutu |
|---|---:|---:|---:|---:|---:|---:|
| **Gemma 4 26B A4B (`Q4_0`)** | `13.448 GiB` | `262,144` | `30 / 128 / 8` | `11.964 GiB` | `408.38 MiB` | `3,345,408 B` (`3.1904 MiB`) |
| **Qwen 3.6 35B A3B (`Q4_K_S`)** | `18.524 GiB` | `262,144` | `40 / 256 / 8` | `17.031 GiB` | `464.00 MiB` (`down=Q5_K`) | `1,900,544 B` (`1.8125 MiB`) |

---

## 2. Suite 1 — Level-2 Roofline & Enstrümantasyon Pertürbasyonu (`[DOĞRULANDI]`)

Kaynak: [`suite1_roofline.json`](suite1_roofline.json) · Tüm ölçümlerde `event_ring_overflows = 0`.

### 2.1 Pertürbasyon Kapısı (Gemma 4, Canlı Masaüstü, `A1(OFF) → Stats → L2 → A2(OFF)`)

| `K` | `OFF` Medyan (`tok/s`) | `OFF` IQR (%) | `A1 → A2` Drift (%) | `EXPERT_STATS=1` Fark (%) | `PROFILE=2` Fark (%) | Değerlendirme |
|---|---:|---:|---:|---:|---:|---|
| **K8** | `20.76` | `8.29%` | `-5.23%` | `+1.57%` | `+0.07%` | Masaüstü gürültüsü (`8.29%` IQR) `1.5%` kapısını aşıyor (`noise_exceeds_1_5pct_gate=true`) |
| **K2** | `46.36` | `3.56%` | `+2.31%` | `-1.62%` | `-4.50%` *(tek `41.95` aykırı)* | Masaüstü gürültüsü nedeniyle `<1.5%` mutlak kanıtı bu oturumda **verilemez** |

> **Dürüstlük Notu:** Kapalı-mod sıfır maliyeti derleme/kod düzeyinde tek atomik `relaxed` bayrak kontrolüdür (`argus_expert_stats_enabled()`), ancak canlı masaüstündeki `3.56%–8.29%` arka plan IQR gürültüsü yüzünden `<1.5%` istatistiksel pertürbasyon kapısı sessiz TTY ortamında tekrarlanmadan "kanıtlandı" ilan edilmez.

### 2.2 Level-2 Decode Roofline Dökümü (6 Tekrar Medyan, `none+repack`, `-c 32768 -t 4 -tb 6`)

| Model & `K` | Medyan `tok/s` (IQR / p95) | `decode_wall` (ms) | `cpu_split` (ms) | `mmid_comp` / `bar` / `prep+oth` (ms) | Efektif DDR4 BW (`%` tavan) | `d2h_sync` (ms) | `final_sync` (`last`+`ld2h`) (ms) | `sample` (ms) | `gpu_act` / `gpu_idle` (ms) | Güç (W) / `J/tok` | `T_max` (°C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gemma 4 K8** | `20.43` (`0.30` / `20.93`) | `47.99` | `35.10` (`73.1%`) | `32.55` / `0.68` / `1.60` | `24.67 GB/s` (`58.5%`) | `6.23` (`13.0%`) | `3.58` (`3.26`+`0.327`) | `0.277` | `13.11` / `34.89` (`72.7%`) | `27.8 W` / `1.363` | `71.0` |
| **Gemma 4 K4** | `32.67` (`0.64` / `33.08`) | `29.59` | `17.61` (`59.5%`) | `16.02` / `0.49` / `0.88` | `25.05 GB/s` (`59.4%`) | `5.86` (`19.8%`) | `3.58` (`3.26`+`0.327`) | `0.280` | `12.63` / `16.98` (`57.4%`) | `36.9 W` / `1.129` | `76.8` |
| **Gemma 4 K2** | `45.15` (`0.62` / `46.63`) | `21.14` | `9.39` (`44.4%`) | `8.03` / `0.40` / `0.78` | `24.98 GB/s` (`59.2%`) | `5.76` (`27.2%`) | `3.58` (`3.26`+`0.326`) | `0.281` | `12.71` / `8.43` (`39.9%`) | `42.2 W` / `0.934` | `80.4` *(uyarı)* |
| **Qwen 3.6 K8** | `26.44` (`0.89` / `27.37`) | `36.91` | `23.21` (`62.9%`) | `19.66` / `2.28` / `1.10` | `30.93 GB/s` (`73.3%`) | `7.49` (`20.3%`) | `2.55` (`2.24`+`0.309`) | `0.234` | `12.45` / `24.47` (`66.3%`) | `30.6 W` / `1.156` | `70.8` |
| **Qwen 3.6 K4** | `38.45` (`0.92` / `38.96`) | `25.06` | `11.98` (`47.8%`) | `9.97` / `1.22` / `0.65` | `30.51 GB/s` (`72.3%`) | `7.20` (`28.7%`) | `2.54` (`2.24`+`0.310`) | `0.235` | `12.43` / `12.64` (`50.4%`) | `37.8 W` / `0.983` | `76.5` |
| **Qwen 3.6 K2** | `49.71` (`0.58` / `50.31`) | `19.24` | `6.27` (`32.6%`) | `4.85` / `0.71` / `0.55` | `31.36 GB/s` (`74.3%`) | **`7.37` (`38.3%`)** | `2.54` (`2.24`+`0.310`) | `0.228` | `12.43` / `6.82` (`35.5%`) | `42.4 W` / `0.852` | `79.6` *(uyarı)* |

### 2.3 Suite 1 Temel Bulgular
1. **`final_sync_ms` mikrosaniyesine kadar çözüldü (`[DOĞRULANDI]`):**
   - **Gemma 4:** `3.585 ms` = `last_gpu_split_hw_ms (3.260 ms)` + `logits_d2h_hw_ms (0.326 ms, 1024 KiB)`. Varsayılan CUDA Graph altında `lm_head_hw_ms = null` (`"unavailable_cuda_graph"`, `63/63` atlandı); ayrı `GGML_CUDA_DISABLE_GRAPHS=1` probunda **`lm_head_hw_ms = 3.249 ms`** (`last_gpu_split`'in **`%99.1`'i**) ölçüldü.
   - **Qwen 3.6:** `2.548 ms` = `last_gpu_split_hw_ms (2.244 ms)` + `logits_d2h_hw_ms (0.310 ms, 970 KiB)`. Graph-kapalı probda **`lm_head_hw_ms = 2.248 ms`** (`%99.5`) ölçüldü.
   - **Saf `sample_ms`:** `0.228–0.281 ms` (decode'un yalnızca `%1.2–1.3`'ü). Dolayısıyla **`N3` GPU-side argmax sampling**, `logits_d2h (0.31–0.33 ms) + sample (0.23–0.28 ms)` üzerinden en fazla **`~0.50–0.55 ms` (`K=2`'de `%2.6–2.8`)** tavan kazancı sunar — `lm_head` (`2.25–3.25 ms`, `262K` vocab GEMV) asıl son-split maliyetidir.
2. **Qwen 3.6 `K=2` Darboğaz Tersine Dönüşü:** `K=8`'de CPU MoE (`23.21 ms`, `%62.9`) baskınken, `K=2`'de **`d2h_sync_ms (7.37 ms, %38.3)` CPU MoE'yi (`6.27 ms, %32.6`) geçerek #1 darboğaz olur!** `K=2`'de `d2h_sync + final_sync + gpu_submit` toplamı `11.74 ms` (`%61.0`!) — yani `K=2`'de CPU optimizasyonları tavanına ulaşmıştır.
3. **DDR4 Kullanımı ve Barrier Farkı:** Qwen 3.6 `Q4_K_S` CPU `mmid_compute` çekirdeği DDR4 tavanının **`%72.3–74.3`'üne** (`30.5–31.4 GB/s`) ulaşıyor; Gemma 4 `Q4_0` ise **`%58.5–59.4`'te** (`24.7–25.1 GB/s`) kalıyor (Gemma 4'te `60` çağrı/tok, Qwen 3.6'da `2.28 ms` `cpu_barrier_ms` dikkat çekici).
4. **Termal Sınır:** Her iki model de `K=2` yükünde GPU'yu `79.6–80.4°C` ve `42.2–42.4 W` düzeyine iterek clock drift uyarısını (`1927 → 1860 MHz`) tetikliyor.

---

## 3. Suite 2 — `Perf-1` CUDA Graph `K=2` Regresyon & Parity Kök Nedeni (`[DOĞRULANDI]`)

Kaynak: [`suite2_perf1.json`](suite2_perf1.json) · Sabit `-b 2048 -ub 512`, `ARGUS_FORCE_UBATCH=1`, Gemma 4 26B `Q4_0`, `A1(OFF) → B(ON) → A2(OFF)`.

| Konfigürasyon | `idle_vram` (`A1 / B / A2`) | `kv256_parity` | `K` | `A1` / `B` / `A2` (`tok/s`) | Fark (`B` vs `A_avg`) | `gpu_split_submit` (ms) | `d2h_sync` (ms) | `cpu_split` (ms) | `decode_wall` (ms) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| **`-ncmoe 30`** | `2417 / 2417 / 2417 MiB` | `100%` (`A1=B=A2`) | **K8** | `20.89 / 19.59 / 19.23` | `-2.32%` | `1.499 → 0.792` (`-0.71`) | `6.212 → 6.694` (`+0.48`) | `34.10 → 37.18` | `46.92 → 49.96` |
| **`-ncmoe 30`** | `2417 / 2417 / 2417 MiB` | `100%` (`A1=B=A2`) | **K4** | `31.92 / 31.12 / 30.18` | `+0.22%` | `1.367 → 0.594` (`-0.77`) | `5.851 → 6.405` (`+0.55`) | `18.13 → 19.07` | `30.28 → 31.06` |
| **`-ncmoe 30`** | `2417 / 2417 / 2417 MiB` | `100%` (`A1=B=A2`) | **K2** | `43.91 / 43.09 / 43.00` | `-0.83%` | `1.328 → 0.536` (`-0.79`) | `5.700 → 6.222` (`+0.52`) | `9.96 → 10.40` | `21.71 → 21.98` |
| **`-ncmoe 29`** | `2975 / 2975 / 2975 MiB` | `100%` (`A1=B=A2`) | **K8** | `19.27 / 19.04 / 18.62` | `+0.48%` | `1.736 → 0.745` (`-0.99`) | `5.944 → 6.398` (`+0.45`) | `37.62 → 38.51` | `50.78 → 51.42` |
| **`-ncmoe 29`** | `2975 / 2975 / 2975 MiB` | `100%` (`A1=B=A2`) | **K4** | `31.62 / 31.02 / 31.39` | `-1.54%` | `1.524 → 0.585` (`-0.94`) | `5.665 → 6.098` (`+0.43`) | `18.24 → 18.97` | `30.56 → 31.04` |
| **`-ncmoe 29`** | `2975 / 2975 / 2975 MiB` | `100%` (`A1=B=A2`) | **K2** | `44.40 / 42.49 / 45.34` | **`-5.29%`** | `1.386 → 0.506` (`-0.88`) | `5.539 → 5.947` (`+0.41`) | `9.63 → 10.94` | `21.50 → 22.53` |

### Kök Neden & Karar (`[RED/KANITLI]`)
1. **Parity hatası yok:** Sabit `-b 2048 -ub 512` altında 256-token KV sınırında `A1 == B == A2 == True` (hem `-ncmoe 30` hem `-ncmoe 29`). Önceki `v2.2.0` `boundary_parity: false` olayı yalnızca `ubatch` konfigürasyon uyuşmazlığından kaynaklanıyordu.
2. **Neden hızlanmıyor / `K=2`'de geriliyor?** `ARGUS_CUDA_GRAPH_EXT=1` host kernel gönderim süresini (`gpu_split_submit_ms`) gerçek anlamda **`-0.71` ila `-0.99 ms`** düşürüyor (Graph capture/replay çalışıyor), **ancak `d2h_sync_ms` neredeyse birebir (`+0.41` ila `+0.55 ms`) artıyor.** Tek-stream heterojen senkron boru hattında host işi daha erken gönderince aynı GPU çekirdeklerinin bitmesini daha erken beklemeye başlıyor; ek olarak `K=2` + `-ncmoe 29` altında `cpu_split` de `+1.30 ms` şişerek toplam **`-5.29%`** regresyon yaratıyor.
3. **Canlı GPU-MoE Maliyeti Ölçüldü:** `-ncmoe 29` vs `-ncmoe 30` idle VRAM farkı **`+558.0 MiB`** = `408.38 MiB` tek katman expert ağırlığı + **`149.6 MiB` canlı GPU-MoE compute/allocator ek yükü** (Suite 3'te kullanılan `240 MiB` muhafazakâr ek yük varsayımını doğrudan destekliyor).
4. **Karar:** `ARGUS_CUDA_GRAPH_EXT` varsayılan **`0` (OFF)** olarak kalır; 4 GB tek-stream heterojen decode'da varsayılan açılması **`NO-GO`**.

---

## 4. Suite 3 — Expert Dağılımı & Ayrık Train/Eval Trace-Replay (`[DOĞRULANDI]` + `[TAHMİN]`)

Kaynak: [`suite3_expert.json`](suite3_expert.json) · İz ayrıştırma: `14` Train vs `14` Eval prompt'u (Kod, TR/EN sohbet, Matematik `<think>`, 4K & 16K RAG), **SHA-256 çakışma sayısı = `0`** (`verified_disjoint = true`).  
Enstrümantasyon sağlığı: `-ncmoe 29` GPU+CPU kapsama probunda `30/30` tam katman (`cpu=[0..28]`, `gpu=[29]`, `0` OOB, `0` drop, `0` overflow). 12 Train/Eval izinin tamamında `0` OOB, `0` K kırpması, `0` trace kaybı, `0` ring taşması (`gpu_stage_overflows = 4` yalnızca Qwen 3.6 16K prefill sırasında, decode'da `0`).

### 4.1 Eval Expert Dağılımı ve 1. Derece Markov Prefetch (`[DOĞRULANDI]`)

| Model & `K` | Eval Decode Adımı | Norm. Entropi $H$ | Gini | Top-%25 Kütle | Top-%50 Kütle | Markov `P(e_{l+1}\|e_l)` Hit | Statik Üzeri Fark |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gemma 4 K8** | `1,010` | `0.887` | `0.552` | `64.3%` | `87.5%` | `46.0%` | `+19.6 pp` |
| **Gemma 4 K4** | `1,010` | `0.870` | `0.585` | `66.8%` | `89.7%` | `42.3%` | `+25.0 pp` |
| **Gemma 4 K2** | `1,010` | `0.850` | `0.621` | `69.7%` | `92.3%` | `34.3%` | `+23.1 pp` |
| **Qwen 3.6 K8** | `1,010` | `0.872` | `0.618` | `70.5%` | `91.6%` | `42.7%` | `+23.7 pp` |
| **Qwen 3.6 K4** | `1,010` | `0.824` | `0.704` | `79.2%` | `96.3%` | `38.9%` | `+24.3 pp` |
| **Qwen 3.6 K2** | `844` | `0.788` | `0.753` | `84.6%` | `98.1%` | `23.5%` | `+14.1 pp` |

### 4.2 Ayrık Train → Eval Önbellek Replay & Net Gecikme Duyarlılığı (`[TAHMİN]`)

> **Modelleme Açıklaması (`[TAHMİN]`):** Brüt bütçeden önce `240 MiB` GPU compute buffer + `%8` hizalama/allocator ek yükü düşülür (`256 MiB` → `0 MiB` net; `512 MiB` → `231.0 MiB`; `768 MiB` → `466.6 MiB`; `1536 MiB` → `1173.1 MiB`; `4096 MiB` → `3528.3 MiB`). GPU expert hesaplama maliyeti canlı ölçülmediği için 3 duyarlılık senaryosu raporlanır: **Kötümser** (`65 GB/s`, `60 µs` launch, `50 µs` split), **Muhafazakâr** (`100 GB/s`, `30 µs`, `20 µs`), **İyimser** (`140 GB/s`, `15 µs`, `0 µs`). Go eşiği: Muhafazakâr net hızlanma `>= +15%` ve P3/KV fırsat maliyeti olmadan sığması.

| Model & `K` | Brüt Bütçe (Net / Sığan Expert) | `static_train_global` Hit · **[Köt / Muh / İyi %]** | `dynamic_lfu_hyst` Hit · Muh % | `dynamic_lru` Muh % | `oracle_eval` Hit · Muh % | 4 GB / ≥8 GB Karar |
|---|---|---:|---:|---:|---:|---|
| **Gemma 4 K8** | `512 MiB` (`231 MiB` · `72 / 3840`, `%1.9`) | `11.0%` · `[+6.0 / +6.9 / +7.5%]` | `10.8%` · `+6.6%` | `-532.8%` | `11.6%` · `+7.2%` | **4 GB: NO-GO** |
| **Gemma 4 K8** | `768 MiB` (`467 MiB` · `146`, `%3.8`) *(KV/P3 yer)* | `18.8%` · `[+10.6 / +11.9 / +12.8%]` | `18.6%` · `+11.6%` | `-532.8%` | `19.6%` · `+12.4%` | **4 GB: NO-GO** |
| **Gemma 4 K8** | `1536 MiB` (`1173 MiB` · `367`, `%9.6`) | `35.4%` · `[+21.1 / +22.8 / +24.0%]` | `34.7%` · `+21.8%` | `-288.3%` | `36.6%` · `+23.6%` | **≥8 GB: GO (`v2.4+`)** |
| **Gemma 4 K8** | `4096 MiB` (`3528 MiB` · `1105`, `%28.8`) | `67.5%` · `[+40.4 / +43.0 / +44.7%]` | `67.4%` · `+41.3%` | `-69.5%` | `69.3%` · `+44.0%` | **≥12 GB: GÜÇLÜ GO** |
| **Gemma 4 K4** | `512 / 768 MiB` (`72 / 146` exp) | `12.2% / 20.2%` · Muh `+5.9% / +9.7%` | `+5.5% / +9.1%` | `-432% / -294%` | `+6.3% / +10.3%` | **4 GB: NO-GO** |
| **Gemma 4 K4** | `1536 / 4096 MiB` (`367 / 1105` exp) | `36.9% / 68.8%` · Muh **`+17.6% / +30.3%`** | `+16.3% / +27.6%` | `-191% / -49%` | `+18.6% / +31.4%` | **≥8 GB: GO (`v2.4+`)** |
| **Gemma 4 K2** | `512 / 768 MiB` (`72 / 146` exp) | `13.6% / 22.1%` · Muh `+4.0% / +6.3%` | `+3.5% / +5.4%` | `-232% / -198%` | `+4.3% / +6.6%` | **4 GB: NO-GO** |
| **Gemma 4 K2** | `1536 / 4096 MiB` (`367 / 1105` exp) | `39.3% / 71.4%` · Muh `+10.3% / +15.9%` | `+8.2% / +12.3%` | `-133% / -40%` | `+10.7% / +16.4%` | **≥12 GB: Sınırda GO** |
| **Qwen 3.6 K8** | `512 / 768 MiB` (`127 / 257` exp, `%1.2–2.5`) | `10.1% / 16.5%` · `[+2.7..+8.8%]` (Muh `+4.3% / +7.4%`) | `+4.0% / +6.7%` | `-524.8%` | `+4.6% / +7.8%` | **4 GB: NO-GO** |
| **Qwen 3.6 K8** | `1536 / 4096 MiB` (`647 / 1946` exp, `%6.3–19%`) | `30.4% / 58.0%` · Muh `+14.3% / +28.3%` | `+13.2% / +26.6%` | `-248% / -100%` | `+15.4% / +30.0%` | **≥12 GB: GO (`v2.4+`)** |
| **Qwen 3.6 K4** | `512 / 768 / 1536 / 4096 MiB` | Muh `+3.9% / +6.3% / +11.7% / +20.7%` | `+3.3..+17.6%` | `-386..-58%` | `+4.2..+21.6%` | **≥12 GB: GO (`v2.4+`)** |
| **Qwen 3.6 K2** | `512 / 768 / 1536 / 4096 MiB` | Muh `+2.2% / +3.3% / +5.5% / +9.0%` *(köt: `-0.6%..0%`)* | `+1.7..+3.2%` | `-182..-43%` | `+2.6..+10.2%` | **TÜM BÜTÇELER: NO-GO** |

### Suite 3 Kesin Sonuçlar
1. **`Perf-7` 4 GB RTX 3050 Ti üzerinde kesin `NO-GO` (`[RED/KANITLI]`):** `256 MiB` bütçeye `0` expert sığar. `512 MiB` bütçede en iyi senaryo yalnızca `+2.2%..+6.9%` verir. `768 MiB` ise `P3` double-buffer ve `S1` KV mirror'ı ezdiği halde hâlâ `+3.3%..+11.9%` ile `%15` eşiğinin altındadır.
2. **Statik / Yavaş-Epoch Pinning > Dinamik LRU (`[TAHMİN]`):** `static_train_global` (sıfır çalışma-zamanı PCIe aktarımı) her bütçede `dynamic_lfu_hysteresis`'i geçiyor ve `oracle_eval_upper_bound`'a `0.6–3.7 pp` yaklaşıyor. **Naif `dynamic_lru` PCIe Gen3 x4 üzerinde `-40%` ila `-533%` felaket yaratır** — reaktif eviction/promotion kesinlikle yasaklanmalıdır.
3. **≥8–12+ GB GPU'lar için gelecek yönü (`[TAHMİN]`, `[TEST EDİLMEDİ]`):** `free_vram_after_kv_p3 >= 1536 MiB` donanım kapısıyla **Static / Slow-Epoch Split-Free Hot-Pin** `v2.4+` döneminde `K=8/4` için `+17.6%..+43.0%` potansiyel taşır (Qwen 3.6 `K=2`'de ise `d2h_sync` baskınlığı nedeniyle `4096 MiB`'da bile yalnızca `+9.0%`).
4. **`Perf-8` Predictive Expert Prefetch PCIe Gen3 x4 üzerinde kesin `NO-GO` (`[RED/KANITLI]`):** Markov 1. derece tahmincisi statik marjinale göre `+14–25 pp` artış (`%34–46` hit) yakalasa da, Gen3 x4 (`3.14 GB/s`) üzerinden tek soğuk Gemma 4 expert transferi `1.07 ms` sürer — bir CPU expert hesabının (`0.128 ms`) **`8.3×`** katıdır; katman $l$ arkasına gizlenemez. Yalnızca ileride PCIe Gen5 / NVLink / unified memory veya CPU-içi L3 yazılım prefetch'i olarak değerlendirilebilir.

---

## 5. Suite 4 — P3 Crossover & Kuyruk-Batch Matrisi (`[DOĞRULANDI]`)

Kaynak: [`suite4_p3.json`](suite4_p3.json) · Bu suite Phase 4'ün **en yüksek anlık kazançlı kök neden bulgusunu** ortaya çıkardı.

### 5.1 Kök Neden #1: `ARGUS_P3_COALESCE` Varsayılan `0` Olduğu İçin Her Prompt'ta Çift PCIe Aktarımı

`scratch/llama.cpp-next/tools/server/server-context.cpp:4469-4508` içinde `ARGUS_P3_COALESCE` ortam değişkeni ayarlanmadığında varsayılan **`0` (kapalı)** çalışıyor (`rust/crates/argus-core/src/command.rs:660` yalnızca `argusd` üzerinden `"1"` geçiyor). Bu durumda `checkpoint_offsets[] = {4 + n_ubatch, 4}` her `>= 4 + n_ubatch` uzunluğundaki prompt'u (`Gemma 4`: `ub=256` → `L >= 384`; `Qwen 3.6`: `ub=512` → `L >= 768`) iki parçaya bölerek **2. bir tam model P3 PCIe aktarımı** (`12 GiB` / `17 GiB`) tetikliyor:
- **Gemma 4 kaybı:** her prompt'ta **`+3.85` ila `+4.66 saniye`** boşa PCIe aktarımı (`inv=2`).
- **Qwen 3.6 kaybı:** her prompt'ta **`+5.80` ila `+6.06 saniye`** boşa PCIe aktarımı (`inv=2`) — önceki `v2.2.0` `perf2_results.json`'daki `4640 = 4124 + 512 + 4` (`+6.19 s`) hatasının birebir kök nedeni!

### 5.2 Kök Neden #2: Tek Geçişli P3 (`COALESCE=1`) vs `CPU_REPACK` (`P3=OFF`) K-Farkında Kesim Noktası

| Model & `K` | Prompt (tok) | `P3_ON (COALESCE=1)` (ms, `inv=1`) | `P3_ON (COALESCE=0)` (ms, `inv`) | `COALESCE=1` Kurtarımı | `P3_OFF (CPU_REPACK)` (ms) | `P3 (1-pass)` vs `CPU_REPACK` |
|---|---:|---:|---:|---:|---:|---:|
| **Gemma 4 K8** | `256` | `4,426` | `4,342` (`1`) | `-85 ms` | **`3,305`** | `0.747×` *(CPU hızlı)* |
| **Gemma 4 K8** | `512` | `4,505` | `8,586` (`2`) | **`+4,081 ms`** | **`3,661`** | `0.813×` *(CPU hızlı)* |
| **Gemma 4 K8** | `768` | **`4,595`** | `8,704` (`2`) | **`+4,109 ms`** | `6,594` | **`1.435×` *(P3 kazanır)*** |
| **Gemma 4 K8** | `2048` / `4640` / `5200` | **`5,172` / `6,418` / `6,698`** | `9,226` / `10,603` / `11,354` | `+4.05–4.66 s` | `13,405` / `30,042` / `34,711` | **`2.59×` / `4.68×` / `5.18×`** |
| **Gemma 4 K4** | `512` / `1024` / `2048` | `4,440` / **`4,673`** / **`5,128`** | `8,556` / `8,766` / `9,192` | `+4.06–4.12 s` | **`3,097`** / `5,832` / `11,326` | `0.697×` / **`1.248×`** / **`2.209×`** |
| **Gemma 4 K2** | `512` / `768` / `1024` / `2048` | `4,425` / `4,517` / **`4,638`** / **`5,094`** | `8,532` / `8,897` / `9,134` / `9,168` | `+4.07–4.50 s` | **`2,541`** / **`4,426`** / `4,841` / `9,437` | `0.574×` / `0.980×` / **`1.044×`** / **`1.853×`** |
| **Qwen 3.6 K8** | `256` / `512` | `6,136` / `6,189` | `6,056` / `6,115` (`1`) | `-73..-81 ms` | **`3,609` / `4,228`** | `0.588×` / `0.683×` *(CPU hızlı)* |
| **Qwen 3.6 K8** | `768` / `1024` | **`6,262` / `6,299`** | `12,100` / `12,149` (`2`) | **`+5,837–5,850 ms`** | `7,403` / `8,069` | **`1.182×` / `1.281×` *(P3 kazanır)*** |
| **Qwen 3.6 K8** | `2048` / `4640` / `5200` | **`6,602` / `7,237` / `7,366`** | `12,406` / `13,132` / `13,389` | `+5.80–6.02 s` | `16,351` / `38,017` / `44,764` | **`2.48×` / `5.25×` / `6.08×`** |
| **Qwen 3.6 K4** | `512` / `1024` / `2048` | `6,150` / `6,276` / **`6,529`** | `6,112` / `12,189` / `12,509` | `+5.91–5.98 s` | **`3,129` / `5,960`** / `12,455` | `0.509×` / `0.950×` / **`1.908×`** |
| **Qwen 3.6 K2** | `512` / `768` / `1024` / `2048` | `6,137` / `6,198` / `6,253` / **`6,499`** | `6,077` / `12,100` / `12,162` / `12,402` | `+5.90–5.91 s` | **`2,273` / `3,814` / `4,395`** / `9,277` | `0.370×` / `0.615×` / `0.703×` / **`1.427×`** |

**Sınır Etkileri ve Parity Notları:**
- **Batch sınır basamakları (`P3=OFF`):** `512 → 524` geçişi yalnızca `+129–212 ms` eklerken `524 → 768` (`+2.72–3.05 s`) ve `2060 → 2304` (`+2.71–3.68 s`) sıçrar; çünkü `CPU_REPACK` her `ubatch=512` diliminde aktif tüm expertleri DDR4'ten yeniden tarar.
- **Kesin `K`-Farkında Crossover (`none+repack` yerleşik RAM):**
  - **Gemma 4:** `K=8 ≈ 600–640`, `K=4 ≈ 768`, `K=2 ≈ 850–900` token.
  - **Qwen 3.6:** `K=8 ≈ 640`, `K=4 ≈ 1,050–1,100`, `K=2 ≈ 1,350–1,450` token.
  - Mevcut varsayılan `p3_min_tokens = 256` değeri `CPU_REPACK` çağında **her iki modelde ve tüm `K`'larda `256–512` token aralığında `1.2×–3.5×` yavaşlatma** üretiyor!
- **Greedy Parity (`P3=ON` vs `P3=OFF`):**
  - **Qwen 3.6 (`Q4_K_S`):** Doğal dil prompt'unda **`%100` birebir eşit** (`exact=True`) ve `64..1024` sentetik prompt'larda `%100` birebir eşit.
  - **Gemma 4 (`Q4_0`):** Şablonlu `/v1/chat/completions` doğal dil kontrolünde ilk `25` token birebir aynı (`"1. **VRAM Capacity:** The 4 GB capacity is insufficient to hold the model weights (approx. 60 GB in FP16 or "` → `'30'` vs `'15'`), beklenen CPU AVX-512 vs CUDA `Q4_0` biriktirme sırası yuvarlama kırılımı (P3 un-repack bozulması yok). Şablonsuz ham tekrarlı sentetik dizilerde yakın logitler beklendiği gibi erken ayrışıyor.

---

## 6. Suite 5 — 32K / 64K / 128K Uzun Bağlam, KV Mirror & PSI Coexistence (`[DOĞRULANDI]`)

Kaynak: [`suite5_kv_psi.json`](suite5_kv_psi.json) · Güvenlik kapıları: `MemAvailable >= 2048 MiB`, `swap_delta <= 64 MiB`, `iowait <= 15%`, `vram_free >= 256 MiB`. **Her iki modelde tüm bağlamlar (`32K`, `64K`, `128K`) ve tüm doluluklar (`16K`–`96K`) `SKIPPED_RESOURCE_LIMIT` veya OOM tetiklemeden başarıyla tamamlandı.**

| Model & `ctx` | Doluluk | `S1` KV Mirror (`split`) | `p3_bufs` | Peak VRAM (MiB) | Prefill (`tok/s` / s) | Decode `K8` (`tok/s`) | `gpu_act` / `d2h` / `cpu` (ms) | Peak RSS / `MemAvail_min` / `ΔSwap` | `majflt` / `iowait` | PSI (`cpu` / `io` / `mem` ms) | Jitter `p95` / `max` (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **Gemma 4 `32K`** | `16K` | `32K/32K` (`180 MiB`, `sp=0`) | `2` | `2,853` | `760.5` (`21.5 s`) | `17.98` | `19.4` / `12.5` / `34.8` | `14.06G` / `13.33G` / `0.0M` | `4` / `0.19%` | `2,061` / `145` / `11.5` | `0.92` / `3.04` |
| **Gemma 4 `64K`** | `32K` | `64K/64K` (`360 MiB`, `sp=0`) | `2` | `3,069` | `651.0` (`50.3 s`) | `12.79` | `25.9` / `18.0` / `49.5` | `14.47G` / `12.20G` / `0.0M` | `1` / `1.07%` | `6,725` / `1,166` / `27.1` | `1.43` / `6.00` |
| **Gemma 4 `64K`** | `56K` | `64K/64K` (`360 MiB`, `sp=0`) | `2` | `3,081` | `561.3` (`99.8 s`) | `14.69` | `30.7` / `24.1` / `35.8` | `14.72G` / `11.90G` / `0.0M` | `0` / `0.23%` | `6,882` / `601` / `6.7` | `0.67` / `8.91` |
| **Gemma 4 `128K`** | `64K` | `128K/128K` (`720 MiB`, `sp=0`) | **`1`** | `3,375` | `517.3` (`126.7 s`) | `13.23` | `34.0` / `27.1` / `39.9` | `15.30G` / `11.97G` / `0.0M` | `64` / `0.23%` | `5,685` / `507` / `93.9` | `0.31` / `3.12` |
| **Gemma 4 `128K`** | `96K` | `128K/128K` (`720 MiB`, `sp=0`) | **`1`** | `3,375` | `430.8` (`222.9 s`) | `12.13` | **`43.9` / `37.1`** / `36.7` | `15.65G` / `11.58G` / `0.0M` | `0` / `0.27%` | `9,960` / `897` / `74.2` | `0.31` / `17.90` |
| **Qwen 3.6 `32K`** | `16K` | `32K/32K` (`180 MiB`, `sp=0`) | `2` | `2,593` | `855.9` (`19.1 s`) | `21.79` | `17.6` / `12.6` / `25.6` | `18.88G` / `8.30G` / `0.0M` | `9` / `0.17%` | `1,740` / `74` / `6.0` | `0.95` / `5.32` |
| **Qwen 3.6 `64K`** | `32K` | `64K/64K` (`360 MiB`, `sp=0`) | `2` | `2,717` | `760.6` (`43.1 s`) | `21.11` | `20.8` / `15.8` / `23.0` | `19.17G` / `8.42G` / `0.1M` | `68` / `0.35%` | `2,774` / `250` / `81.7` | `0.78` / `2.94` |
| **Qwen 3.6 `64K`** | `56K` | `64K/64K` (`360 MiB`, `sp=0`) | `2` | `2,733` | `651.2` (`86.0 s`) | `19.58` | `25.5` / `20.3` / `21.9` | `19.33G` / `8.20G` / `0.0M` | `1` / `0.22%` | `4,499` / `339` / `29.8` | `0.72` / `4.87` |
| **Qwen 3.6 `128K`** | `64K` | `128K/128K` (`720 MiB`, `sp=0`) | `2` | `3,111` | `481.3` (`136.2 s`) | `15.36` | `31.9` / `21.2` / `27.7` | `19.43G` / `7.64G` / `0.0M` | `856` / `0.37%` | `7,130` / `915` / `64.1` | `0.71` / `9.86` |
| **Qwen 3.6 `128K`** | `96K` | `128K/128K` (`720 MiB`, `sp=0`) | `2` | `3,125` | `372.9` (`257.5 s`) | `13.00` | `36.0` / `25.2` / `32.0` | `19.69G` / **`4.11G`** / `0.0M` | `1` / `1.37%` | **`30,257` / `12,838` / `531.5`** | `1.54` / `11.15` |

### Suite 5 Temel Bulgular
1. **Hibrit `128K` `q4_0` KV zaten `%100` GPU `S1` mirror içine sığıyor:** Gemma 4 (`5` full-attn katman) ve Qwen 3.6 (`10` full-attn + `30` DeltaNet) `131,072` bağlamda bile yalnızca `720.0 MiB` KV mirror kullanıyor (`s1_split_calls = 0`, sıfır CPU `K1` taşma maliyeti). Gemma 4 `128K`'da otomatik `p3_buffers=1` düşüşüyle (`free 455.6 < 664.4 MiB`) OOM'dan temiz biçimde kaçındı; Qwen 3.6 `128K`'da çift tamponlu `p3_buffers=2`'yi korudu (`%99.94` DMA overlap: `wait/load = 158.3 ms / 243.6 s`).
2. **P3 Sonrası `S1` Re-Attach + Final-Layer Gecikmesi:** `96K` dolulukta P3 özeti (`199.8 s` Gemma 4, `243.6 s` Qwen 3.6) ile toplam `prompt_ms` (`222.9 s` / `257.5 s`) arasında **`23.1 s` (Gemma 4)** ve **`13.9 s` (Qwen 3.6)** son-katman + `720 MiB` KV mirror geri-yükleme/bağlama farkı var (`v2.4.0` asenkron re-attach hedefi).
3. **`96K` Uzun Bağlamda Darboğaz Kayması:** Gemma 4 `96K`'da GPU Flash-Attention (`gpu_act=43.9 ms`, `d2h_sync=37.1 ms`) CPU MoE'yi (`36.7 ms`) geçiyor. Bu nedenle `Perf-9` için katman bazlı RAM'e KV taşıma acil değildir; asıl kazanç **prefix/session KV yeniden kullanımı** ve ileride **token-düzeyi seyrek/sıkıştırılmış dikkat** yönündedir.
4. **Qwen 3.6 `128K / 96K` PSI Masaüstü Baskısı:** `19.69 GiB` RSS + `96K` prefill host ara tamponları `MemAvailable`'ı `4.11 GiB`'e çekti; `30.3 s` CPU PSI, `12.8 s` IO PSI, `531.5 ms` bellek PSI ve `11.15 ms` pik wake-up jitter oluştu — **`N5` PSI Coexistence Denetleyicisi (`v2.4.0`)** doğrudan veriyle doğrulandı.

---

## 7. Sıralı Darboğaz Özeti ve Go / No-Go Karar Tablosu

### En Büyük 5 Ölçülü Darboğaz (RTX 3050 Ti 4 GB + i5-11300H + 32 GB DDR4)
1. **CPU MoE DDR4 Bant Genişliği (`K=8/4`):** `Gemma 4` `35.1 ms` (`%73.1`, DDR4'ün `%58.5`'i), `Qwen 3.6` `23.2 ms` (`%62.9`, DDR4'ün `%73.3`'ü).
2. **`d2h_sync_ms` + Heterojen GPU-CPU Kilit Adımı (`K=2` #1 Darboğaz):** Qwen 3.6 `K=2`'de `7.37 ms` (`%38.3`, CPU'yu geçti!), Gemma 4 `K=2`'de `5.76 ms` (`%27.2`).
3. **Kısa/Orta Prefill P3 Aşırı Tetiklenmesi & `COALESCE=0` Çift Aktarımı:** `COALESCE=0` her prompt'ta `+3.85–6.06 s` çalıyor; `p3_min_tokens=256` `256–1024` token aralığında `CPU_REPACK`'ten `1.2–3.5×` yavaş kalıyor (**anlık `v2.2.1` kazanımı**).
4. **Son GPU Split (`lm_head` 262K Vocab GEMV):** `3.25 ms` (Gemma 4, `K=2`'de `%15.4`) / `2.25 ms` (Qwen 3.6, `K=2`'de `%11.7`).
5. **Uzun Bağlam (`64K–96K`) GPU Flash-Attention & PSI Baskısı:** Gemma 4 `96K`'da `gpu_act=43.9 ms`, Qwen 3.6 `96K`'da `30.3 s` CPU / `12.8 s` IO PSI.

### Açık Go / No-Go Karar Matrisi

| Kalem | 4 GB Laptop (`RTX 3050 Ti`) | `≥8–16+ GB` GPU (`[TEST EDİLMEDİ]`) | Hedef Sürüm | Kanıt Özeti |
|---|---|---|---|---|
| **`N2` P3 `COALESCE` Varsayılan + K-Farkında Eşik** | **GÜÇLÜ GO** `[DOĞRULANDI]` | **GO** | **`v2.2.1`** | `3.85–6.06 s` kuyruk aktarımı temizlenir; `256–1024` tok prefill `1.2–3.5×` hızlanır. |
| **`N1` OpenAI `/v1/*` Gateway + Kontrol Düzlemi Temizliği** | **GÜÇLÜ GO** | **GÜÇLÜ GO** | **`v2.2.1`** | Ürün uyumluluğu, GGUF/LoRA cache, tipli config, `argus start --wait`, Rust `bench/profile`. |
| **`Perf-1` `ARGUS_CUDA_GRAPH_EXT` Varsayılan Açma** | **NO-GO** `[RED/KANITLI]` | Tekrar ölçülecek | Opt-in (`0`) | `submit -0.8 ms`, `d2h_sync +0.5 ms` yutuyor; `K=2` `-0.8%..-5.3%` geriliyor. |
| **`Perf-6` Hardware Auto-Tuning** | **GO** `[DOĞRULANDI]` | **GÜÇLÜ GO** | **`v2.3.0`** | Sabit katsayılar (`240/250/275 MiB`, `p3_min_tokens`, `ubatch`, `threads`) yerine ölçülü profil + önbellek. |
| **`N3` GPU-Side Greedy `argmax` Sampling** | **DÜŞÜK ÖNCELİK / KOŞULLU** `[DOĞRULANDI]` | **DÜŞÜK ÖNCELİK** | **`v2.3.0`** | Tavan kazanç yalnızca `0.50–0.55 ms` (`logits_d2h + sample`); asıl maliyet `lm_head` (`2.25–3.25 ms`). |
| **`Perf-7` Expert Residency (Static/Slow-Epoch Hot-Pin)** | **NO-GO** `[RED/KANITLI]` | **GO (`>=1536 MiB` boş VRAM)** `[TAHMİN]` | **`v2.4+`** | 4 GB'da `512 MiB` = `+2.2–6.9%` (`<15%`); `1536–4096 MiB`'da `+17.6–43.0%`. **Naif LRU kesin yasak (`-40%..-533%`).** |
| **`Perf-8` Markov Expert Prefetch (PCIe)** | **NO-GO** `[RED/KANITLI]` | Koşullu (Gen5 / NVLink / Unified) | **`v2.4+`** | Gen3 x4 transferi (`1.07 ms`) CPU hesabından `8.3×` yavaş; saklanamıyor. |
| **`Perf-9` Adaptive KV (Prefix Cache + Async Re-attach)** | **KOŞULLU GO** `[DOĞRULANDI]` | **GO** | **`v2.4.0`** | `128K` hibrit KV zaten `%100` GPU'da (`sp=0`); RAM'e KV taşıma yerine prefix cache & async P3 re-attach (`14–23 s`) öncelikli. |
| **`N5` PSI Coexistence Controller** | **GO** `[DOĞRULANDI]` | **GO** | **`v2.4.0`** | Qwen 3.6 `96K`'da `30.3 s` CPU / `12.8 s` IO PSI ve `MemAvail → 4.1 GiB` doğrulandı. |
| **`Perf-10` / `Perf-11` Server Batching & MoE Spec-Dec** | **NO-GO (4 GB)** | **GO (`v2.5.0`)** `[TEST EDİLMEDİ]` | **`v2.5.0`** | Çoklu istek izolasyonu (`-np > 1`) ve sunucu donanımı gerektirir. |

---

## 8. Somut `v2.2.1` Uygulama Planı *(Onay Bekliyor — Henüz Kodlanmadı)*

Phase 4 verilerine doğrudan dayanan, yüksek ROI ve düşük riskli `v2.2.1` iş paketleri:

### Paket 1 — P3 Kuyruk-Batch Düzeltmesi ve K-Farkında Crossover (`N2`)
- **Dosyalar:** `scratch/llama.cpp-next/tools/server/server-context.cpp` (`argus_coalesce`), `argus_cache/csrc/ggml_layer_prefill.cpp` (`argus_p3_should_engage`), `argus_cache/csrc/argus_config.h`, `integrations/llama.cpp/argus.patch`.
- **Değişiklik:**
  1. `server-context.cpp:4470`: `ARGUS_P3_COALESCE` ortam değişkeni açıkça `"0"` verilmedikçe `argus_layer_prefill_requested()` aktifken varsayılan **`1` (ON)** olsun → doğrudan `llama-server` kullanan herkes `3.85–6.06 s` çift aktarım kaybından kurtulur.
  2. `argus_p3_should_engage`: `p3_adaptive` (varsayılan `"auto"`) modunda yerleşik RAM (`!file_mapped || residency >= 0.50`, yani `CPU_REPACK` / `none+repack`) için taban eşiği `256` yerine **`640`** token'a çek ve aktif `moe_top_k` / `n_expert_used` oranıyla ölçekle (`K=8 → 640`, `K=4 → ~960`, `K=2 → ~1280–1408`; soğuk `mmap` `residency < 0.50` durumunda `64` korunur; kullanıcı açık `ARGUS_P3_MIN_TOKENS=<N>` verirse zorunlu geçerli olur).
  3. **Doğrulama:** Suite 4 matrisinin yeniden koşumu (`256/512/768/1024/2048/4640` × `K8/K4/K2`) → hiçbir uzunlukta `P3=auto` `CPU_REPACK`'ten yavaş kalmaz, `inv <= 1`.

### Paket 2 — OpenAI-Uyumlu `/v1/*` Gateway (`N1`)
- **Dosyalar:** `rust/crates/argusd/src/api.rs`, `rust/crates/argusd/src/chat_proxy.rs`, yeni `rust/crates/argusd/src/openai.rs` (sorumluluk izolasyonu).
- **Değişiklik:**
  1. `POST /v1/chat/completions` (SSE streaming + non-streaming), `GET /v1/models`, `POST /v1/embeddings` uç noktaları.
  2. OpenAI alanlarının eksiksiz aktarımı: `model`, `messages`, `stream`, `stream_options`, `tools`, `tool_choice`, `response_format`, `stop`, `seed`, `temperature`, `top_p`, `max_tokens`, `max_completion_tokens`, `presence_penalty`, `frequency_penalty`, `n`, `user` + isteğe bağlı ARGUS uzantıları (`argus_routing`, `moe_top_k`, `lora_id`).
  3. Mevcut `argusd` güvenlik/çalışma garantileri korunur: Bearer `api_token` auth middleware, `queue_permits`, `slot_lock`, LoRA `last_lora_sig` izolasyonu, `cancel_tx` istemci kopmasında iptal, crash recovery.
  4. **Doğrulama:** `cargo test` içinde mock upstream Axum entegrasyon testleri (SSE stream, `tools`, `response_format`, auth 401, queue 429, LoRA sıfırlama, iptal) + canlı `llama-server` üzerinde OpenAI Python istemci / `curl` testi.

### Paket 3 — Kontrol Düzlemi Önbellek, Tipli Konfigürasyon ve `argus start --wait`
- **Dosyalar:** `rust/crates/argusd/src/api.rs`, `rust/crates/argusd/src/chat_proxy.rs`, `rust/crates/argus-core/src/config.rs`, `rust/crates/argus-core/src/command.rs`, `rust/crates/argus-core/src/model_registry.rs`, `rust/crates/argus-cli/src/main.rs`.
- **Değişiklik:**
  1. `AppState` içinde `(PathBuf, mtime, len)` anahtarlı GGUF `inspect_gguf_layout` önbelleği ve model değişiminde sıfırlanan LoRA registry önbelleği (sıcak istek yolunda tekrarlı disk GGUF / HTTP `/lora-adapters` okuması kalkar).
  2. Gizli env knob'larının tipli `ArgusConfig` (`schema_version = 2`, geriye uyumlu `#[serde(default)]`) ve CLI alanlarına taşınması: `voc_dir`, `cuda_graph_ext`, `decode_profile`, `p3_unrepack_threads`, `dynamic_k_policy`, `ubatch_size`.
  3. `argus start --wait [--timeout <s|180>]`: `/api/status` hazır olana kadar bekler; süreç erken çökerse `llama-server.log` son 40 satırıyla anlamlı hata kodu döner.
  4. `model_registry.rs:72-79`: Sabit 6 model anahtarı yerine genel tokenize/stem + GGUF mimari/prefix eşleştirmesi (`match_mmproj_for_model`).

### Paket 4 — Rust `argus bench` / `argus profile` ve Python Tasfiyesi
- **Dosyalar:** `rust/crates/argus-cli/src/main.rs` (ve küçük `bench.rs` alt modülü), `argus_cache/__init__.py`, `tests/`.
- **Değişiklik:**
  1. `argus profile` (`/props` + `POST /argus/reset` + `/argus/expert-stats` JSON/tablo çıktısı) ve `argus bench` (`K=8/4/2` medyan/p95/IQR, prefill, peak VRAM) Rust CLI komutları.
  2. Parity testleri geçtikten sonra eski Python benchmark kalıntılarının (`benchmarks/profile_decode.py`, `benchmarks/bench_argus.py` vb. + eski `argus_cache/adapters/` ve `argus_cache/voc.py`) kaldırılması; Python'un yalnızca sıfır-bağımlılıklı ince SDK (`argus_cache.ArgusClient`) olarak kalması.
  3. `docs/architecture.md` ve `integrations/llama.cpp/README.md` dokümanlarının `v2.2.1` Rust + `libargus` + OpenAI gateway mimarisiyle birebir senkronizasyonu.
