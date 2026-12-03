"""Disjoint Train/Eval prompt corpora and deterministic long-context generators for ARGUS Phase 4.

Strict invariant: every Train prompt SHA-256 hash is disjoint from every Eval prompt SHA-256 hash.
No evaluation trace is ever scored using statistics fitted on itself.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Tuple


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Train / Eval prompt sets (strictly disjoint topics, codebases, and problems)
# ---------------------------------------------------------------------------

TRAIN_PROMPTS: Dict[str, List[str]] = {
    "code": [
        (
            "Write a lock-free single-producer single-consumer ring buffer in C++17 using "
            "std::atomic acquire/release semantics with power-of-two capacity, cache-line padding "
            "to prevent false sharing, and explicit drop counters on overflow. Explain the memory "
            "ordering guarantees concisely."
        ),
        (
            "Implement an idiomatic Rust async connection pool using tokio::sync::Semaphore and "
            "RAII guard drop semantics that returns healthy connections or discards broken ones "
            "without holding a mutex across .await points."
        ),
        (
            "Explain how Linux mmap page cache reclamation interacts with POSIX_MADV_RANDOM, "
            "POSIX_MADV_DONTNEED, and memory pressure PSI stalls when streaming 18 GB model weights "
            "on a 32 GB RAM workstation."
        ),
        (
            "Debug a subtle CUDA stream synchronization race where an async cudaMemcpyAsync H2D "
            "overwrites a pinned bounce buffer before the prior DMA stream finishes reading it. "
            "Provide the minimal cudaEventRecord/cudaEventSynchronize fix."
        ),
    ],
    "chat_tr_en": [
        (
            "Bir masaüstü Linux sisteminde GPU 4 GB VRAM ile sınırlıysa ve 30B parametreli bir MoE "
            "modeli çalıştırıyorsak, PCIe bant genişliği ve DDR4 bellek bant genişliği arasındaki "
            "dengeyi günlük bir dille ama teknik doğrulukla açıkla."
        ),
        (
            "Compare SQLite WAL mode, DuckDB, and PostgreSQL for storing local time-series "
            "hardware telemetry at 10 Hz on a developer laptop. Focus on write amplification, "
            "crash recovery, and query ergonomics."
        ),
        (
            "Kısa bir teknik değerlendirme yaz: bir HTTP API tasarımında durum değiştiren (reset) "
            "işlemler neden GET yerine POST endpoint'i üzerinden yapılmalıdır? Cache, retry ve "
            "tarayıcı ön-yükleme risklerini özetle."
        ),
        (
            "Summarize the trade-offs between statically pinning hot weights in VRAM versus "
            "dynamically promoting and evicting weights over PCIe Gen3 x4 during autoregressive "
            "token decoding."
        ),
    ],
    "math_reasoning": [
        (
            "A server processes tokens in micro-batches of 512. Suppose a prompt has N = 4640 tokens. "
            "Show step by step how many full micro-batches and remainder tokens occur, and compute "
            "the exact percentage of redundant weight streaming if a remainder batch of 512 tokens "
            "triggers a second full pass over 17.4 GiB of experts."
        ),
        (
            "Let X be a discrete random variable over E = 128 experts where the top 16 experts carry "
            "probability mass p and the remaining 112 experts are uniform. Derive the exact formula "
            "for the normalized Shannon entropy H(X) / log2(128) as a function of p, and evaluate "
            "it numerically at p = 0.25, 0.50, and 0.75."
        ),
        (
            "Suppose a layer selects K = 8 distinct experts without replacement from 128, and a cache "
            "holds C experts that cover fraction h of marginal selections independently. Approximate "
            "the probability that all K = 8 experts hit the cache simultaneously for h = 0.5, 0.7, "
            "and 0.9, and explain why partial hits still incur CPU dispatch overhead."
        ),
        (
            "Prove that for positive durations a_i (GPU) and b_i (CPU) overlapped in parallel per "
            "layer i = 1..L, sum_i max(a_i, b_i) >= max(sum_i a_i, sum_i b_i), and construct a "
            "concrete 2-layer example where strict inequality holds."
        ),
    ],
}

EVAL_PROMPTS: Dict[str, List[str]] = {
    "code": [
        (
            "Implement a bounded arena allocator in C11 with 64-byte alignment, O(1) bump "
            "allocation, watermark save/restore checkpoints, and overflow detection without "
            "undefined pointer arithmetic."
        ),
        (
            "Write a Rust parser for a fixed-size binary telemetry header containing magic bytes, "
            "version, endianness sentinel 0x01020304, record byte length, and UTF-8 fingerprint "
            "fields using only the standard library and explicit Result error variants."
        ),
        (
            "Analyze why capturing a CUDA Graph fails when a kernel invokes cudaStreamSynchronize "
            "or cudaEventRecord across external streams, and show how cudaStreamIsCapturing guards "
            "optional profiler instrumentation safely."
        ),
        (
            "Design a deterministic Python benchmark harness that enforces A/B/A interleaving, "
            "detects GPU thermal clock throttling via NVML, and reports median, p95, and IQR "
            "rather than relying on single-run averages."
        ),
    ],
    "chat_tr_en": [
        (
            "Büyük dil modellerinde uzun bağlam (64K–128K token) çalışırken KV cache sıkıştırması "
            "ve CPU/GPU hibrit KV yansıtması (mirroring) arasındaki bellek-hız ödünleşimini net "
            "örneklerle anlat."
        ),
        (
            "Explain how Linux Pressure Stall Information (PSI) metrics under /proc/pressure/memory "
            "and /proc/pressure/io distinguish harmless page cache eviction from genuine desktop "
            "responsiveness degradation."
        ),
        (
            "Bir yazılım ekibi neden bir optimizasyon mimarisine geçmeden önce 'karar kapısı' "
            "(Go/No-Go gate) ve gerçek trace-replay simülasyonu kullanmalıdır? Yanlış pozitif "
            "benchmark tuzaklarına 3 somut örnek ver."
        ),
        (
            "Outline the key engineering differences between serving interactive single-user "
            "completions on a 4 GB laptop GPU versus continuous-batched multi-tenant inference "
            "on a 48 GB datacenter GPU."
        ),
    ],
    "math_reasoning": [
        (
            "A quantized MoE model has 30 layers, 128 experts per layer, and each expert occupies "
            "3.19 MiB. A GPU offers a gross cache budget B MiB, from which 240 MiB is consumed by "
            "compute scratch buffers and 8% of B by allocator padding. Derive the integer number "
            "of cached experts as a function of B for B in {256, 512, 768, 1536, 4096}."
        ),
        (
            "During token generation, CPU DDR4 delivers 42.2 GB/s and PCIe Gen3 x4 delivers "
            "3.14 GB/s. If a single expert weighs 3.19 MiB and CPU compute achieves 80% of DDR4 "
            "bandwidth while GPU GDDR6 achieves 100 GB/s, compute the break-even number of reuse "
            "hits required to amortize a single PCIe promotion of one expert."
        ),
        (
            "Given a two-state Markov chain between consecutive layers with stay probability 0.65 "
            "and transition probability 0.35, calculate the stationary distribution and the 2-step "
            "transition matrix. Show every arithmetic step."
        ),
        (
            "Suppose decoding 1 token takes 20.0 ms total: 10.5 ms CPU MoE, 4.5 ms GPU compute, "
            "2.8 ms final sync and logits transfer, and 2.2 ms sampling and host overhead. By "
            "Amdahl's law, what is the maximum theoretical speedup if CPU MoE time is reduced by "
            "30%, 50%, or 100%?"
        ),
    ],
}


def build_rag_prompt(split: str, idx: int, target_tokens: int) -> str:
    """Build a deterministic, realistic multi-document technical RAG prompt of ~target_tokens
    tokens with unique embedded facts so Train and Eval corpora share zero documents."""
    # ~4 chars per token on English/technical prose -> ~3.8 chars/tok conservative
    corpus_tag = "TRAIN_CORPUS_ALPHA" if split == "train" else "EVAL_CORPUS_OMEGA"
    topics_train = [
        ("Cryogenic RF Cavities", "superconducting niobium resonators", "helium bath stability", "Q-factor 2.4e10"),
        ("Marine Acoustic Arrays", "hydrophone beamforming latency", "salinity thermocline refraction", "sonar drift 0.14 deg"),
    ]
    topics_eval = [
        ("Geothermal Well Logging", "downhole fiber-optic Raman thermometry", "silica scaling rate", "reservoir pressure 31.8 MPa"),
        ("Orbital Star Trackers", "centroid sub-pixel estimation", "stray-light baffle attenuation", "attitude jitter 1.7 arcsec"),
    ]
    bank = topics_train if split == "train" else topics_eval
    title, sub1, sub2, metric = bank[idx % len(bank)]

    sections: List[str] = [
        f"System Technical Dossier [{corpus_tag} #{idx + 1}: {title}]\n"
        f"You are analyzing an engineering log archive. Read all sections carefully and answer "
        f"the synthesis question at the end with exact citations.\n"
    ]
    needle_code = f"KEY-{corpus_tag[:2]}-{idx + 1}-{(target_tokens // 100) * 7 + 19}"
    target_chars = int(target_tokens * 3.7)
    sec_id = 1
    while sum(len(s) for s in sections) < target_chars:
        marker = ""
        if sec_id == 12:
            marker = f" CRITICAL CALIBRATION ANCHOR: reference_code={needle_code}, nominal_metric={metric}."
        sections.append(
            f"\n### Document Section {sec_id:03d} ({title} / {corpus_tag})\n"
            f"Telemetry run R-{idx + 1}-{sec_id:03d} recorded {sub1} under controlled thermal step "
            f"{20 + (sec_id % 17)} C while monitoring {sub2}. Measured variance stayed within "
            f"{0.12 + (sec_id % 9) * 0.03:.2f}% across {128 + (sec_id % 5) * 64} sample windows. "
            f"Subsystem diagnostics verified buffer alignment, checksum parity 0x{(sec_id * 2654435761) & 0xFFFF:04X}, "
            f"and zero dropped frames across channel group {(sec_id % 8) + 1}.{marker}\n"
        )
        sec_id += 1

    sections.append(
        f"\nQuestion: Identify the CRITICAL CALIBRATION ANCHOR reference_code and nominal_metric "
        f"for {title}, explain how {sub1} and {sub2} relate across the archive, and provide a "
        f"concise 3-bullet engineering summary."
    )
    return "".join(sections)


def build_prompt_of_length(target_tokens: int, seed_tag: str = "p3") -> str:
    """Build deterministic non-repetitive prose targeting an approximate token count for P3
    crossover & boundary testing (actual tokenized `prompt_n` is always read from server timings)."""
    # Use varied vocabulary so KV / routing isn't degenerate repetition of a single word
    vocab_bank = [
        "architecture", "bandwidth", "calibration", "deterministic", "execution", "fragmentation",
        "gradient", "heterogeneous", "instrumentation", "journal", "kernel", "latency",
        "memory", "network", "overlap", "pipeline", "quantization", "residency",
        "scheduler", "telemetry", "unified", "variance", "workload", "yielding",
        "allocation", "boundary", "coherence", "dispatch", "entropy", "footprint",
        "graph", "histogram", "isolation", "jitter", "layer", "mirror",
        "node", "offset", "prefetch", "queue", "roofline", "synchronization",
    ]
    lines = [
        f"Benchmark context tag={seed_tag} target={target_tokens}. "
        f"Summarize the main bottleneck described in the following technical observations:\n"
    ]
    # Empirically ~1.25 tokens per word + punctuation; calibrate tightly in caller if needed
    n_words_est = max(24, int(target_tokens * 0.72))
    idx = 0
    while idx < n_words_est:
        chunk = []
        for j in range(16):
            w = vocab_bank[(idx + j * 7 + (idx // 16) * 3) % len(vocab_bank)]
            chunk.append(f"{w}_{(idx + j) % 97}" if j == 3 else w)
        lines.append(" ".join(chunk) + ".\n")
        idx += 16
    lines.append("Answer concisely in one sentence.")
    return "".join(lines)


def get_train_eval_corpus(
    include_long_rag: bool = True, rag_tokens: Tuple[int, ...] = (4096, 16384)
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Return (train_items, eval_items) with verified disjoint SHA-256 prompt hashes."""
    train_items: List[Dict[str, object]] = []
    eval_items: List[Dict[str, object]] = []

    for wl, prompts in TRAIN_PROMPTS.items():
        for i, p in enumerate(prompts):
            train_items.append(
                {
                    "split": "train",
                    "workload": wl,
                    "id": f"train_{wl}_{i}",
                    "prompt": p,
                    "sha256": sha256_text(p),
                    "enable_thinking": wl == "math_reasoning",
                    "max_tokens": 96 if wl == "math_reasoning" else 64,
                }
            )
    for wl, prompts in EVAL_PROMPTS.items():
        for i, p in enumerate(prompts):
            eval_items.append(
                {
                    "split": "eval",
                    "workload": wl,
                    "id": f"eval_{wl}_{i}",
                    "prompt": p,
                    "sha256": sha256_text(p),
                    "enable_thinking": wl == "math_reasoning",
                    "max_tokens": 96 if wl == "math_reasoning" else 64,
                }
            )

    if include_long_rag:
        for i, tok_len in enumerate(rag_tokens):
            pt = build_rag_prompt("train", i, tok_len)
            pe = build_rag_prompt("eval", i, tok_len)
            train_items.append(
                {
                    "split": "train",
                    "workload": f"long_rag_{tok_len}",
                    "id": f"train_rag_{tok_len}_{i}",
                    "prompt": pt,
                    "sha256": sha256_text(pt),
                    "enable_thinking": False,
                    "max_tokens": 64,
                }
            )
            eval_items.append(
                {
                    "split": "eval",
                    "workload": f"long_rag_{tok_len}",
                    "id": f"eval_rag_{tok_len}_{i}",
                    "prompt": pe,
                    "sha256": sha256_text(pe),
                    "enable_thinking": False,
                    "max_tokens": 64,
                }
            )

    train_hashes = {x["sha256"] for x in train_items}
    eval_hashes = {x["sha256"] for x in eval_items}
    assert not (train_hashes & eval_hashes), "FATAL: Train/Eval corpus overlap!"
    return train_items, eval_items
