# S1 mirror in the host's blocks (2026-11-09)

Qwen3.6-35B-A3B heretic Q4_K_S, launcher config (128K ctx, q4_0 KV, P3 + coalesce,
ngram-mod), 85,398 filled tokens with a needle at 30 % depth, 160 tokens out.
RTX 3050 Ti Laptop 4 GB, PCIe Gen3 x4. Script: `mirror_ab.py` (port 8081).

| run | KV placement | mirrored cells | VRAM at end | prefill | decode | needle |
|---|---|---|---|---|---|---|
| native GPU KV (shipped) | llama.cpp's own GPU KV | — | 2653 MiB | 186–189 s | 14.8–15.7 tok/s | found |
| `-nkvo` + q4_0 mirror (new default) | host KV + S1 | 131072 / 131072, 720 MiB | 2721 MiB | 203 s | 13.8 tok/s | found |
| `-nkvo` + F16 mirror (`ARGUS_KV_MIRROR_F16=1`) | host KV + S1 + K1 | 82688 / 131072, 1615 MiB | 3617 MiB | 204 s | 13.4 tok/s | found |

- The quantized mirror holds the whole 128K context in 720 MiB where F16 fitted 82,688
  cells in 1615 MiB, and its output is bit-identical to an F16 mirror of the same values
  (`tests/cpp/test_ggml_split_attention.cpp`).
- With q4_0 KV the shipped config does not need the tiers: native GPU KV is ~10 % faster
  at decode and prefill here. The tiers matter when KV does not fit in VRAM.
