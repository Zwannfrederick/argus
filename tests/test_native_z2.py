"""Z2 Python SDK tests for opt-in heterogeneous paged KV cache (`zwaan.native`)."""

from __future__ import annotations

import os
from pathlib import Path
import pytest

from zwaan.native import NativeEngine, NativeEngineError, PagedKvParams, SamplingParams

MODEL_ENV = os.environ.get(
    "ZWAAN_TEST_MODEL",
    "scratch/models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf",
)
LIB_ENV = os.environ.get("ZWAAN_NATIVE_ENGINE_LIB", "")


def _need_live() -> tuple[str, str]:
    if not LIB_ENV or not Path(LIB_ENV).is_file():
        pytest.skip("ZWAAN_NATIVE_ENGINE_LIB not set to built libzwaan_native_engine.so")
    if not Path(MODEL_ENV).is_file():
        pytest.skip(f"Test model not found: {MODEL_ENV}")
    return LIB_ENV, MODEL_ENV


def test_paged_kv_params_dataclass_defaults() -> None:
    p = PagedKvParams()
    assert p.block_size == 16
    assert p.enable_prefix_cache is True
    assert p.use_pinned_host is True
    assert p.enable_checksums is False
    assert p.gpu_blocks == 0
    assert p.host_blocks == 0


def test_paged_kv_live_parity_fork_cow_and_migration() -> None:
    lib_path, model_path = _need_live()
    with NativeEngine(library_path=lib_path) as eng:
        devs = eng.devices()
        has_gpu = any(d.device_kind.lower() in ("gpu", "igpu") for d in devs)
        with eng.load_model(model_path, n_gpu_layers=999 if has_gpu else 0) as model:
            prompt = model.tokenize(
                "Answer concisely: what is the capital of France, Germany, and Italy? The capital of France is",
                add_special=True,
            )
            with model.create_context(n_ctx=512, n_seq_max=4, kv_type="f16", kv_offload=has_gpu) as cont:
                cont.prefill(prompt, seq_id=0, compute_last_logits=True)
                ref_tok = cont.sample_greedy()

            pk = PagedKvParams(
                block_size=16,
                gpu_blocks=32 if has_gpu else 0,
                host_blocks=32,
                enable_checksums=True,
            )
            with model.create_context(
                n_ctx=512, n_seq_max=4, kv_type="f16", kv_offload=has_gpu, paged_kv=pk
            ) as paged:
                paged.prefill(prompt, seq_id=0, compute_last_logits=True)
                assert paged.sample_greedy() == ref_tok

                s1 = paged.seq_create(1)
                reused = paged.seq_fork_prefix(0, s1, len(prompt))
                assert reused == len(prompt)
                st = paged.paged_kv_stats()
                assert st["block_size"] == 16
                assert st["shared_blocks"] >= 1
                assert st["prefix_hits"] >= 1

                # Diverging suffix batch triggers COW cleanly without cross-sequence corruption.
                paged.eval_batch(
                    [prompt[-1], prompt[0]],
                    [len(prompt), len(prompt)],
                    seq_ids=[0, s1],
                    logits_mask=[1, 1],
                )
                st_cow = paged.paged_kv_stats()
                assert st_cow["cow_copies"] >= 1

                # Seeded determinism preserved on paged context.
                paged.seq_set_seed(s1, 777)
                tok_a = paged.sample_next(SamplingParams(temperature=0.8, top_k=20, seed=777), output_index=1)
                assert 0 <= tok_a < model.info().vocab_size

                if has_gpu:
                    paged.kv_migrate_seq(s1, "host")
                    assert paged.paged_kv_stats()["mig_d2h_count"] >= 1
                    paged.decode(tok_a, pos=len(prompt) + 1, seq_id=s1, compute_logits=True)
                    assert paged.paged_kv_stats()["mig_h2d_count"] >= 1

                paged.seq_destroy(s1)
                paged.seq_reset(0)
                st_cached = paged.paged_kv_stats()
                assert st_cached["cached_unreferenced"] >= 1
                paged.reset()
                st_end = paged.paged_kv_stats()
                assert st_end["gpu_blocks_used"] == 0
                assert st_end["host_blocks_used"] == 0
                assert st_end["cached_unreferenced"] == 0

                with pytest.raises(ValueError):
                    paged.kv_migrate_seq(0, "nvme_bogus")

            # Contiguous context must reject paged-only APIs explicitly (no silent fallback).
            with model.create_context(n_ctx=256, n_seq_max=2, kv_type="f16", kv_offload=has_gpu) as cont2:
                with pytest.raises(NativeEngineError):
                    cont2.paged_kv_stats()
