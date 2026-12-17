## Summary

<!-- Briefly describe what changed and why. -->

## Linked Issue / RFC

<!-- e.g. Fixes #123 or Related to #45 -->

## Scope & Compatibility

- [ ] Does not leak `llama_*` or `ggml_*` types into `include/zwaan_engine.h`
- [ ] Preserves native independence (`libzwaan_native_*` links zero `libllama`)
- [ ] Public ABI / CLI / env var compatibility checked (or breaking change explicitly documented)
- [ ] No historical benchmark artifacts (`docs/measurements/**`) or `argus.patch` altered unintentionally

## Verification & Correctness

<!-- Paste exact commands run and results (Rust tests, pytest, C99 ABI check, differential verifier). -->

- [ ] Tests pass locally
- [ ] Numerical / correctness checks verified (if touching execution, KV cache, tokenizer, or loader)

## Benchmark Impact (if applicable)

<!-- Separate cold vs. warm runs, state hardware/model/quant/KV dtype, and disclose any outliers. Leave N/A for non-performance PRs. -->

## AI-Assisted Disclosure

- [ ] No significant AI assistance used, OR
- [ ] AI tools assisted with drafting/editing; I have read, understood, and locally verified every change.
