# Auto Memory Config (opt-in)

This experiment builds on Auto Memory Fit's existing refusal before backend
launch. It does not change existing numeric context or explicit KV behaviour
when both axes are left as before. Either axis can be opted in independently:
use `--num-ctx auto`, `--kv-cache-type auto` or the corresponding config fields
`"num_ctx":"auto"` and `"kv_cache_type":"auto"`. Existing environment overrides
`ARGUS_NUM_CTX=auto` / `ARGUS_KV_CACHE_TYPE=auto` work too.

- **KV:** A readable, supported causal-attention GGUF must have usable K/V head
  dimensions. Auto KV uses llama.cpp's unquantized F16 baseline. It never tries
  Q8/Q4 to fit. When only context is automatic, an incompatible explicit
  quantized codec is rejected, not replaced.
- **Context:** Start at the lower of the GGUF training context and 32,768.
  Only a typed RAM/VRAM admission rejection can trigger another attempt; halve
  the requested context down to 512 or the model's lower training limit. An
  explicit positive context is not shortened. Context `0` (upstream selection)
  remains valid in the legacy path, but cannot be combined with auto KV because
  it is not an explicit memory budget.
- **Failure:** Missing memory or model evidence, an unvalidated upstream-fit
  placement, non-budget errors, and a wholly over-budget model fail before
  launch. There is no automatic codec downgrade on budget rejection.
- **Scope:** The plan uses the current telemetry and existing analytical
  memory model, not a measured hardware guarantee. No hot/cold KV or
  document-interface changes are included. The auto result describes requested
  backend settings, not realized padding, allocation or output quality.

## Reproduce without a GPU

Install a current Rust toolchain; Python is not needed for the Rust tests. On
Debian/Ubuntu, `build-essential pkg-config libssl-dev curl jq` are useful for
running the project tools and inspecting the CLI JSON.

```bash
cargo test --manifest-path rust/Cargo.toml --locked --workspace
cargo build --manifest-path rust/Cargo.toml --locked -p argus-cli -p argusd
tmp="$(mktemp -d)"
curl -fL 'https://huggingface.co/ggml-org/tiny-llamas/resolve/99dd1a73db5a37100bd4ae633f4cfce6560e1567/stories260K.gguf' -o "$tmp/stories260K.gguf"
printf '%s  %s\n' 047bf46455a544931cff6fef14d7910154c56afbc23ab1c5e56a72e69912c04b "$tmp/stories260K.gguf" | sha256sum -c -
rust/target/debug/argus --config "$tmp/config.json" plan \
  --device cpu --model "$tmp/stories260K.gguf" \
  --num-ctx auto --kv-cache-type auto --free-ram-mib 2048 --json |
  jq '.launch.effective_memory_config'
```

Expect `128`/F16 for this model (head dimension 8); changing the simulated free RAM
to 256 MiB should fail. The simulated RAM option is for `plan` only. On the
target machine first run `plan` without simulated telemetry and inspect the
effective context, codec, and reasons; only then compare a matched explicit
baseline and automatic launch on the same model and hardware.
