# Public C99 ABI Reference (`include/zwaan_engine.h`)

[`include/zwaan_engine.h`](../../include/zwaan_engine.h) is the single stable public native interface for Zwaan Inference (ABI v1, `41` `zwaan_*` symbols; decoupled from product release versions).

## Core Contracts

1. **Zero Third-Party Leakage:** No `llama_*`, `ggml_*`, or backend-private types appear in the public header.
2. **Versioned POD Structs:** Every parameter and output struct begins with `uint32_t struct_size` and `uint32_t abi_version` (`ZWAAN_ENGINE_ABI_VERSION = 1`). Initialize parameter structs via `zwaan_*_default_params()`. Mismatched versions or undersized structs return `ZWAAN_STATUS_ABI_MISMATCH`.
3. **Opaque Handle Ownership:**
   - `zwaan_engine_t` -> owns runtime and device discovery
   - `zwaan_model_t` -> owns immutable weights and tokenizer metadata
   - `zwaan_context_t` -> owns mutable KV/recurrent/staging execution state
   Destroy contexts before their parent model, and models before their parent engine. Freeing `NULL` is a safe no-op.
4. **Borrowed Logits Lifetime:** `zwaan_logits_view_t.data` is borrowed from the context and valid **only** until the next mutating call (`zwaan_eval_*`, `zwaan_kv_rollback`, `zwaan_context_reset`, `zwaan_context_free`). Never write to or free `data`.
5. **Thread Safety:**
   - `zwaan_engine_t` and immutable `zwaan_model_t` are safe to share across threads.
   - `zwaan_context_t` requires external serialization per context (`Send + !Sync` in Rust), while independent contexts run concurrently.
   - `zwaan_context_cancel()` and `zwaan_context_reset_cancel()` are lock-free and safe from any thread.
   - `zwaan_context_set_abort_callback()` enforces a teardown barrier before returning so `user_data` lifetime is deterministic.
6. **Exception Firewall & Context Invalidation:**
   - No C++ exception ever crosses the ABI boundary.
   - Unrecoverable mid-prefill abort/state faults mark the context invalid (`zwaan_context_is_invalid(ctx) == true`), causing subsequent evaluations to return `ZWAAN_STATUS_CONTEXT_INVALID` until the caller destroys and recreates the context.

## Minimal C99 Example

```c
#include "zwaan_engine.h"
#include <stdio.h>

int main(void) {
    zwaan_engine_params_t ep = zwaan_engine_default_params();
    ep.quiet_logs = true;

    zwaan_engine_t *engine = NULL;
    if (zwaan_engine_create(&ep, &engine) != ZWAAN_STATUS_OK) {
        fprintf(stderr, "init failed: %s\n", zwaan_last_error_message());
        return 1;
    }

    zwaan_engine_capabilities_t caps = { sizeof(caps), ZWAAN_ENGINE_ABI_VERSION, 0, 0, {0}, {0} };
    if (zwaan_engine_get_capabilities(engine, &caps) == ZWAAN_STATUS_OK) {
        printf("impl=%s backend=%s\n", caps.implementation_name, caps.backend_name);
    }

    zwaan_engine_free(engine);
    return 0;
}
```
