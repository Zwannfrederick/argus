# Auto Memory Fit: first preflight experiment

Base: ARGUS `13b56289ae779700fe691681f422ff8c0b39d6ce`; no runtime defaults changed.
Enable `"memory_fit_preflight": true` in the ARGUS JSON config to test the new guard.
The existing planner keeps its known-architecture path. Before handing an unknown
GGUF layout to llama.cpp's upstream fit, the opt-in guard rejects model weights
that exceed host available RAM plus usable **discrete** VRAM after reserves. On
unified memory it does not add the same physical RAM twice. Unreadable GGUFs,
unknown RAM budget on the upstream fallback, and empty tensor inventory are
reported without guessing. The rejection gives the estimated minimum, budget,
and a smaller-quant alternative; it does not start a backend for the rejected
model or change the user's model, KV format, or context.

This is an intentionally narrow rejection gate, not proof a candidate that
passes will fit. KV/compute sizing for an unknown architecture is still upstream's
job. It does not introduce SSD streaming, storage throughput probing, or an
automatic context retry ladder. On a model switch, the existing service can
still restore the previous working backend. No new disk plan is inferred from
available storage.

Validation: the synthetic oversized GGUF has a sparse 1.2 TB logical payload
(an illustration of 2.4T parameters at 4 bits with no format overhead), with
a 32 GiB RAM / 4 GiB VRAM simulated budget. No actual oversized model is
downloaded or read. The current fallback emits a backend command for this
metadata; the opt-in version refuses. Smaller metadata still reaches upstream
fit without changes to fixed context and KV type; separate cases cover UMA and
missing telemetry. The managed-start test checks an instrumented executable
is not launched. This does not validate physical laptop performance.
