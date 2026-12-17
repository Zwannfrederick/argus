# Building from Source

Zwaan supports two distinct C++ build modes:

1. **Native-Only Build (`ZWAAN_BUILD_REFERENCE=OFF`):** Builds `libzwaan_native_core.so`, `libzwaan_native_runtime.so`, and `libzwaan_native_engine.so` against GGML headers and libraries only — **zero `libllama` source, header, or link dependency**.
2. **Full Transition Build (`ZWAAN_BUILD_REFERENCE=ON`):** Also builds the temporary `libzwaan_engine.so` reference adapter against pinned `llama.cpp` revision `1579b02545274244eb159d204218d8dfab37baf0`.

## 1. Native-Only Engine Build (Zero `libllama`)

Assuming GGML (`libggml.so`, `libggml-base.so`, plus CPU or CUDA backend libraries) is built in `$GGML_BUILD/bin` and headers live in `$GGML_SRC/include`:

```bash
cmake -S engine -B build-native \
  -DCMAKE_BUILD_TYPE=Release \
  -DZWAAN_BUILD_REFERENCE=OFF \
  -DZWAAN_BUILD_LEGACY_ARGUS_LIBS=OFF \
  -DZWAAN_GGML_INCLUDE_DIR="$GGML_SRC/include" \
  -DZWAAN_GGML_LIB_DIR="$GGML_BUILD/bin" \
  -DZWAAN_OUTPUT_DIR="$PWD/build-native/out"

cmake --build build-native -j"$(nproc)"
```

Verify zero `libllama` linkage:

```bash
readelf -d build-native/out/libzwaan_native_*.so | grep NEEDED
nm -D build-native/out/libzwaan_native_*.so | grep -i llama || echo "OK: zero llama symbols"
```

## 2. Rust Control Plane (`zwaan` & `zwaand`)

```bash
cargo build --manifest-path rust/Cargo.toml --release --bins
```

Binaries emitted to `rust/target/release/`:
- `zwaan` (canonical CLI) and `argus` (transition alias)
- `zwaand` (canonical daemon) and `argusd` (transition alias)

## 3. Temporary Reference Backend (`llama.cpp` Transition)

See [`integrations/llama.cpp/README.md`](../../integrations/llama.cpp/README.md) for the exact pinned revision (`1579b02545274244eb159d204218d8dfab37baf0`) and patch contract. Never rename or rewrite `integrations/llama.cpp/argus.patch` mechanically.

## 4. Python Client SDK (Editable Development Install)

```bash
python3 -m pip install --no-build-isolation --no-deps -e .
```

The Python package has zero runtime dependencies (`dependencies = []`).
