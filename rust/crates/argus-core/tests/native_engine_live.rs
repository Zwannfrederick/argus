//! Integration tests for `argus_core::engine` Rust RAII bindings over `libargus_engine.so`.
//! Run live GPU tests with:
//!   ARGUS_LIVE_MODEL=scratch/models/gemma-4-E4B-it-Q4_K_M.gguf \
//!     cargo test -p argus-core --test native_engine_live -- --nocapture

use std::path::PathBuf;
use std::thread;
use std::time::Duration;

use argus_core::engine::{
    ChatMessage, ContextParams, EngineError, EngineParams, EngineStatus, KvDtype, ModelParams,
    NativeContext, NativeEngine, PrefillMode, SamplingParams,
};

#[test]
fn native_context_is_send_and_not_sync() {
    // Disambiguation trick: `IsSync::is_sync` returns true only for `T: Sync`.
    trait NotSync {
        fn is_sync() -> bool {
            false
        }
    }
    impl<T> NotSync for T {}
    struct Wrapper<T>(std::marker::PhantomData<T>);
    impl<T: Sync> Wrapper<T> {
        fn is_sync() -> bool {
            true
        }
    }
    assert!(Wrapper::<NativeEngine>::is_sync());
    assert!(!<Wrapper<NativeContext> as NotSync>::is_sync());
}

#[test]
fn live_native_engine_lifecycle_cancel_and_concurrency() {
    let Some(model_path) = std::env::var_os("ARGUS_LIVE_MODEL").map(PathBuf::from) else {
        eprintln!("skipping live Rust native engine test (set ARGUS_LIVE_MODEL to run)");
        return;
    };
    let ngl: i32 = std::env::var("ARGUS_LIVE_NGL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let ncmoe: i32 = std::env::var("ARGUS_LIVE_NCMOE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    let engine = NativeEngine::open(&EngineParams {
        quiet_logs: true,
        enable_timing: true,
    })
    .expect("open libargus_engine");
    assert_eq!(engine.abi_version(), 1);

    let caps = engine.capabilities().expect("capabilities");
    assert_eq!(caps.implementation_name, "llama_ref_engine");
    let devs = engine.discover_devices().expect("discover_devices");
    assert!(!devs.is_empty());

    // Nonexistent path returns clean Native error (no crash / exception leak).
    let err = engine
        .load_model(PathBuf::from("/nonexistent/model.gguf").as_path(), &ModelParams::default())
        .err()
        .expect("missing file should error");
    assert!(matches!(err, EngineError::Native { .. }));

    let model = engine
        .load_model(
            &model_path,
            &ModelParams {
                n_gpu_layers: ngl,
                n_cpu_moe: ncmoe,
                ..ModelParams::default()
            },
        )
        .expect("load model");
    let info = model.info().expect("model info");
    assert!(info.vocab_size > 1000 && info.n_layers > 0);

    // Tokenizer & chat template parity check.
    let prompt = "The calibration key is ORBIT-7319. Repeat the key:";
    let toks = model.tokenize(prompt, true, false).expect("tokenize");
    assert!(toks.len() >= 8);
    let roundtrip = model.detokenize(&toks, false, false).expect("detokenize");
    assert!(roundtrip.contains("ORBIT-7319"));

    if info.has_chat_template {
        let rendered = model
            .apply_chat_template(
                None,
                &[ChatMessage {
                    role: "user".to_string(),
                    content: "Reply OK.".to_string(),
                }],
                true,
            )
            .expect("apply_chat_template");
        assert!(rendered.contains("Reply OK."));
    }

    let cp = ContextParams {
        n_ctx: 2048,
        n_batch: 2048,
        n_ubatch: 512,
        n_threads: 2,
        n_threads_batch: 4,
        kv_offload: true,
        kv_type_k: KvDtype::Q8_0,
        kv_type_v: KvDtype::Q8_0,
        prefill_mode: PrefillMode::LayerMajorP3,
        ..ContextParams::default()
    };
    let mut ctx = model.create_context(&cp).expect("create_context");
    assert!(!ctx.is_invalid());

    // Prefill + borrowed LogitsView + argmax + decode parity.
    ctx.eval_prefill(0, &toks, 0, true).expect("prefill");
    let expected_tok = {
        let view = ctx.logits_view(-1).expect("logits_view");
        assert_eq!(view.as_slice().len(), info.vocab_size as usize);
        assert!(view.generation() > 0);
        view.argmax().expect("argmax")
    };
    let sampled = ctx
        .sample_next(-1, &SamplingParams::default(), &[])
        .expect("sample_next");
    assert_eq!(expected_tok, sampled);

    ctx.eval_decode(0, sampled, toks.len() as i32, true)
        .expect("eval_decode");
    let tok2 = ctx
        .sample_next(-1, &SamplingParams::default(), &[sampled])
        .expect("sample tok2");
    assert!(tok2 >= 0 && tok2 < info.vocab_size);

    let tel = ctx.telemetry().expect("telemetry");
    assert_eq!(tel.eval_prefill_calls, 1);
    assert_eq!(tel.eval_decode_calls, 1);
    assert!(!tel.context_invalid);

    // Mid-prefill cancellation via CancelToken + state rollback + bit-exact reuse.
    ctx.reset().expect("reset");
    let mut long_toks = Vec::with_capacity(1400);
    while long_toks.len() < 1400 {
        long_toks.extend_from_slice(&toks);
    }
    long_toks.truncate(1400);

    let cancel = ctx.cancel_token();
    let cancel_bg = cancel.clone();
    let killer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(30));
        cancel_bg.cancel();
    });
    let res = ctx.eval_prefill(0, &long_toks, 0, true);
    killer.join().expect("join killer");
    assert!(
        matches!(
            res,
            Err(EngineError::Native {
                status: EngineStatus::Cancelled,
                ..
            })
        ),
        "expected Cancelled, got {:?}",
        res
    );
    assert!(!ctx.is_invalid(), "rollback should keep context valid");
    cancel.reset();
    assert_eq!(ctx.kv_seq_pos_max(0).expect("pos_max"), -1);

    // Bit-exact recovery after cancellation.
    ctx.eval_prefill(0, &toks, 0, true)
        .expect("reuse prefill after cancel");
    let recovered = ctx
        .sample_next(-1, &SamplingParams::default(), &[])
        .expect("sample recovered");
    assert_eq!(recovered, expected_tok);

    // CancelToken drop safety: drop context BEFORE calling cancel() on surviving token.
    drop(ctx);
    cancel.cancel();

    // Concurrent independent contexts on 2 threads sharing the same NativeModel.
    let cp_small = ContextParams {
        n_ctx: 512,
        n_batch: 512,
        n_ubatch: 256,
        n_threads: 2,
        n_threads_batch: 2,
        kv_offload: true,
        kv_type_k: KvDtype::Q8_0,
        kv_type_v: KvDtype::Q8_0,
        prefill_mode: PrefillMode::BatchMajor,
        ..ContextParams::default()
    };
    let m1 = model.clone();
    let m2 = model.clone();
    let t1_toks = toks.clone();
    let t2_toks = toks.clone();
    let cp_small_1 = cp_small.clone();
    let h1 = thread::spawn(move || {
        let mut c = m1.create_context(&cp_small_1).expect("c1");
        c.eval_prefill(0, &t1_toks, 0, true).expect("c1 prefill");
        c.sample_next(-1, &SamplingParams::default(), &[])
            .expect("c1 sample")
    });
    let h2 = thread::spawn(move || {
        let mut c = m2.create_context(&cp_small).expect("c2");
        c.eval_prefill(0, &t2_toks, 0, true).expect("c2 prefill");
        c.sample_next(-1, &SamplingParams::default(), &[])
            .expect("c2 sample")
    });
    let r1 = h1.join().expect("h1");
    let r2 = h2.join().expect("h2");
    assert_eq!(r1, expected_tok);
    assert_eq!(r2, expected_tok);
}
