// Standalone C++17 unit tests for opt-in ARGUS closed-loop Adaptive MTP controller
// (Phase III calibrated: Qwen4 1-layer n=1..2 bounds, verification-duration net-benefit
// modulation, low-K + MTP default block + experimental override, and circuit breaker).
#include "argus_adaptive_mtp.h"

#include <cassert>
#include <cstdio>
#include <cstring>

static void reset_global_mtp_telemetry() {
    auto & t = argus_telemetry_state();
    t.mtp_adaptive_enabled.store(false, std::memory_order_relaxed);
    t.mtp_steps_total.store(0, std::memory_order_relaxed);
    t.mtp_steps_bypassed.store(0, std::memory_order_relaxed);
    t.mtp_drafted_total.store(0, std::memory_order_relaxed);
    t.mtp_accepted_total.store(0, std::memory_order_relaxed);
    t.mtp_last_n_draft.store(0, std::memory_order_relaxed);
    t.mtp_circuit_breaks.store(0, std::memory_order_relaxed);
    t.mtp_low_k_blocked.store(0, std::memory_order_relaxed);
    t.mtp_last_verify_us.store(0, std::memory_order_relaxed);
    t.mtp_last_eff_tok_s_x100.store(0, std::memory_order_relaxed);
}

static void test_default_off_passthrough() {
    reset_global_mtp_telemetry();
    ArgusAdaptiveMtpController ctrl;
    ctrl.reset(false, ARGUS_MTP_TASK_CHAT, 5);
    assert(!ctrl.active);
    assert(ctrl.next_draft_budget(5) == 5);
    ctrl.observe_verification(5, 0, 20.0f); // must be a no-op when OFF
    const auto snap = argus_get_telemetry_snapshot();
    assert(!snap.mtp_adaptive_enabled);
    assert(snap.mtp_steps_total == 0);
    assert(snap.mtp_drafted_total == 0);
}

static void test_qwen4_single_layer_bounds_and_voc_coupling() {
    assert(argus_mtp_infer_task("hello there", 11, false, false, false) == ARGUS_MTP_TASK_CHAT);
    assert(argus_mtp_infer_task("def fib(n): return n", 20, false, false, false) == ARGUS_MTP_TASK_CODE);
    assert(argus_mtp_infer_task("normal prompt", 13, true, false, false) == ARGUS_MTP_TASK_JSON);
    assert(argus_mtp_infer_task("prove theorem x^2 >= 0", 22, false, false, false) == ARGUS_MTP_TASK_MATH);
    assert(argus_mtp_infer_task("hello there", 11, false, true, false) == ARGUS_MTP_TASK_MATH);
    assert(argus_mtp_infer_task("hello there", 11, false, false, true) == ARGUS_MTP_TASK_CODE);

    // 1-layer MTP (Qwen4-35B-A3B): all classes stay within calibrated n=1..2 even with server_cap=6
    const auto b_chat = argus_mtp_bounds_for_task(ARGUS_MTP_TASK_CHAT, 6, 1);
    const auto b_code = argus_mtp_bounds_for_task(ARGUS_MTP_TASK_CODE, 6, 1);
    const auto b_json = argus_mtp_bounds_for_task(ARGUS_MTP_TASK_JSON, 6, 1);
    const auto b_math = argus_mtp_bounds_for_task(ARGUS_MTP_TASK_MATH, 6, 1);
    assert(b_chat.n_min == 1 && b_chat.n_init == 1 && b_chat.n_max == 2);
    assert(b_code.n_min == 1 && b_code.n_init == 2 && b_code.n_max == 2);
    assert(b_json.n_min == 1 && b_json.n_init == 2 && b_json.n_max == 2);
    assert(b_math.n_min == 1 && b_math.n_init == 1 && b_math.n_max == 2);

    ArgusAdaptiveMtpController ctrl;
    ctrl.reset(true, ARGUS_MTP_TASK_CHAT, 6, 1);
    assert(ctrl.current_n_draft == 1 && ctrl.bounds.n_max == 2);
    // VoC-FAST on 1-layer MTP bumps up to 2 (never overshoots to 4..6)
    ctrl.apply_voc_hint(false, true, 6);
    assert(ctrl.bounds.n_max == 2 && ctrl.current_n_draft == 2);
    // VoC-DEEP keeps conservative [1, 2]
    ctrl.apply_voc_hint(true, false, 6);
    assert(ctrl.task_class == ARGUS_MTP_TASK_MATH);
    assert(ctrl.bounds.n_min == 1 && ctrl.bounds.n_max == 2);

    // Multi-layer MTP (3 layers) still allows wider probing when explicitly present
    const auto b_code_3l = argus_mtp_bounds_for_task(ARGUS_MTP_TASK_CODE, 6, 3);
    assert(b_code_3l.n_min == 1 && b_code_3l.n_init == 2 && b_code_3l.n_max == 6);
}

static void test_net_benefit_verify_duration_downshift() {
    reset_global_mtp_telemetry();
    // Simulate L4 Prose physics:
    //   n=1: 33.9 ms/step, 1/1 accepted (~59.0 eff tok/s) -> grows to n=2
    //   n=2: 42.0 ms/step, 1/2 accepted (50% accept looks moderate, but 47.6 eff tok/s < 59.0 * 0.97!)
    // Controller MUST step back down to n=1 based on net tok/s and refuse to re-grow into slower n=2.
    ArgusAdaptiveMtpController ctrl;
    ctrl.reset(true, ARGUS_MTP_TASK_CHAT, 6, 1);
    assert(ctrl.current_n_draft == 1);

    // High acceptance at n=1: 3 steps at 33.9 ms -> grows to n=2
    for (int i = 0; i < 4; ++i) {
        const int b = ctrl.next_draft_budget(6);
        if (b == 2) { break; }
        assert(b == 1);
        ctrl.observe_verification(1, 1, 33.9f);
    }
    assert(ctrl.current_n_draft == 2);

    // Now at n=2: acceptance is 50% (above kShrinkThreshold=0.35!), YET 42.0 ms/step yields 47.6 tok/s << 59.0 tok/s
    for (int i = 0; i < 4; ++i) {
        const int b = ctrl.next_draft_budget(6);
        if (b == 1) { break; }
        assert(b == 2);
        ctrl.observe_verification(2, 1, 42.0f);
    }
    assert(ctrl.current_n_draft == 1);

    // Even if n=1 gets 100% acceptance again, net-grow guard prevents ping-ponging back to measured-slower n=2
    for (int i = 0; i < 4; ++i) {
        const int b = ctrl.next_draft_budget(6);
        assert(b == 1);
        ctrl.observe_verification(1, 1, 33.9f);
    }
    assert(ctrl.current_n_draft == 1);

    const auto snap = argus_get_telemetry_snapshot();
    assert(snap.mtp_last_verify_us > 0);
    assert(snap.mtp_last_eff_tok_s_x100 > 0);
}

static void test_low_k_mtp_guard_and_override() {
    reset_global_mtp_telemetry();
    // Pruning K=8 -> K=2 MUST be blocked by default
    assert(argus_mtp_should_block_low_k(2, 8, false));
    assert(argus_mtp_should_block_low_k(4, 8, false));
    // Full K (8/8) or default (0) is allowed
    assert(!argus_mtp_should_block_low_k(8, 8, false));
    assert(!argus_mtp_should_block_low_k(0, 8, false));
    // Explicit experimental override allows low K
    assert(!argus_mtp_should_block_low_k(2, 8, true));

    ArgusAdaptiveMtpController ctrl;
    ctrl.reset(false, ARGUS_MTP_TASK_CHAT, 4, 1); // even when Adaptive MTP is OFF (Fixed MTP)
    ctrl.block_low_k();
    assert(ctrl.low_k_blocked);
    assert(ctrl.next_draft_budget(4) == 0);
    assert(argus_get_telemetry_snapshot().mtp_low_k_blocked == 1);
}

static void test_multilayer_ema_growth_and_shrink() {
    reset_global_mtp_telemetry();
    ArgusAdaptiveMtpController ctrl;
    ctrl.reset(true, ARGUS_MTP_TASK_CODE, 6, 3);
    assert(ctrl.current_n_draft == 2);

    // High acceptance (100%): grows up to 6
    for (int i = 0; i < 8; ++i) {
        const int b = ctrl.next_draft_budget(6);
        ctrl.observe_verification(b, b);
    }
    assert(ctrl.current_n_draft == 6);

    // Moderate low acceptance (~25%-33%): shrinks without tripping breaker
    for (int i = 0; i < 18; ++i) {
        const int b = ctrl.next_draft_budget(6);
        const int acc = (b >= 6) ? 2 : 1;
        ctrl.observe_verification(b, acc);
    }
    assert(ctrl.current_n_draft >= 1 && ctrl.current_n_draft < 6);
    assert(argus_get_telemetry_snapshot().mtp_circuit_breaks == 0);
}

static void test_circuit_breaker_cooldown_and_recovery_probe() {
    reset_global_mtp_telemetry();
    ArgusAdaptiveMtpController ctrl;
    ctrl.reset(true, ARGUS_MTP_TASK_CODE, 4, 1);
    assert(ctrl.current_n_draft == 2);

    bool tripped = false;
    for (int i = 0; i < 12; ++i) {
        const int b = ctrl.next_draft_budget(4);
        if (b == 0) {
            tripped = true;
            break;
        }
        ctrl.observe_verification(b, 0, 25.0f);
    }
    assert(tripped);
    assert(ctrl.current_n_draft == 0);
    assert(argus_get_telemetry_snapshot().mtp_circuit_breaks == 1);

    int bypassed = 1;
    int probe_budget = 0;
    for (int i = 0; i < 20; ++i) {
        const int b = ctrl.next_draft_budget(4);
        if (b == 0) {
            ++bypassed;
        } else {
            probe_budget = b;
            break;
        }
    }
    assert(bypassed == 16);
    assert(probe_budget == 1);
    assert(ctrl.probe_in_flight);

    ctrl.observe_verification(1, 0, 20.0f);
    assert(!ctrl.probe_in_flight);
    assert(ctrl.current_n_draft == 0);
    assert(ctrl.cooldown_steps == 32);

    for (int i = 0; i < 32; ++i) {
        assert(ctrl.next_draft_budget(4) == 0);
    }
    assert(ctrl.next_draft_budget(4) == 1);
    ctrl.observe_verification(1, 1, 18.0f);
    assert(!ctrl.probe_in_flight);
    assert(ctrl.current_n_draft == 1);
    assert(ctrl.probe_interval == 16);

    const auto snap = argus_get_telemetry_snapshot();
    assert(snap.mtp_adaptive_enabled);
    assert(snap.mtp_steps_bypassed == 48);
    assert(snap.mtp_accepted_total == 1);
    assert(snap.mtp_last_n_draft == 1);
}

int main() {
    test_default_off_passthrough();
    test_qwen4_single_layer_bounds_and_voc_coupling();
    test_net_benefit_verify_duration_downshift();
    test_low_k_mtp_guard_and_override();
    test_multilayer_ema_growth_and_shrink();
    test_circuit_breaker_cooldown_and_recovery_probe();
    std::printf("test_argus_adaptive_mtp: ok\n");
    return 0;
}
