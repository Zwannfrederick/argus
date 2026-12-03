#include "argus_expert_stats.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    assert(argc >= 2);
    const std::string trace_path = argv[1];

    // 1. Default-OFF check (env vars unset)
    assert(!argus_expert_stats_enabled());

    // 2. Init with explicit trace path and unsupported-config check (>128 layers)
    argus_expert_stats_init(160, 600, 40, "test_arch|test_model|12345|L160E600", trace_path.c_str());
    {
        const std::string j = argus_expert_stats_to_json();
        assert(j.find("\"unsupported_config\":true") != std::string::npos);
        assert(j.find("n_layers(160)>max(128)") != std::string::npos);
        assert(j.find("n_experts(600)>max(512)") != std::string::npos);
        assert(j.find("default_k(40)>max(32)") != std::string::npos);
    }

    // 3. Re-init with supported config (30 layers, 128 experts, K=8)
    argus_expert_stats_init(30, 128, 8, "gemma4|26B_Q4_0|14000000000|L30E128", trace_path.c_str());
    argus_expert_stats_reset(true, true);

    // 4. Deduplication + CPU/GPU coverage + bounds checks (no OOB, no silent drop)
    argus_expert_stats_begin_step(/*phase=decode*/ 2, /*n_tokens=*/ 1);
    const int32_t ids_cpu[4] = { 3, 7, 15, 31 };
    // Record layer 0 twice in same step -> second call must be deduplicated
    argus_expert_stats_on_host(nullptr, 0, ids_cpu, 4, 1, sizeof(ids_cpu));
    argus_expert_stats_on_host(nullptr, 0, ids_cpu, 4, 1, sizeof(ids_cpu));

    // Stage GPU layer 29 (simulating -ncmoe 29) and commit after sync
    const int32_t ids_gpu[4] = { 10, 20, 30, 40 };
    void * stage = argus_expert_stats_stage_gpu(nullptr, 29, 4, 1, sizeof(ids_gpu), sizeof(ids_gpu));
    assert(stage != nullptr);
    std::memcpy(stage, ids_gpu, sizeof(ids_gpu));
    // Attempting to stage layer 29 again in the same step must be deduplicated (returns nullptr)
    assert(argus_expert_stats_stage_gpu(nullptr, 29, 4, 1, sizeof(ids_gpu), sizeof(ids_gpu)) == nullptr);
    argus_expert_stats_commit_gpu_staged();

    // OOB layer (>=128), OOB expert (>=512), and K > 32 truncation must be counted safely
    argus_expert_stats_on_host(nullptr, 129, ids_cpu, 4, 1, sizeof(ids_cpu));
    int32_t big_k_ids[40];
    for (int i = 0; i < 40; ++i) {
        big_k_ids[i] = (i == 0) ? 999 : (i % 128);
    }
    argus_expert_stats_on_host(nullptr, 5, big_k_ids, 40, 1, sizeof(big_k_ids));

    // Prefill step (1 token prefill -> must go into other_tokens, NOT decode_tokens)
    argus_expert_stats_begin_step(/*phase=prefill*/ 1, /*n_tokens=*/ 1);
    argus_expert_stats_on_host(nullptr, 0, ids_cpu, 4, 1, sizeof(ids_cpu));

    argus_expert_stats_flush();

    // Verify JSON summary
    const std::string j = argus_expert_stats_to_json();
    assert(j.find("\"unsupported_config\":false") != std::string::npos);
    assert(j.find("\"decode_steps\":1") != std::string::npos);
    assert(j.find("\"prefill_steps\":1") != std::string::npos);
    assert(j.find("\"decode_tokens_recorded\":3") != std::string::npos); // layers 0, 29, 5 (layer 0 deduped!)
    assert(j.find("\"other_tokens_recorded\":1") != std::string::npos);
    assert(j.find("\"cpu_layers_observed\":[0,5]") != std::string::npos);
    assert(j.find("\"gpu_layers_observed\":[29]") != std::string::npos);
    assert(j.find("\"oob_layer_events\":1") != std::string::npos);
    assert(j.find("\"oob_expert_events\":1") != std::string::npos);
    assert(j.find("\"truncated_k_events\":1") != std::string::npos);

    // 5. Verify binary trace file header & records
    FILE * fp = std::fopen(trace_path.c_str(), "rb");
    assert(fp != nullptr);
    ArgusExpertTraceHeader hdr{};
    assert(std::fread(&hdr, sizeof(hdr), 1, fp) == 1);
    assert(std::memcmp(hdr.magic, "ARGETRC\0", 8) == 0);
    assert(hdr.version == ARGUS_EXPERT_TRACE_VERSION);
    assert(hdr.endian_magic == ARGUS_EXPERT_TRACE_ENDIAN_MAGIC);
    assert(hdr.header_bytes == sizeof(ArgusExpertTraceHeader));
    assert(hdr.record_bytes == sizeof(ArgusExpertTraceRec));
    assert(hdr.n_layers == 30);
    assert(hdr.n_experts == 128);
    assert(hdr.max_k == ARGUS_EXPERT_TRACE_MAX_K);
    assert(std::string(hdr.model_fingerprint) == "gemma4|26B_Q4_0|14000000000|L30E128");

    std::vector<ArgusExpertTraceRec> recs;
    ArgusExpertTraceRec rec{};
    while (std::fread(&rec, sizeof(rec), 1, fp) == 1) {
        recs.push_back(rec);
    }
    std::fclose(fp);
    assert(recs.size() == 4); // L0 decode, L29 decode (gpu), L5 decode (truncated), L0 prefill
    assert(recs[0].layer == 0 && recs[0].phase == 2 && recs[0].backend_kind == 0 && recs[0].k == 4 && recs[0].ids[2] == 15);
    assert(recs[1].layer == 29 && recs[1].phase == 2 && recs[1].backend_kind == 1 && recs[1].k == 4 && recs[1].ids[3] == 40);
    assert(recs[2].layer == 5 && recs[2].phase == 2 && recs[2].k == 32 && (recs[2].flags & 1u) != 0);
    assert(recs[3].layer == 0 && recs[3].phase == 1 && recs[3].backend_kind == 0);

    // 6. Non-blocking SPSC ring overflow check (pause writer by stopping, fill ring > capacity)
    auto & st = argus_expert_stats_state();
    st.stop_writer();
    st.writer_active.store(true, std::memory_order_release);
    st.ring_head.store(0, std::memory_order_relaxed);
    st.ring_tail.store(0, std::memory_order_relaxed);
    st.trace_dropped_records.store(0, std::memory_order_relaxed);
    st.trace_ring_overflows.store(0, std::memory_order_relaxed);
    ArgusExpertTraceRec dummy{};
    for (size_t i = 0; i < ARGUS_EXPERT_TRACE_RING_CAP + 17; ++i) {
        st.push_trace_nonblocking(dummy);
    }
    assert(st.trace_dropped_records.load() == 17);
    assert(st.trace_ring_overflows.load() == 17);
    st.writer_active.store(false, std::memory_order_release);

    std::printf("expert_stats_unit_test ok\n");
    return 0;
}
