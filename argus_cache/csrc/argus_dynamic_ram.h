// Dynamic RAM watchdog, non-active GGUF page reclaimer, and priority-aware MoE pinning.
// Split out from ggml_layer_prefill.cpp so P3 GPU expert caching and host RAM coexistence stay cleanly isolated.
#pragma once

#include "ggml_layer_prefill.h"

#include <cstddef>
#include <cstdint>

bool argus_moe_is_file_mapped();
bool argus_moe_was_random_advised();
int argus_moe_active_layer_count();
size_t argus_moe_total_host_bytes();
bool argus_moe_is_layer_overflow(int physical_layer);
int argus_moe_open_gguf_fd();

void argus_moe_advise_range(void * ptr, size_t len, bool willneed, bool cold,
                            bool random_access, bool normal_access = false, bool seq_access = false);
void argus_moe_drop_tensor_pages(const ggml_tensor * t, int gguf_fd);
void argus_moe_reclaim_tensor_pages(const ggml_tensor * t);
ArgusMoeLayerResidency argus_moe_probe_avg_residency();
