// Zwaan Native Heterogeneous Paged KV Cache — Prefix Sharing, COW,
// Heterogeneous Migration & Transactional Batch Execution (Z2.2, Z2.3, Z2.5).
// Zero llama.cpp dependencies (wraps ZwaanBufferPool + libggml directly).

#include "zwaan_paged_kv.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace zwaan::native {

namespace {

inline bool set_err(std::string * err_out, const std::string & msg) {
    if (err_out) { *err_out = msg; }
    return false;
}

inline uint64_t hash_mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

inline uint64_t hash_bytes(uint64_t h, const void * data, size_t len) {
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return hash_mix(h, len);
}

inline uint64_t hash_str(uint64_t h, const std::string & s) {
    return hash_bytes(h, s.data(), s.size());
}

} // namespace

bool PrefixIdentity::operator==(const PrefixIdentity & o) const {
    return isolation_domain == o.isolation_domain
        && model_sha256     == o.model_sha256
        && model_revision   == o.model_revision
        && arch_kind        == o.arch_kind
        && rope_config      == o.rope_config
        && adapter_id       == o.adapter_id
        && exec_config      == o.exec_config
        && type_k           == o.type_k
        && type_v           == o.type_v
        && block_size       == o.block_size
        && pos_start        == o.pos_start
        && token_ids        == o.token_ids;
}

uint64_t PagedKvCache::hash_prefix_locked(const PrefixIdentity & id) const {
    if (fault_.force_hash_collision) {
        return 0xC0111DE5ULL;
    }
    uint64_t h = 14695981039346656037ULL;
    h = hash_str(h, id.isolation_domain);
    h = hash_str(h, id.model_sha256);
    h = hash_str(h, id.model_revision);
    h = hash_str(h, id.arch_kind);
    h = hash_str(h, id.rope_config);
    h = hash_str(h, id.adapter_id);
    h = hash_str(h, id.exec_config);
    h = hash_mix(h, static_cast<uint64_t>(id.type_k));
    h = hash_mix(h, static_cast<uint64_t>(id.type_v));
    h = hash_mix(h, id.block_size);
    h = hash_mix(h, static_cast<uint64_t>(static_cast<uint32_t>(id.pos_start)));
    if (!id.token_ids.empty()) {
        h = hash_bytes(h, id.token_ids.data(), id.token_ids.size() * sizeof(int32_t));
    } else {
        h = hash_mix(h, 0);
    }
    return h;
}

PrefixIdentity PagedKvCache::make_block_prefix_id_locked(int32_t seq_id, uint32_t logical_blk, uint32_t n_valid) const {
    const SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    PrefixIdentity id;
    id.isolation_domain = sq.isolation_domain.empty() ? default_private_domain(seq_id, sq.seq_gen) : sq.isolation_domain;
    id.model_sha256     = cfg_.model_sha256;
    id.model_revision   = cfg_.model_revision;
    id.arch_kind        = cfg_.arch_kind;
    id.rope_config      = cfg_.rope_config;
    id.adapter_id       = cfg_.adapter_id;
    id.exec_config      = cfg_.exec_config;
    id.type_k           = cfg_.type_k;
    id.type_v           = cfg_.type_v;
    id.block_size       = cfg_.block_size;
    id.pos_start        = static_cast<int32_t>(logical_blk * cfg_.block_size);
    const size_t end_tok = std::min<size_t>(sq.token_ids.size(), static_cast<size_t>(id.pos_start) + n_valid);
    id.token_ids.assign(sq.token_ids.begin(), sq.token_ids.begin() + static_cast<std::ptrdiff_t>(end_tok));
    return id;
}

PagedKvStatus PagedKvCache::copy_all_layers_locked(
        KvTier                 src_tier,
        uint32_t               src_slot,
        KvTier                 dst_tier,
        uint32_t               dst_slot,
        uint32_t               n_rows,
        bool                   async_transfer,
        ggml_backend_event_t * out_event,
        std::string *          err_out) {
    if (out_event) { *out_event = nullptr; }
    if (n_rows == 0) { return PagedKvStatus::Ok; }
    if (n_rows > cfg_.block_size) {
        set_err(err_out, "copy n_rows exceeds block_size");
        return PagedKvStatus::InvalidArgument;
    }
    const int32_t copy_idx = copy_calls_++;
    if (fault_.fail_copy_on_call >= 0 && copy_idx == fault_.fail_copy_on_call) {
        set_err(err_out, "injected KV copy/transfer failure");
        return PagedKvStatus::TransferFailed;
    }

    const TierSlab & src = slab(src_tier);
    const TierSlab & dst = slab(dst_tier);
    if (src_slot >= src.total_blocks || dst_slot >= dst.total_blocks) {
        set_err(err_out, "KV copy slot index out of bounds");
        return PagedKvStatus::InvalidArgument;
    }
    const bool use_gpu_stream = (src_tier == KvTier::Gpu || dst_tier == KvTier::Gpu) && gpu_backend_ != nullptr;

    for (int32_t il = 0; il < static_cast<int32_t>(cfg_.n_layers); ++il) {
        for (int is_v = 0; is_v < 2; ++is_v) {
            const bool is_k = (is_v == 0);
            size_t src_off = 0, src_full = 0, dst_off = 0, dst_full = 0;
            if (!try_get_slab_offset_locked(src_tier, src_slot, il, is_k, src_off, src_full) ||
                !try_get_slab_offset_locked(dst_tier, dst_slot, il, is_k, dst_off, dst_full)) {
                set_err(err_out, "KV copy offset overflow");
                return PagedKvStatus::IntegerOverflow;
            }
            const size_t nbytes = static_cast<size_t>(n_rows) * (is_k ? k_row_bytes_ : v_row_bytes_);
            ggml_tensor * st = is_k ? src.k_layers[static_cast<size_t>(il)] : src.v_layers[static_cast<size_t>(il)];
            ggml_tensor * dt = is_k ? dst.k_layers[static_cast<size_t>(il)] : dst.v_layers[static_cast<size_t>(il)];

            if (src_tier == KvTier::Host && dst_tier == KvTier::Host) {
                const uint8_t * sp = static_cast<const uint8_t *>(st->data) + src_off;
                uint8_t *       dp = static_cast<uint8_t *>(dt->data) + dst_off;
                if (sp != dp) { std::memcpy(dp, sp, nbytes); }
            } else if (src_tier == KvTier::Host && dst_tier == KvTier::Gpu) {
                const uint8_t * sp = static_cast<const uint8_t *>(st->data) + src_off;
                if (async_transfer && gpu_backend_) {
                    ggml_backend_tensor_set_async(gpu_backend_, dt, sp, dst_off, nbytes);
                } else {
                    ggml_backend_tensor_set(dt, sp, dst_off, nbytes);
                }
            } else if (src_tier == KvTier::Gpu && dst_tier == KvTier::Host) {
                uint8_t * dp = static_cast<uint8_t *>(dt->data) + dst_off;
                if (async_transfer && gpu_backend_) {
                    ggml_backend_tensor_get_async(gpu_backend_, st, dp, src_off, nbytes);
                } else {
                    ggml_backend_tensor_get(st, dp, src_off, nbytes);
                }
            } else {
                // Gpu -> Gpu copy via temporary lightweight 2D tensor views on gpu_backend_.
                if (gpu_backend_) {
                    std::vector<uint8_t> meta(ggml_tensor_overhead() * 4 + 256);
                    ggml_init_params gp{ meta.size(), meta.data(), true };
                    ggml_context * tmp_ctx = ggml_init(gp);
                    if (!tmp_ctx) {
                        set_err(err_out, "ggml_init failed for GPU->GPU view copy");
                        return PagedKvStatus::OutOfMemory;
                    }
                    ggml_tensor * sv = ggml_view_2d(tmp_ctx, st, st->ne[0], static_cast<int64_t>(n_rows), st->nb[1], src_off);
                    ggml_tensor * dv = ggml_view_2d(tmp_ctx, dt, dt->ne[0], static_cast<int64_t>(n_rows), dt->nb[1], dst_off);
                    ggml_backend_tensor_copy_async(gpu_backend_, gpu_backend_, sv, dv);
                    ggml_free(tmp_ctx);
                } else {
                    std::vector<uint8_t> bounce(nbytes);
                    ggml_backend_tensor_get(st, bounce.data(), src_off, nbytes);
                    ggml_backend_tensor_set(dt, bounce.data(), dst_off, nbytes);
                }
            }
        }
    }

    if (use_gpu_stream) {
        if (async_transfer && out_event && gpu_dev_) {
            ggml_backend_event_t ev = ggml_backend_event_new(gpu_dev_);
            if (ev) {
                ggml_backend_event_record(ev, gpu_backend_);
                *out_event = ev;
            } else {
                ggml_backend_synchronize(gpu_backend_);
            }
        } else if (!async_transfer || (src_tier == KvTier::Gpu && dst_tier == KvTier::Gpu)) {
            ggml_backend_synchronize(gpu_backend_);
        }
    }
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::seal_block_locked(BlockHandle h, const PrefixIdentity & id, std::string * err_out) {
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->state == BlockState::Migrating && b->mig_pending) {
        set_err(err_out, "cannot seal block while migration is incomplete");
        return PagedKvStatus::TransferIncomplete;
    }
    if (b->sealed_prefix && b->has_prefix_key) {
        // Already sealed; preserve immutable key if identical, otherwise reject conflict.
        if (!(b->prefix_key == id)) {
            set_err(err_out, "block already sealed with different prefix identity");
            return PagedKvStatus::InvalidArgument;
        }
        return PagedKvStatus::Ok;
    }
    b->state = BlockState::SharedImmutable;
    b->sealed_prefix = true;
    if (cfg_.enable_checksums) {
        b->checksum = compute_checksum_locked(*b);
    }
    if (cfg_.enable_prefix_cache) {
        unindex_prefix_locked(h.id);
        b->prefix_key = id;
        b->prefix_hash = hash_prefix_locked(id);
        b->has_prefix_key = true;
        prefix_index_[b->prefix_hash].push_back(h.id);
    }
    b->last_access_tick = ++tick_;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::seal_seq_prefix(int32_t seq_id, int32_t prefix_len, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    const SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    if (prefix_len < 0 || prefix_len > sq.n_used) {
        set_err(err_out, "prefix_len out of sequence bounds");
        return PagedKvStatus::InvalidArgument;
    }
    if (prefix_len == 0) { return PagedKvStatus::Ok; }

    const uint32_t n_blocks = (static_cast<uint32_t>(prefix_len) + cfg_.block_size - 1u) / cfg_.block_size;
    for (uint32_t lb = 0; lb < n_blocks; ++lb) {
        const uint32_t b_start = lb * cfg_.block_size;
        const uint32_t n_valid = std::min<uint32_t>(cfg_.block_size, static_cast<uint32_t>(prefix_len) - b_start);
        const BlockHandle h = sq.blocks[lb];
        PagedKvStatus st = PagedKvStatus::Ok;
        const BlockEntry * b = lookup_block_locked(h, st);
        if (!b) { return st; }
        // Only seal a block whose valid_tokens matches the exact sealed prefix end (or full block).
        if (b->valid_tokens < n_valid) {
            set_err(err_out, "block valid_tokens smaller than requested seal prefix");
            return PagedKvStatus::InvalidArgument;
        }
        const bool is_full = (n_valid == cfg_.block_size);
        if (!is_full && b->valid_tokens != n_valid) {
            // Partial block still contains trailing unsealed tokens: cannot index it under a shorter key
            // without sealing its exact state. Callers wanting partial-block sharing seal at seq.n_used.
            set_err(err_out, "cannot seal strict sub-range inside a longer partial block");
            return PagedKvStatus::InvalidArgument;
        }
        PrefixIdentity pid = make_block_prefix_id_locked(seq_id, lb, n_valid);
        st = seal_block_locked(h, pid, err_out);
        if (st != PagedKvStatus::Ok) { return st; }
    }
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::fork_seq_prefix(
        int32_t       src_seq_id,
        int32_t       dst_seq_id,
        int32_t       prefix_len,
        int32_t &     out_reused_tokens,
        std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    out_reused_tokens = 0;
    if (!allocated_ ||
        src_seq_id < 0 || src_seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(src_seq_id)].active ||
        dst_seq_id < 0 || dst_seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(dst_seq_id)].active) {
        set_err(err_out, "invalid or inactive src/dst seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    if (src_seq_id == dst_seq_id) {
        set_err(err_out, "cannot fork sequence onto itself");
        return PagedKvStatus::InvalidArgument;
    }
    SeqState & src = seqs_[static_cast<size_t>(src_seq_id)];
    SeqState & dst = seqs_[static_cast<size_t>(dst_seq_id)];
    if (dst.n_used != 0) {
        set_err(err_out, "dst sequence must be empty before fork_seq_prefix");
        return PagedKvStatus::InvalidArgument;
    }
    const int32_t len = (prefix_len < 0) ? src.n_used : prefix_len;
    if (len < 0 || len > src.n_used) {
        set_err(err_out, "prefix_len out of source sequence bounds");
        return PagedKvStatus::InvalidArgument;
    }
    if (len == 0) { return PagedKvStatus::Ok; }

    // Enforce isolation domain policy when both specify explicit non-empty domains.
    if (!src.isolation_domain.empty() && !dst.isolation_domain.empty() &&
        src.isolation_domain != dst.isolation_domain) {
        set_err(err_out, "isolation_domain mismatch between src and dst sequence");
        return PagedKvStatus::InvalidArgument;
    }
    // Wait: if src has an explicit domain and dst is empty, require dst to match explicitly unless caller
    // opted in with the same domain (or both are empty for explicit same-process fork).
    if (!src.isolation_domain.empty() && dst.isolation_domain.empty()) {
        set_err(err_out, "dst sequence lacks matching isolation_domain for cross-sequence fork");
        return PagedKvStatus::InvalidArgument;
    }
    if (src.isolation_domain.empty() && !dst.isolation_domain.empty()) {
        set_err(err_out, "src sequence lacks matching isolation_domain for cross-sequence fork");
        return PagedKvStatus::InvalidArgument;
    }

    const uint32_t n_blocks = (static_cast<uint32_t>(len) + cfg_.block_size - 1u) / cfg_.block_size;
    // Pre-validate all source blocks (ref_count overflow / migration / partial bounds) before mutating dst.
    for (uint32_t lb = 0; lb < n_blocks; ++lb) {
        const uint32_t b_start = lb * cfg_.block_size;
        const uint32_t n_valid = std::min<uint32_t>(cfg_.block_size, static_cast<uint32_t>(len) - b_start);
        PagedKvStatus st = PagedKvStatus::Ok;
        const BlockEntry * b = lookup_block_locked(src.blocks[lb], st);
        if (!b) { return st; }
        if (b->state == BlockState::Migrating && b->mig_pending) {
            set_err(err_out, "source block has incomplete migration");
            return PagedKvStatus::TransferIncomplete;
        }
        if (b->ref_count == std::numeric_limits<uint32_t>::max()) {
            set_err(err_out, "ref_count overflow during fork");
            return PagedKvStatus::RefCountOverflow;
        }
        if (b->valid_tokens < n_valid || (n_valid < cfg_.block_size && b->valid_tokens != n_valid)) {
            set_err(err_out, "cannot fork strict sub-range inside a longer partial block");
            return PagedKvStatus::InvalidArgument;
        }
    }

    // Seal source blocks as immutable shared blocks and retain for dst.
    std::vector<BlockHandle> shared_handles;
    shared_handles.reserve(n_blocks);
    for (uint32_t lb = 0; lb < n_blocks; ++lb) {
        const uint32_t b_start = lb * cfg_.block_size;
        const uint32_t n_valid = std::min<uint32_t>(cfg_.block_size, static_cast<uint32_t>(len) - b_start);
        const BlockHandle h = src.blocks[lb];
        PrefixIdentity pid = make_block_prefix_id_locked(src_seq_id, lb, n_valid);
        // For private explicit fork (empty domain on both), use src's domain key if caching; do not
        // publish across tenants because default_private_domain is unique per (seq_id, seq_gen).
        PagedKvStatus st = seal_block_locked(h, pid, err_out);
        if (st != PagedKvStatus::Ok) { return st; }
        BlockEntry & b = blocks_[h.id];
        b.ref_count += 1;
        b.last_access_tick = ++tick_;
        shared_handles.push_back(h);
    }

    dst.blocks = std::move(shared_handles);
    dst.token_ids.assign(src.token_ids.begin(), src.token_ids.begin() + len);
    dst.n_used = len;
    out_reused_tokens = len;
    counters_.prefix_hits += n_blocks;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::attach_cached_prefix(
        int32_t                      seq_id,
        const std::vector<int32_t> & tokens,
        int32_t &                    out_reused_tokens,
        std::string *                err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    out_reused_tokens = 0;
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    if (sq.n_used != 0) {
        set_err(err_out, "sequence must be empty before attach_cached_prefix");
        return PagedKvStatus::InvalidArgument;
    }
    if (!cfg_.enable_prefix_cache || tokens.empty() || sq.isolation_domain.empty()) {
        // Cross-request prefix reuse is disabled by default unless an explicit isolation_domain is set.
        if (!tokens.empty()) { counters_.prefix_misses += 1; }
        return PagedKvStatus::Ok;
    }

    const uint32_t max_blocks = (static_cast<uint32_t>(tokens.size()) + cfg_.block_size - 1u) / cfg_.block_size;
    std::vector<BlockHandle> matched;
    int32_t matched_tokens = 0;

    for (uint32_t lb = 0; lb < max_blocks; ++lb) {
        const uint32_t b_start = lb * cfg_.block_size;
        const uint32_t n_valid = std::min<uint32_t>(cfg_.block_size, static_cast<uint32_t>(tokens.size()) - b_start);
        PrefixIdentity query;
        query.isolation_domain = sq.isolation_domain;
        query.model_sha256     = cfg_.model_sha256;
        query.model_revision   = cfg_.model_revision;
        query.arch_kind        = cfg_.arch_kind;
        query.rope_config      = cfg_.rope_config;
        query.adapter_id       = cfg_.adapter_id;
        query.exec_config      = cfg_.exec_config;
        query.type_k           = cfg_.type_k;
        query.type_v           = cfg_.type_v;
        query.block_size       = cfg_.block_size;
        query.pos_start        = static_cast<int32_t>(b_start);
        query.token_ids.assign(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(b_start + n_valid));

        const uint64_t hval = hash_prefix_locked(query);
        auto it = prefix_index_.find(hval);
        if (it == prefix_index_.end()) {
            counters_.prefix_misses += 1;
            break;
        }
        uint32_t hit_id = std::numeric_limits<uint32_t>::max();
        for (uint32_t cand_id : it->second) {
            if (cand_id >= blocks_.size()) { continue; }
            const BlockEntry & cand = blocks_[cand_id];
            if (cand.state == BlockState::Free || !cand.sealed_prefix || !cand.has_prefix_key) { continue; }
            if (cand.state == BlockState::Migrating && cand.mig_pending) { continue; }
            if (cand.ref_count == std::numeric_limits<uint32_t>::max()) { continue; }
            if (cand.valid_tokens == n_valid && cand.prefix_key == query) {
                hit_id = cand_id;
                break;
            }
            counters_.hash_collisions += 1;
        }
        if (hit_id == std::numeric_limits<uint32_t>::max()) {
            counters_.prefix_misses += 1;
            break;
        }
        BlockEntry & hit = blocks_[hit_id];
        if (cfg_.enable_checksums && fault_.corrupt_block_id == static_cast<int32_t>(hit_id)) {
            set_err(err_out, "corrupted cached block checksum detected");
            for (const auto & mh : matched) { release_block_locked(mh, nullptr); }
            return PagedKvStatus::IntegrityMismatch;
        }
        if (cfg_.enable_checksums && hit.checksum != 0) {
            const uint64_t actual = compute_checksum_locked(hit);
            if (actual != hit.checksum) {
                for (const auto & mh : matched) { release_block_locked(mh, nullptr); }
                set_err(err_out, "cached block checksum mismatch");
                return PagedKvStatus::IntegrityMismatch;
            }
        }
        hit.ref_count += 1;
        hit.last_access_tick = ++tick_;
        matched.push_back(BlockHandle{ hit_id, hit.generation });
        matched_tokens += static_cast<int32_t>(n_valid);
        counters_.prefix_hits += 1;
    }

    if (!matched.empty()) {
        sq.blocks = std::move(matched);
        sq.token_ids.assign(tokens.begin(), tokens.begin() + matched_tokens);
        sq.n_used = matched_tokens;
        out_reused_tokens = matched_tokens;
    }
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::evict_or_demote_for_tier_locked(KvTier target_tier, std::string * err_out) {
    if (reclaim_unused_locked(target_tier, 1) > 0) {
        counters_.evictions += 1;
        return PagedKvStatus::Ok;
    }
    if (target_tier == KvTier::Gpu && host_slab_.total_blocks > 0) {
        // Choose oldest unpinned, non-migrating block on GPU (prefer SharedImmutable with ref_count <= 1).
        uint32_t best_id = std::numeric_limits<uint32_t>::max();
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        int best_pri = 99;
        for (uint32_t id = 0; id < static_cast<uint32_t>(blocks_.size()); ++id) {
            const BlockEntry & b = blocks_[id];
            if (b.tier != KvTier::Gpu || b.state == BlockState::Free || b.exec_pins > 0 || b.mig_pending) {
                continue;
            }
            const int pri = (b.state == BlockState::SharedImmutable && b.ref_count == 0) ? 0 :
                            (b.state == BlockState::SharedImmutable ? 1 : 2);
            if (pri < best_pri || (pri == best_pri && b.last_access_tick < best_tick)) {
                best_pri = pri;
                best_tick = b.last_access_tick;
                best_id = id;
            }
        }
        if (best_id != std::numeric_limits<uint32_t>::max()) {
            const BlockHandle vh{ best_id, blocks_[best_id].generation };
            const PagedKvStatus st = migrate_block_locked(vh, KvTier::Host, /*async=*/false, err_out);
            if (st == PagedKvStatus::Ok) {
                counters_.evictions += 1;
                return PagedKvStatus::Ok;
            }
            return st;
        }
    }
    set_err(err_out, "no evictable or demotable KV blocks available");
    return PagedKvStatus::OutOfMemory;
}

PagedKvStatus PagedKvCache::ensure_writable_locked(
        int32_t       seq_id,
        uint32_t      logical_blk,
        BlockHandle & out_h,
        std::string * err_out) {
    out_h = {};
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    if (logical_blk >= sq.blocks.size()) {
        set_err(err_out, "logical_blk out of sequence block table bounds");
        return PagedKvStatus::InvalidArgument;
    }
    const BlockHandle old_h = sq.blocks[logical_blk];
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * old_b = lookup_block_locked(old_h, st);
    if (!old_b) { return st; }
    if (old_b->state == BlockState::Migrating && old_b->mig_pending) {
        set_err(err_out, "cannot COW block while migration is incomplete");
        return PagedKvStatus::TransferIncomplete;
    }
    if (old_b->state == BlockState::PrivateWritable && old_b->ref_count == 1) {
        out_h = old_h;
        return PagedKvStatus::Ok;
    }

    // Copy-on-write: allocate fresh PrivateWritable block in the same tier (preserve dtype/residency).
    const KvTier tier = old_b->tier;
    const uint32_t src_slot = old_b->slot_index;
    const uint32_t n_valid = old_b->valid_tokens;
    BlockHandle new_h{};
    st = allocate_block_locked(tier, new_h, err_out);
    if (st == PagedKvStatus::OutOfMemory && !(tier == KvTier::Gpu && fault_.force_gpu_exhaustion)) {
        if (evict_or_demote_for_tier_locked(tier, nullptr) == PagedKvStatus::Ok) {
            st = allocate_block_locked(tier, new_h, err_out);
        }
    }
    if (st != PagedKvStatus::Ok) {
        counters_.cow_failures += 1;
        return st;
    }
    BlockEntry & new_b = blocks_[new_h.id];
    std::string cerr;
    st = copy_all_layers_locked(tier, src_slot, tier, new_b.slot_index, n_valid, /*async=*/false, nullptr, &cerr);
    if (st != PagedKvStatus::Ok) {
        counters_.cow_failures += 1;
        release_block_locked(new_h, nullptr);
        set_err(err_out, "COW copy failed: " + cerr);
        return st;
    }
    new_b.valid_tokens = n_valid;
    new_b.last_access_tick = ++tick_;
    if (cfg_.enable_checksums) {
        new_b.checksum = compute_checksum_locked(new_b);
    }

    sq.blocks[logical_blk] = new_h;
    release_block_locked(old_h, nullptr);
    counters_.cow_copies += 1;
    counters_.cow_bytes += static_cast<uint64_t>(n_valid) * static_cast<uint64_t>(k_row_bytes_ + v_row_bytes_) * static_cast<uint64_t>(cfg_.n_layers);
    out_h = new_h;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::ensure_writable_block(
        int32_t       seq_id,
        uint32_t      logical_blk,
        BlockHandle & out_h,
        std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    return ensure_writable_locked(seq_id, logical_blk, out_h, err_out);
}

PagedKvStatus PagedKvCache::migrate_block_locked(
        BlockHandle   h,
        KvTier        dst_tier,
        bool          async_transfer,
        std::string * err_out) {
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->state == BlockState::Migrating && b->mig_pending) {
        set_err(err_out, "block migration already in progress");
        return PagedKvStatus::TransferIncomplete;
    }
    if (b->tier == dst_tier) {
        return PagedKvStatus::Ok;
    }
    if (dst_tier == KvTier::Gpu && !has_gpu_) {
        set_err(err_out, "GPU tier unavailable");
        return PagedKvStatus::Unsupported;
    }
    if (slab(dst_tier).total_blocks == 0) {
        set_err(err_out, "destination KV tier has zero blocks");
        return PagedKvStatus::Unsupported;
    }
    if (b->exec_pins > 0) {
        set_err(err_out, "cannot migrate block while execution pin is held");
        return PagedKvStatus::BlockPinned;
    }

    uint32_t dst_slot = 0;
    st = alloc_tier_slot_locked(dst_tier, dst_slot);
    if (st == PagedKvStatus::OutOfMemory && !(dst_tier == KvTier::Gpu && fault_.force_gpu_exhaustion)) {
        // Guard victim selection against evicting/demoting our own source block during this call.
        b->exec_pins += 1;
        const PagedKvStatus est = evict_or_demote_for_tier_locked(dst_tier, nullptr);
        b->exec_pins -= 1;
        if (est == PagedKvStatus::Ok) {
            st = alloc_tier_slot_locked(dst_tier, dst_slot);
        }
    }
    if (st != PagedKvStatus::Ok) {
        counters_.mig_failures += 1;
        set_err(err_out, "destination tier has no free slots for migration");
        return st;
    }

    const KvTier src_tier = b->tier;
    const uint32_t src_slot = b->slot_index;
    const uint32_t n_valid = b->valid_tokens;
    const BlockState prev_state = b->state;

    ggml_backend_event_t ev = nullptr;
    std::string cerr;
    st = copy_all_layers_locked(src_tier, src_slot, dst_tier, dst_slot, n_valid, async_transfer, &ev, &cerr);
    if (st != PagedKvStatus::Ok) {
        free_tier_slot_locked(dst_tier, dst_slot);
        counters_.mig_failures += 1;
        set_err(err_out, "migration transfer failed: " + cerr);
        return st;
    }

    b->mig_prev_state = prev_state;
    b->mig_dst_tier   = dst_tier;
    b->mig_dst_slot   = dst_slot;
    b->mig_event      = ev;
    b->mig_pending    = true;
    b->state          = BlockState::Migrating;

    if (async_transfer && ev != nullptr) {
        return PagedKvStatus::Ok;
    }
    return complete_migration_locked(h, err_out);
}

PagedKvStatus PagedKvCache::complete_migration_locked(BlockHandle h, std::string * err_out) {
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->state != BlockState::Migrating || !b->mig_pending) {
        return PagedKvStatus::Ok;
    }
    if (fault_.skip_transfer_completion) {
        set_err(err_out, "migration transfer completion skipped (incomplete)");
        return PagedKvStatus::TransferIncomplete;
    }
    if (b->mig_event) {
        ggml_backend_event_synchronize(b->mig_event);
        ggml_backend_event_free(b->mig_event);
        b->mig_event = nullptr;
    }

    const KvTier old_tier = b->tier;
    const uint32_t old_slot = b->slot_index;
    const KvTier new_tier = b->mig_dst_tier;
    const uint32_t new_slot = b->mig_dst_slot;

    b->tier        = new_tier;
    b->slot_index  = new_slot;
    b->state       = b->mig_prev_state;
    b->mig_pending = false;
    b->last_access_tick = ++tick_;
    free_tier_slot_locked(old_tier, old_slot);

    const uint64_t bytes = static_cast<uint64_t>(b->valid_tokens) *
                           static_cast<uint64_t>(k_row_bytes_ + v_row_bytes_) *
                           static_cast<uint64_t>(cfg_.n_layers);
    if (new_tier == KvTier::Gpu) { counters_.mig_h2d_count += 1; }
    else                         { counters_.mig_d2h_count += 1; }
    counters_.mig_bytes += bytes;

    if (cfg_.enable_checksums && b->checksum != 0) {
        const uint64_t actual = compute_checksum_locked(*b);
        if (actual != b->checksum) {
            set_err(err_out, "post-migration KV checksum mismatch");
            return PagedKvStatus::IntegrityMismatch;
        }
    }
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::migrate_block(BlockHandle h, KvTier dst_tier, bool async_transfer, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    return migrate_block_locked(h, dst_tier, async_transfer, err_out);
}

PagedKvStatus PagedKvCache::complete_migration(BlockHandle h, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    return complete_migration_locked(h, err_out);
}

PagedKvStatus PagedKvCache::migrate_seq(int32_t seq_id, KvTier dst_tier, bool async_transfer, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    std::vector<BlockHandle> handles = sq.blocks;
    // Pin already-migrated blocks so evict/demote during later blocks cannot undo earlier ones.
    std::vector<BlockHandle> local_pins;
    for (const auto & h : handles) {
        PagedKvStatus st = migrate_block_locked(h, dst_tier, async_transfer, err_out);
        if (st != PagedKvStatus::Ok) {
            for (const auto & p : local_pins) { blocks_[p.id].exec_pins -= 1; }
            return st;
        }
        if (!async_transfer) {
            blocks_[h.id].exec_pins += 1;
            local_pins.push_back(h);
        }
    }
    for (const auto & p : local_pins) { blocks_[p.id].exec_pins -= 1; }
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::verify_block_integrity(BlockHandle h, std::string * err_out) const {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    const BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->state == BlockState::Migrating && b->mig_pending) {
        set_err(err_out, "block migration incomplete");
        return PagedKvStatus::TransferIncomplete;
    }
    if (fault_.corrupt_block_id >= 0 && fault_.corrupt_block_id == static_cast<int32_t>(h.id)) {
        set_err(err_out, "injected block corruption detected");
        return PagedKvStatus::IntegrityMismatch;
    }
    if (cfg_.enable_checksums && b->valid_tokens > 0 && b->checksum != 0) {
        if (compute_checksum_locked(*b) != b->checksum) {
            set_err(err_out, "block checksum mismatch");
            return PagedKvStatus::IntegrityMismatch;
        }
    }
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::prepare_batch_write(
        const int32_t *  tokens,
        const int32_t *  seq_ids,
        const int32_t *  positions,
        size_t           n_tokens,
        KvTier           exec_tier,
        PagedBatchPlan & plan) {
    plan = PagedBatchPlan{};
    plan.exec_tier = exec_tier;
    if (!allocated_ || !tokens || !seq_ids || !positions || n_tokens == 0) {
        plan.error = "invalid arguments to prepare_batch_write";
        plan.status = PagedKvStatus::InvalidArgument;
        return plan.status;
    }
    if (exec_tier == KvTier::Gpu && !has_gpu_) {
        plan.error = "GPU execution tier unavailable";
        plan.status = PagedKvStatus::Unsupported;
        return plan.status;
    }

    std::lock_guard<std::mutex> lk(mu_);
    // Snapshot all sequences before mutating anything for full transactional rollback.
    plan.saved_seq_n_used.resize(seqs_.size(), 0);
    plan.saved_seq_blocks.resize(seqs_.size());
    plan.saved_seq_tokens.resize(seqs_.size());
    for (size_t s = 0; s < seqs_.size(); ++s) {
        plan.saved_seq_n_used[s] = seqs_[s].n_used;
        plan.saved_seq_blocks[s] = seqs_[s].blocks;
        plan.saved_seq_tokens[s] = seqs_[s].token_ids;
    }
    plan.kv_idxs.resize(n_tokens, 0);
    plan.seq_ids.assign(seq_ids, seq_ids + n_tokens);
    plan.positions.assign(positions, positions + n_tokens);
    plan.tokens.assign(tokens, tokens + n_tokens);

    std::unordered_set<uint32_t> saved_valid_ids;
    std::unordered_set<uint32_t> pinned_ids;
    auto record_valid = [&](BlockHandle h) {
        if (saved_valid_ids.insert(h.id).second) {
            plan.saved_block_valid.emplace_back(h, blocks_[h.id].valid_tokens);
        }
    };
    auto pin_once = [&](BlockHandle h) {
        if (pinned_ids.insert(h.id).second) {
            blocks_[h.id].exec_pins += 1;
            plan.pinned_blocks.push_back(h);
        }
    };
    auto fail_plan = [&](PagedKvStatus st, const std::string & msg) -> PagedKvStatus {
        // Inline rollback under mu_ (identical to abort_batch_write).
        for (const auto & ph : plan.pinned_blocks) {
            if (ph.valid() && ph.id < blocks_.size() && blocks_[ph.id].generation == ph.generation && blocks_[ph.id].exec_pins > 0) {
                blocks_[ph.id].exec_pins -= 1;
            }
        }
        plan.pinned_blocks.clear();
        for (size_t s = 0; s < seqs_.size(); ++s) {
            seqs_[s].n_used = plan.saved_seq_n_used[s];
            seqs_[s].blocks = plan.saved_seq_blocks[s];
            seqs_[s].token_ids = plan.saved_seq_tokens[s];
        }
        for (const auto & sv : plan.saved_block_valid) {
            if (sv.first.valid() && sv.first.id < blocks_.size() && blocks_[sv.first.id].generation == sv.first.generation) {
                blocks_[sv.first.id].valid_tokens = sv.second;
            }
        }
        for (const auto & nh : plan.new_allocs) {
            release_block_locked(nh, nullptr);
        }
        plan.new_allocs.clear();
        plan.deferred_releases.clear();
        plan.aborted = true;
        plan.ok = false;
        plan.status = st;
        plan.error = msg;
        if (st == PagedKvStatus::OutOfMemory) { plan.oom = true; }
        if (st == PagedKvStatus::ContextOverflow) { plan.overflow = true; }
        if (st == PagedKvStatus::InactiveSequence) { plan.invalid_seq = true; }
        return st;
    };

    // Track unique active sequences so we promote and pin all their read blocks first.
    std::unordered_set<int32_t> batch_seqs;
    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t sid = seq_ids[i];
        const int32_t pos = positions[i];
        if (sid < 0 || sid >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(sid)].active) {
            return fail_plan(PagedKvStatus::InactiveSequence, "batch references inactive or invalid seq_id");
        }
        if (pos < 0 || pos >= cfg_.n_ctx) {
            return fail_plan(PagedKvStatus::ContextOverflow, "batch position exceeds context window");
        }
        batch_seqs.insert(sid);
    }

    // Ensure every existing block of every sequence in this batch is migrated to exec_tier & pinned.
    for (int32_t sid : batch_seqs) {
        SeqState & sq = seqs_[static_cast<size_t>(sid)];
        for (size_t lb = 0; lb < sq.blocks.size(); ++lb) {
            const BlockHandle h = sq.blocks[lb];
            PagedKvStatus st = PagedKvStatus::Ok;
            BlockEntry * b = lookup_block_locked(h, st);
            if (!b) { return fail_plan(st, "sequence holds invalid block handle"); }
            if (b->state == BlockState::Migrating && b->mig_pending) {
                return fail_plan(PagedKvStatus::TransferIncomplete, "cannot execute with incomplete migrating block");
            }
            if (b->tier != exec_tier) {
                std::string merr;
                st = migrate_block_locked(h, exec_tier, /*async=*/false, &merr);
                if (st != PagedKvStatus::Ok) {
                    return fail_plan(st, "failed to promote block to exec_tier: " + merr);
                }
            }
            pin_once(h);
        }
    }

    int32_t max_phys_row_seen = 0;
    for (int32_t sid : batch_seqs) {
        const SeqState & sq = seqs_[static_cast<size_t>(sid)];
        for (const auto & h : sq.blocks) {
            const BlockEntry & b = blocks_[h.id];
            const int32_t end_row = static_cast<int32_t>((b.slot_index + 1u) * cfg_.block_size);
            if (end_row > max_phys_row_seen) { max_phys_row_seen = end_row; }
        }
    }

    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t sid = seq_ids[i];
        const int32_t pos = positions[i];
        const int32_t tok = tokens[i];
        SeqState & sq = seqs_[static_cast<size_t>(sid)];

        if (pos < sq.n_used) {
            plan.is_overwrite = true;
        } else if (pos > sq.n_used) {
            return fail_plan(PagedKvStatus::InvalidArgument, "non-contiguous forward position gap in paged batch");
        }

        const uint32_t lb = static_cast<uint32_t>(pos) / cfg_.block_size;
        const uint32_t off = static_cast<uint32_t>(pos) % cfg_.block_size;
        while (sq.blocks.size() <= lb) {
            BlockHandle nh{};
            std::string aerr;
            PagedKvStatus st = allocate_block_locked(exec_tier, nh, &aerr);
            if (st == PagedKvStatus::OutOfMemory && !(exec_tier == KvTier::Gpu && fault_.force_gpu_exhaustion)) {
                if (evict_or_demote_for_tier_locked(exec_tier, nullptr) == PagedKvStatus::Ok) {
                    st = allocate_block_locked(exec_tier, nh, &aerr);
                }
            }
            if (st != PagedKvStatus::Ok) {
                return fail_plan(st, "paged batch block allocation failed: " + aerr);
            }
            plan.new_allocs.push_back(nh);
            sq.blocks.push_back(nh);
            pin_once(nh);
        }

        BlockHandle target_h = sq.blocks[lb];
        BlockEntry & cur_b = blocks_[target_h.id];
        if (cur_b.state != BlockState::PrivateWritable || cur_b.ref_count > 1) {
            // COW while deferring release of the old shared block until commit_batch_write().
            const BlockHandle old_h = target_h;
            const uint32_t src_slot = cur_b.slot_index;
            const uint32_t n_valid = cur_b.valid_tokens;
            const KvTier tier = cur_b.tier;
            BlockHandle nh{};
            std::string aerr;
            PagedKvStatus st = allocate_block_locked(tier, nh, &aerr);
            if (st == PagedKvStatus::OutOfMemory && !(tier == KvTier::Gpu && fault_.force_gpu_exhaustion)) {
                if (evict_or_demote_for_tier_locked(tier, nullptr) == PagedKvStatus::Ok) {
                    st = allocate_block_locked(tier, nh, &aerr);
                }
            }
            if (st != PagedKvStatus::Ok) {
                counters_.cow_failures += 1;
                return fail_plan(st, "batch COW allocation failed: " + aerr);
            }
            std::string cerr;
            st = copy_all_layers_locked(tier, src_slot, tier, blocks_[nh.id].slot_index, n_valid, /*async=*/false, nullptr, &cerr);
            if (st != PagedKvStatus::Ok) {
                counters_.cow_failures += 1;
                release_block_locked(nh, nullptr);
                return fail_plan(st, "batch COW copy failed: " + cerr);
            }
            blocks_[nh.id].valid_tokens = n_valid;
            blocks_[nh.id].last_access_tick = ++tick_;
            plan.new_allocs.push_back(nh);
            plan.deferred_releases.push_back(old_h);
            sq.blocks[lb] = nh;
            target_h = nh;
            pin_once(nh);
            counters_.cow_copies += 1;
            counters_.cow_bytes += static_cast<uint64_t>(n_valid) * static_cast<uint64_t>(k_row_bytes_ + v_row_bytes_) * static_cast<uint64_t>(cfg_.n_layers);
        }

        BlockEntry & wb = blocks_[target_h.id];
        record_valid(target_h);
        if (off + 1u > wb.valid_tokens) {
            wb.valid_tokens = off + 1u;
        }
        wb.last_access_tick = ++tick_;
        const int64_t phys_row = static_cast<int64_t>(wb.slot_index) * static_cast<int64_t>(cfg_.block_size) + static_cast<int64_t>(off);
        plan.kv_idxs[i] = phys_row;
        const int32_t end_row = static_cast<int32_t>((wb.slot_index + 1u) * cfg_.block_size);
        if (end_row > max_phys_row_seen) { max_phys_row_seen = end_row; }

        if (pos == sq.n_used) {
            sq.token_ids.push_back(tok);
            sq.n_used += 1;
        } else {
            sq.token_ids[static_cast<size_t>(pos)] = tok;
        }
    }

    const int32_t cap = static_cast<int32_t>(slab(exec_tier).total_blocks * cfg_.block_size);
    plan.active_kv_pad = std::min(cap, std::max<int32_t>(1, max_phys_row_seen));
    plan.ok = true;
    plan.status = PagedKvStatus::Ok;
    return PagedKvStatus::Ok;
}

void PagedKvCache::commit_batch_write(PagedBatchPlan & plan) {
    if (!plan.ok || plan.committed || plan.aborted) { return; }
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & old_h : plan.deferred_releases) {
        release_block_locked(old_h, nullptr);
    }
    plan.deferred_releases.clear();
    plan.new_allocs.clear();
    plan.saved_seq_n_used.clear();
    plan.saved_seq_blocks.clear();
    plan.saved_seq_tokens.clear();
    plan.saved_block_valid.clear();
    if (cfg_.enable_checksums) {
        for (const auto & ph : plan.pinned_blocks) {
            PagedKvStatus st = PagedKvStatus::Ok;
            BlockEntry * b = lookup_block_locked(ph, st);
            if (b && b->state == BlockState::PrivateWritable) {
                b->checksum = compute_checksum_locked(*b);
            }
        }
    }
    plan.committed = true;
}

void PagedKvCache::abort_batch_write(PagedBatchPlan & plan) {
    if (plan.aborted || plan.committed) { return; }
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & ph : plan.pinned_blocks) {
        if (ph.valid() && ph.id < blocks_.size() && blocks_[ph.id].generation == ph.generation && blocks_[ph.id].exec_pins > 0) {
            blocks_[ph.id].exec_pins -= 1;
        }
    }
    plan.pinned_blocks.clear();
    plan.pins_released = true;

    if (plan.saved_seq_n_used.size() == seqs_.size()) {
        for (size_t s = 0; s < seqs_.size(); ++s) {
            seqs_[s].n_used = plan.saved_seq_n_used[s];
            seqs_[s].blocks = plan.saved_seq_blocks[s];
            seqs_[s].token_ids = plan.saved_seq_tokens[s];
        }
    }
    for (const auto & sv : plan.saved_block_valid) {
        if (sv.first.valid() && sv.first.id < blocks_.size() && blocks_[sv.first.id].generation == sv.first.generation) {
            blocks_[sv.first.id].valid_tokens = sv.second;
        }
    }
    for (const auto & nh : plan.new_allocs) {
        release_block_locked(nh, nullptr);
    }
    plan.new_allocs.clear();
    plan.deferred_releases.clear();
    plan.saved_seq_n_used.clear();
    plan.saved_seq_blocks.clear();
    plan.saved_seq_tokens.clear();
    plan.saved_block_valid.clear();
    plan.aborted = true;
    plan.ok = false;
}

void PagedKvCache::release_exec_pins(PagedBatchPlan & plan) {
    if (plan.pins_released) { return; }
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & ph : plan.pinned_blocks) {
        if (ph.valid() && ph.id < blocks_.size() && blocks_[ph.id].generation == ph.generation && blocks_[ph.id].exec_pins > 0) {
            blocks_[ph.id].exec_pins -= 1;
        }
    }
    plan.pinned_blocks.clear();
    plan.pins_released = true;
}

PagedKvStatus PagedKvCache::rollback_seq_range(int32_t seq_id, int32_t pos_min, int32_t pos_max, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_) {
        set_err(err_out, "paged KV cache not allocated");
        return PagedKvStatus::InvalidArgument;
    }
    if (seq_id == -1) {
        for (int32_t s = 0; s < cfg_.n_seq_max; ++s) {
            if (!seqs_[static_cast<size_t>(s)].active) { continue; }
            SeqState & sq = seqs_[static_cast<size_t>(s)];
            const int32_t p0 = std::max<int32_t>(0, pos_min);
            const int32_t p1 = (pos_max < 0) ? sq.n_used : pos_max;
            if (p0 >= sq.n_used) { continue; }
            if (p1 < sq.n_used) {
                set_err(err_out, "interior deletion unsupported");
                return PagedKvStatus::InvalidArgument;
            }
            const size_t keep_blks = p0 == 0 ? 0u : (static_cast<size_t>(p0) + cfg_.block_size - 1u) / cfg_.block_size;
            for (size_t lb = keep_blks; lb < sq.blocks.size(); ++lb) {
                release_block_locked(sq.blocks[lb], nullptr);
            }
            sq.blocks.resize(keep_blks);
            sq.token_ids.resize(static_cast<size_t>(p0));
            if (keep_blks > 0) {
                const uint32_t rem = static_cast<uint32_t>(p0) % cfg_.block_size;
                const uint32_t new_valid = (rem == 0) ? cfg_.block_size : rem;
                const BlockHandle lh = sq.blocks.back();
                if (blocks_[lh.id].state == BlockState::PrivateWritable) {
                    blocks_[lh.id].valid_tokens = new_valid;
                    if (cfg_.enable_checksums) {
                        blocks_[lh.id].checksum = compute_checksum_locked(blocks_[lh.id]);
                    }
                }
            }
            sq.n_used = p0;
        }
        return PagedKvStatus::Ok;
    }

    if (seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    const int32_t p0 = std::max<int32_t>(0, pos_min);
    const int32_t p1 = (pos_max < 0) ? sq.n_used : pos_max;
    if (p0 < 0 || p0 > p1) {
        set_err(err_out, "invalid rollback range");
        return PagedKvStatus::InvalidArgument;
    }
    if (p0 >= sq.n_used) { return PagedKvStatus::Ok; }
    if (p1 < sq.n_used) {
        set_err(err_out, "interior deletion unsupported in paged sequence table");
        return PagedKvStatus::InvalidArgument;
    }
    const size_t keep_blks = p0 == 0 ? 0u : (static_cast<size_t>(p0) + cfg_.block_size - 1u) / cfg_.block_size;
    for (size_t lb = keep_blks; lb < sq.blocks.size(); ++lb) {
        release_block_locked(sq.blocks[lb], nullptr);
    }
    sq.blocks.resize(keep_blks);
    sq.token_ids.resize(static_cast<size_t>(p0));
    if (keep_blks > 0) {
        const uint32_t rem = static_cast<uint32_t>(p0) % cfg_.block_size;
        const uint32_t new_valid = (rem == 0) ? cfg_.block_size : rem;
        const BlockHandle lh = sq.blocks.back();
        if (blocks_[lh.id].state == BlockState::PrivateWritable) {
            blocks_[lh.id].valid_tokens = new_valid;
            if (cfg_.enable_checksums) {
                blocks_[lh.id].checksum = compute_checksum_locked(blocks_[lh.id]);
            }
        }
    }
    sq.n_used = p0;
    return PagedKvStatus::Ok;
}

bool PagedKvCache::copy_block_k_to_host(BlockHandle h, int32_t il, std::vector<uint8_t> & out) const {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    const BlockEntry * b = lookup_block_locked(h, st);
    if (!b) { return false; }
    size_t off = 0, nbytes = 0;
    if (!try_get_slab_offset_locked(b->tier, b->slot_index, il, true, off, nbytes)) { return false; }
    out.resize(nbytes);
    ggml_tensor * t = slab(b->tier).k_layers[static_cast<size_t>(il)];
    if (b->tier == KvTier::Host) {
        std::memcpy(out.data(), static_cast<const uint8_t *>(t->data) + off, nbytes);
    } else {
        ggml_backend_tensor_get(t, out.data(), off, nbytes);
    }
    return true;
}

bool PagedKvCache::copy_block_v_to_host(BlockHandle h, int32_t il, std::vector<uint8_t> & out) const {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    const BlockEntry * b = lookup_block_locked(h, st);
    if (!b) { return false; }
    size_t off = 0, nbytes = 0;
    if (!try_get_slab_offset_locked(b->tier, b->slot_index, il, false, off, nbytes)) { return false; }
    out.resize(nbytes);
    ggml_tensor * t = slab(b->tier).v_layers[static_cast<size_t>(il)];
    if (b->tier == KvTier::Host) {
        std::memcpy(out.data(), static_cast<const uint8_t *>(t->data) + off, nbytes);
    } else {
        ggml_backend_tensor_get(t, out.data(), off, nbytes);
    }
    return true;
}

bool PagedKvCache::write_block_k_from_host(BlockHandle h, int32_t il, const std::vector<uint8_t> & src) {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b || b->state != BlockState::PrivateWritable) { return false; }
    size_t off = 0, nbytes = 0;
    if (!try_get_slab_offset_locked(b->tier, b->slot_index, il, true, off, nbytes) || src.size() != nbytes) { return false; }
    ggml_tensor * t = slab(b->tier).k_layers[static_cast<size_t>(il)];
    if (b->tier == KvTier::Host) {
        std::memcpy(static_cast<uint8_t *>(t->data) + off, src.data(), nbytes);
    } else {
        ggml_backend_tensor_set(t, src.data(), off, nbytes);
    }
    if (b->valid_tokens == 0) { b->valid_tokens = cfg_.block_size; }
    if (cfg_.enable_checksums) { b->checksum = compute_checksum_locked(*b); }
    return true;
}

bool PagedKvCache::write_block_v_from_host(BlockHandle h, int32_t il, const std::vector<uint8_t> & src) {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b || b->state != BlockState::PrivateWritable) { return false; }
    size_t off = 0, nbytes = 0;
    if (!try_get_slab_offset_locked(b->tier, b->slot_index, il, false, off, nbytes) || src.size() != nbytes) { return false; }
    ggml_tensor * t = slab(b->tier).v_layers[static_cast<size_t>(il)];
    if (b->tier == KvTier::Host) {
        std::memcpy(static_cast<uint8_t *>(t->data) + off, src.data(), nbytes);
    } else {
        ggml_backend_tensor_set(t, src.data(), off, nbytes);
    }
    if (b->valid_tokens == 0) { b->valid_tokens = cfg_.block_size; }
    if (cfg_.enable_checksums) { b->checksum = compute_checksum_locked(*b); }
    return true;
}

} // namespace zwaan::native
