// Zwaan Native Qwen2 Dense Compute Graph Builder (G3.4 / G3.8 / G3-P).
// Zero llama.cpp dependencies (pure libggml compute substrate).

#include "zwaan_qwen2_runner.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace zwaan::native {

namespace {

void set_indexed_name(ggml_tensor * t, const char * base, int32_t il) {
    if (!t || !base) { return; }
    if (il < 0) {
        ggml_set_name(t, base);
    } else {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%s-%d", base, il);
        ggml_set_name(t, buf);
    }
}

// Apply orthogonal Sylvester Walsh-Hadamard transform via GGML FWHT hint (O(d log d) warp kernel on CUDA).
ggml_tensor * apply_hadamard_rot(ggml_context * ctx, ggml_tensor * x, ggml_tensor * rot) {
    const int64_t n = rot->ne[0];
    ggml_tensor * r = ggml_is_contiguous(x)
        ? ggml_reshape_2d(ctx, x, n, ggml_nelements(x) / n)
        : ggml_cont_2d(ctx, x, n, ggml_nelements(x) / n);
    r = ggml_mul_mat(ctx, rot, r);
    ggml_mul_mat_set_hint(r, GGML_HINT_SRC0_IS_HADAMARD);
    return ggml_reshape_4d(ctx, r, x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
}

} // namespace

void Qwen2Runner::pin_graph_inputs_to_gpu(const GraphHandles & gh) {
    if (!sched_ || !gpu_backend_ || !gh.host_embd) { return; }
    if (gh.inp_embd)    { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_embd,    gpu_backend_); }
    if (gh.inp_pos)     { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_pos,     gpu_backend_); }
    if (gh.inp_kv_idxs) { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_kv_idxs, gpu_backend_); }
    if (gh.inp_mask)    { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_mask,    gpu_backend_); }
    if (gh.inp_out_id)  { ggml_backend_sched_set_tensor_backend(sched_, gh.inp_out_id,  gpu_backend_); }
}

bool Qwen2Runner::build_graph(
        int32_t                      n_tokens,
        int32_t                      n_kv,
        const std::vector<int32_t> & out_ids,
        bool                         use_host_embd,
        bool                         use_gpu_argmax,
        GraphHandles &               out_h) {
    out_h = GraphHandles{};
    const auto & arch = model_->arch();
    const size_t graph_nodes_cap = std::max<size_t>(4096, static_cast<size_t>(arch.n_layers) * 96 + 512);

    ggml_init_params gp{};
    gp.mem_size   = graph_meta_buf_.size();
    gp.mem_buffer = graph_meta_buf_.data();
    gp.no_alloc   = true;
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) { return false; }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, graph_nodes_cap, false);

    // 1. Graph inputs (all position-dependent indices passed as graph inputs so decode graph is 100% invariant).
    ggml_tensor * inp_tokens = nullptr;
    ggml_tensor * inp_embd   = nullptr;
    ggml_tensor * inpL       = nullptr;
    if (use_host_embd) {
        inp_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, arch.n_embd, n_tokens);
        ggml_set_name(inp_embd, "inp_embd");
        ggml_set_input(inp_embd);
        inpL = inp_embd;
    } else {
        inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(inp_tokens, "inp_tokens");
        ggml_set_input(inp_tokens);
    }

    ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_pos, "inp_pos");
    ggml_set_input(inp_pos);

    ggml_tensor * inp_kv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    ggml_set_name(inp_kv_idxs, "inp_kv_idxs");
    ggml_set_input(inp_kv_idxs);

    // GGML v1.2.0 FlashAttention and Standard attention both accept exact unpadded mask_rows == n_tokens
    // (1 row on decode = 1 KiB at n_kv=512 instead of 64 KiB padded!).
    const ggml_type mask_type = use_flash_attn_ ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_tensor * inp_mask = ggml_new_tensor_4d(ctx, mask_type, n_kv, n_tokens, 1, 1);
    ggml_set_name(inp_mask, "KQ_mask");
    ggml_set_input(inp_mask);

    const int32_t n_outputs = static_cast<int32_t>(out_ids.size());
    const bool slice_last_layer = (n_outputs > 0 && n_outputs < n_tokens);
    ggml_tensor * inp_out_id = nullptr;
    if (slice_last_layer) {
        inp_out_id = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_outputs);
        ggml_set_name(inp_out_id, "inp_out_ids");
        ggml_set_input(inp_out_id);
    }

    // 2. Token embedding lookup (only inside graph when not supplied via direct host-pinned inp_embd)
    if (!use_host_embd) {
        inpL = ggml_get_rows(ctx, model_->tok_embd(), inp_tokens);
        ggml_set_name(inpL, "inp_embd");
    }

    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(arch.head_dim_k));
    const int32_t rope_type = static_cast<int32_t>(arch.rope_mode);

    // 3. Transformer blocks [0 .. n_layers - 1]
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const auto & lw = model_->layers()[static_cast<size_t>(il)];
        const int32_t layer_idx = static_cast<int32_t>(il);
        ggml_tensor * inpSA = inpL;

        // 3a. Attention RMSNorm (fuses RMS_NORM + MUL in ggml-cuda)
        ggml_tensor * cur = ggml_rms_norm(ctx, inpL, arch.rms_norm_eps);
        cur = ggml_mul(ctx, cur, lw.attn_norm);
        set_indexed_name(cur, "attn_norm", layer_idx);

        // 3b. Q / K / V projections + optional biases (fuses MUL_MAT + ADD in MMVQ/MMVF)
        ggml_tensor * Qcur = ggml_mul_mat(ctx, lw.wq, cur);
        if (lw.bq) { Qcur = ggml_add(ctx, Qcur, lw.bq); }
        set_indexed_name(Qcur, "Qcur_proj", layer_idx);
        ggml_tensor * Kcur = ggml_mul_mat(ctx, lw.wk, cur);
        if (lw.bk) { Kcur = ggml_add(ctx, Kcur, lw.bk); }
        set_indexed_name(Kcur, "Kcur_proj", layer_idx);
        ggml_tensor * Vcur = ggml_mul_mat(ctx, lw.wv, cur);
        if (lw.bv) { Vcur = ggml_add(ctx, Vcur, lw.bv); }

        Qcur = ggml_reshape_3d(ctx, Qcur, arch.head_dim_k, arch.n_head, n_tokens);
        Kcur = ggml_reshape_3d(ctx, Kcur, arch.head_dim_k, arch.n_head_kv, n_tokens);

        // 3c. RoPE (NeoX for Qwen2)
        Qcur = ggml_rope_ext(
            ctx, Qcur, inp_pos, nullptr,
            static_cast<int>(arch.rope_dim), rope_type, static_cast<int>(arch.n_ctx_train),
            arch.rope_freq_base, arch.rope_freq_scale,
            /*ext_factor=*/0.0f, /*attn_factor=*/1.0f, /*beta_fast=*/32.0f, /*beta_slow=*/1.0f);
        Kcur = ggml_rope_ext(
            ctx, Kcur, inp_pos, nullptr,
            static_cast<int>(arch.rope_dim), rope_type, static_cast<int>(arch.n_ctx_train),
            arch.rope_freq_base, arch.rope_freq_scale,
            /*ext_factor=*/0.0f, /*attn_factor=*/1.0f, /*beta_fast=*/32.0f, /*beta_slow=*/1.0f);

        set_indexed_name(Qcur, "Qcur", layer_idx);
        set_indexed_name(Kcur, "Kcur", layer_idx);
        set_indexed_name(Vcur, "Vcur", layer_idx);

        // 3c-rot. Native Walsh-Hadamard KV rotation for quantized K/V (spreads channel outliers before Q8_0/Q4_0).
        if (ggml_tensor * k_rot = kv_.k_rot()) {
            Qcur = apply_hadamard_rot(ctx, Qcur, k_rot);
            Kcur = apply_hadamard_rot(ctx, Kcur, k_rot);
        }
        if (ggml_tensor * v_rot = kv_.v_rot()) {
            Vcur = apply_hadamard_rot(ctx, Vcur, v_rot);
        }

        // 3d. Position-invariant KV cache write via ggml_set_rows (fuses ROPE + VIEW + SET_ROWS on F16 KV!)
        ggml_tensor * k_flat = ggml_view_2d(ctx, Kcur, arch.n_embd_k_gqa, n_tokens, Kcur->nb[2], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_.k_layer(layer_idx), k_flat, inp_kv_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_.v_layer(layer_idx), Vcur,   inp_kv_idxs));

        // 3e. Causal Grouped-Query Attention (FlashAttention or Standard)
        ggml_tensor * q4 = ggml_view_4d(
            ctx, Qcur, Qcur->ne[0], Qcur->ne[1], n_tokens, 1,
            Qcur->nb[1], Qcur->nb[2], Qcur->nb[2] * n_tokens, 0);
        ggml_tensor * q_perm = ggml_permute(ctx, q4, 0, 2, 1, 3);
        ggml_tensor * k_perm = ggml_permute(ctx, kv_.build_k_read_view(ctx, layer_idx, n_kv), 0, 2, 1, 3);
        ggml_tensor * v_perm = ggml_permute(ctx, kv_.build_v_read_view(ctx, layer_idx, n_kv), 0, 2, 1, 3);

        if (use_flash_attn_) {
            cur = ggml_flash_attn_ext(ctx, q_perm, k_perm, v_perm, inp_mask, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_n_kv_max(cur, 0);
            ggml_prec_set_acc(cur, GGML_PREC_F32);
            set_indexed_name(cur, "__fattn__", layer_idx);
            if (ggml_tensor * v_rot = kv_.v_rot()) {
                cur = apply_hadamard_rot(ctx, cur, v_rot);
            }
            cur = ggml_reshape_2d(ctx, cur, arch.head_dim_v * arch.n_head, n_tokens);
        } else {
            ggml_tensor * kq = ggml_mul_mat(ctx, k_perm, q_perm);
            ggml_prec_set_acc(kq, GGML_PREC_F32);
            kq = ggml_soft_max_ext(ctx, kq, inp_mask, kq_scale, 0.0f);
            ggml_tensor * v_t = ggml_cont(ctx, ggml_transpose(ctx, v_perm));
            ggml_tensor * kqv = ggml_mul_mat(ctx, v_t, kq);
            cur = ggml_permute(ctx, kqv, 0, 2, 1, 3);
            cur = ggml_cont_2d(ctx, cur, arch.head_dim_v * arch.n_head, n_tokens);
        }

        // 3f. Attention output projection + optional bias
        cur = ggml_mul_mat(ctx, lw.wo, cur);
        if (lw.bo) { cur = ggml_add(ctx, cur, lw.bo); }
        set_indexed_name(cur, "attn_out", layer_idx);

        // On last layer, slice to only the requested output token rows BEFORE running the final FFN!
        if (il == arch.n_layers - 1 && slice_last_layer) {
            cur   = ggml_get_rows(ctx, cur, inp_out_id);
            inpSA = ggml_get_rows(ctx, inpSA, inp_out_id);
        }

        // 3g. Attention residual
        ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpSA);
        set_indexed_name(ffn_inp, "ffn_inp", layer_idx);

        // 3h. FFN RMSNorm (fuses RMS_NORM + MUL)
        cur = ggml_rms_norm(ctx, ffn_inp, arch.rms_norm_eps);
        cur = ggml_mul(ctx, cur, lw.ffn_norm);
        set_indexed_name(cur, "ffn_norm", layer_idx);

        // 3i. SwiGLU FFN: down(silu(gate(x)) * up(x)) (fuses gate + up + swiglu in MMVQ/MMVF/MMQ)
        ggml_tensor * gate = ggml_mul_mat(ctx, lw.ffn_gate, cur);
        ggml_tensor * up   = ggml_mul_mat(ctx, lw.ffn_up, cur);
        cur = ggml_swiglu_split(ctx, gate, up);
        set_indexed_name(cur, "ffn_swiglu", layer_idx);
        cur = ggml_mul_mat(ctx, lw.ffn_down, cur);
        set_indexed_name(cur, "ffn_out", layer_idx);

        // 3j. FFN residual
        inpL = ggml_add(ctx, cur, ffn_inp);
        set_indexed_name(inpL, "l_out", layer_idx);
    }

    // 4. Final RMSNorm + LM Head + optional GPU-side greedy argmax + finite guard
    ggml_tensor * logits     = nullptr;
    ggml_tensor * argmax     = nullptr;
    ggml_tensor * logits_sum = nullptr;
    if (n_outputs > 0) {
        ggml_tensor * cur = ggml_rms_norm(ctx, inpL, arch.rms_norm_eps);
        cur = ggml_mul(ctx, cur, model_->output_norm());
        ggml_set_name(cur, "result_norm");

        logits = ggml_mul_mat(ctx, model_->output(), cur);
        if (model_->output_b()) {
            logits = ggml_add(ctx, logits, model_->output_b());
        }
        ggml_set_name(logits, "result_output");
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);

        if (use_gpu_argmax && n_outputs == 1) {
            argmax = ggml_argmax(ctx, logits);
            ggml_set_name(argmax, "result_argmax");
            ggml_set_output(argmax);
            ggml_build_forward_expand(gf, argmax);

            // 4-byte finite guard: if ANY logit is NaN or +/-Inf, sum_rows produces NaN/+/-Inf
            // and host transparently falls back to full-logits finite verification (zero OOB risk!).
            logits_sum = ggml_sum_rows(ctx, logits);
            ggml_set_name(logits_sum, "result_logits_sum");
            ggml_set_output(logits_sum);
            ggml_build_forward_expand(gf, logits_sum);
        }
    } else {
        ggml_build_forward_expand(gf, inpL);
    }

    out_h.gctx        = ctx;
    out_h.gf          = gf;
    out_h.inp_tokens  = inp_tokens;
    out_h.inp_embd    = inp_embd;
    out_h.inp_pos     = inp_pos;
    out_h.inp_kv_idxs = inp_kv_idxs;
    out_h.inp_mask    = inp_mask;
    out_h.inp_out_id  = inp_out_id;
    out_h.logits      = logits;
    out_h.argmax      = argmax;
    out_h.logits_sum  = logits_sum;
    out_h.n_tokens    = n_tokens;
    out_h.n_kv        = n_kv;
    out_h.n_outputs   = n_outputs;
    out_h.host_embd   = use_host_embd;
    out_h.gpu_argmax  = (argmax != nullptr);
    out_h.valid       = true;
    return true;
}

} // namespace zwaan::native
