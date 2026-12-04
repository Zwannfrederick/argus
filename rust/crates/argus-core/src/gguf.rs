//! Semantic GGUF layout analysis and composable `ModelCapabilities` extraction.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::capabilities::{
    compute_recurrent_layer_state_bytes, AttentionTopology, DetectionConfidence,
    EmbeddingCapability, ExpertTopology, LayerWeightProfile, ModelCapabilities, ModelKind,
    QuantInventory, RecurrentKind, RecurrentTopology, StructuralTraits, VisionCapability,
};
use crate::error::Result;
use crate::gguf_reader::{parse_gguf_model, MetaVal};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GgufLayout {
    pub architecture: String,
    pub is_lora: bool,
    pub block_count: usize,
    pub has_mtp: bool,
    pub has_output_weight: bool,
    pub moe_q4_0: bool,
    pub moe_weight_types: Vec<u32>,
    #[serde(default)]
    pub moe_repack_bytes_ratio: f64,
    pub moe_total_mib: f64,
    pub non_moe_mib: f64,
    pub gpu_non_moe_mib: f64,
    #[serde(default)]
    pub ple_mib: f64,
    #[serde(default)]
    pub mtp_non_moe_mib: f64,
    #[serde(default)]
    pub mtp_moe_mib: f64,
    #[serde(default)]
    pub shard_count: usize,
    pub moe_layers_mib: Vec<f64>,
    pub p3_arena_mib: f64,
    pub kv_elems_per_token: u64,
    pub swa_kv_elems_fixed: u64,
    pub sliding_window: u64,
    pub loop_start: i64,
    pub loop_end: i64,
    pub loop_count: u64,
    pub layer_exec_weights: Vec<u64>,
    pub expert_count: u64,
    pub expert_used_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub general_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub general_basename: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_repo_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_shapes: Option<BTreeMap<String, Vec<u64>>>,
    /// Composable architecture capabilities derived from metadata and tensor topology.
    #[serde(default)]
    pub capabilities: ModelCapabilities,
}

impl GgufLayout {
    /// Structural check replacing legacy hardcoded `NEXT_GEN_ARCHITECTURES`.
    pub fn is_next_gen(&self) -> bool {
        self.capabilities.requires_conservative_ubatch()
    }

    /// True when MoE weight tensors benefit from CPU_REPACK (`Q4_0` or `Q4_K` covering >=80%
    /// of MoE weight bytes) and contain no other quant types that ggml's `CPU_REPACK` buffer
    /// would repack without a P3 streaming un-repacker on this host ISA.
    pub fn moe_repack_supported(&self, is_neon_only: bool) -> bool {
        if self.moe_q4_0 {
            return true;
        }
        let has_q4k_or_q40 = self.moe_weight_types.iter().any(|&t| t == 2 || t == 12);
        if !has_q4k_or_q40 || self.moe_repack_bytes_ratio < 0.80 {
            return false;
        }
        let has_unsupported_repack = self
            .moe_weight_types
            .iter()
            .any(|&t| matches!(t, 10 | 20 | 39) || (is_neon_only && matches!(t, 8 | 13 | 14 | 41)));
        !has_unsupported_repack
    }
}

fn pooling_type_name(code: i64) -> &'static str {
    match code {
        1 => "mean",
        2 => "cls",
        3 => "last",
        4 => "rank",
        _ => "none",
    }
}

fn parse_blk_index(name: &str) -> Option<usize> {
    if !name.starts_with("blk.") {
        return None;
    }
    name.split('.').nth(1)?.parse::<usize>().ok()
}

/// Inspect a single-file or multi-shard GGUF v2/v3 model and compute `GgufLayout` + `ModelCapabilities`.
pub fn inspect_gguf_layout(path: &Path, include_tensor_shapes: bool) -> Result<GgufLayout> {
    let parsed = parse_gguf_model(path, include_tensor_shapes)?;
    let meta = parsed.meta;
    let tensors = parsed.sized_tensors;
    let tensor_shapes = parsed.tensor_shapes;
    let shard_count = parsed.shard_count;

    let get_str = |k: &str| -> Option<String> {
        match meta.get(k) {
            Some(MetaVal::Str(s)) => Some(s.clone()),
            _ => None,
        }
    };
    let get_int_opt = |k: &str| -> Option<i64> {
        match meta.get(k) {
            Some(MetaVal::Int(v)) => Some(*v),
            _ => None,
        }
    };
    let get_int = |k: &str, default: i64| -> i64 { get_int_opt(k).unwrap_or(default) };

    let arch = get_str("general.architecture").unwrap_or_default();
    let block_count_meta = get_int(&format!("{arch}.block_count"), 0).max(0) as usize;

    let nextn_meta = get_int(&format!("{arch}.nextn_predict_layers"), 0) > 0;
    let has_mtp = nextn_meta || tensors.iter().any(|(_, name, _)| name.contains(".nextn."));
    let has_output_weight = tensors.iter().any(|(_, name, _)| name == "output.weight");
    let has_per_layer_embd = tensors
        .iter()
        .any(|(_, name, _)| name.contains("per_layer") || name.contains("per_layer_token_embd"));
    let has_kv_sharing = tensors
        .iter()
        .any(|(_, name, _)| name.contains("kv_shared"));
    let has_indexer_tensors = tensors
        .iter()
        .any(|(_, name, _)| name.contains(".index_k_proj.") || name.contains(".attn_idx_"));

    let mut non_moe_bytes: u64 = 0;
    let mut embd_bytes: u64 = 0;
    let mut lm_head_bytes: u64 = 0;
    let mut ple_bytes: u64 = 0;
    let mut mtp_non_moe_bytes: u64 = 0;
    let mut mtp_moe_bytes: u64 = 0;
    let mut moe_by_layer: BTreeMap<usize, u64> = BTreeMap::new();
    let mut moe_weight_types: BTreeSet<u32> = BTreeSet::new();
    let mut moe_weight_bytes_total: u64 = 0;
    let mut moe_weight_bytes_repackable: u64 = 0;
    let mut quants = QuantInventory::default();
    let mut layer_map: BTreeMap<usize, LayerWeightProfile> = BTreeMap::new();
    let mut layers_with_attn_kv: BTreeSet<usize> = BTreeSet::new();
    let mut layers_with_ssm: BTreeSet<usize> = BTreeSet::new();
    let mut layers_with_wkv: BTreeSet<usize> = BTreeSet::new();
    let mut layers_with_shortconv: BTreeSet<usize> = BTreeSet::new();
    let mut layers_with_deltanet: BTreeSet<usize> = BTreeSet::new();
    let mut has_shared_expert = false;

    for &(sz, ref name, ttype) in &tensors {
        let blk_idx = parse_blk_index(name);
        let is_mtp_tensor = name.contains(".nextn.")
            || (block_count_meta > 0 && blk_idx.is_some_and(|il| il >= block_count_meta));
        if is_mtp_tensor {
            if name.contains("_exps.") {
                mtp_moe_bytes = mtp_moe_bytes.saturating_add(sz);
            } else {
                mtp_non_moe_bytes = mtp_non_moe_bytes.saturating_add(sz);
            }
            continue;
        }
        // PLE N-gram tables (`per_layer_token_embd.*`, up to 14-21 GiB on Qwen4) are host/lazy-mmap
        // input tables (`LLM_TENSOR_LAYER_INPUT` / `TENSOR_READ_LAZY`) and MUST NOT inflate GPU VRAM
        // or eager RAM weight budgets.
        if name.starts_with("per_layer_token_embd.") {
            ple_bytes = ple_bytes.saturating_add(sz);
            continue;
        }
        let is_weight = name.ends_with(".weight");
        if name.contains("_exps.") && name.starts_with("blk.") {
            if let Some(il) = blk_idx {
                if block_count_meta == 0 || il < block_count_meta {
                    *moe_by_layer.entry(il).or_insert(0) += sz;
                    let lp = layer_map.entry(il).or_insert_with(|| LayerWeightProfile {
                        layer_idx: il,
                        ..Default::default()
                    });
                    lp.moe_bytes = lp.moe_bytes.saturating_add(sz);
                    lp.has_routed_moe = true;
                    if is_weight {
                        moe_weight_types.insert(ttype);
                        moe_weight_bytes_total = moe_weight_bytes_total.saturating_add(sz);
                        if ttype == 2 || ttype == 12 {
                            moe_weight_bytes_repackable =
                                moe_weight_bytes_repackable.saturating_add(sz);
                        }
                        quants.moe_exps.record(ttype, sz);
                    }
                }
            }
            continue;
        }

        non_moe_bytes = non_moe_bytes.saturating_add(sz);
        if name.starts_with("token_embd.") {
            embd_bytes = embd_bytes.saturating_add(sz);
            if is_weight {
                quants.embd.record(ttype, sz);
            }
            continue;
        }
        if name == "output.weight" || name.starts_with("output.") {
            lm_head_bytes = lm_head_bytes.saturating_add(sz);
            if is_weight {
                quants.lm_head.record(ttype, sz);
            }
            continue;
        }

        if let Some(il) = blk_idx {
            if block_count_meta > 0 && il >= block_count_meta {
                continue;
            }
            let lp = layer_map.entry(il).or_insert_with(|| LayerWeightProfile {
                layer_idx: il,
                ..Default::default()
            });
            if name.contains(".ssm_") {
                lp.ssm_bytes = lp.ssm_bytes.saturating_add(sz);
                layers_with_ssm.insert(il);
                if name.contains(".ssm_beta") || name.contains(".ssm_alpha") {
                    layers_with_deltanet.insert(il);
                }
                if is_weight {
                    quants.ssm.record(ttype, sz);
                }
            } else if name.contains(".time_mix_") || name.contains(".wkv") {
                lp.ssm_bytes = lp.ssm_bytes.saturating_add(sz);
                layers_with_wkv.insert(il);
                if is_weight {
                    quants.ssm.record(ttype, sz);
                }
            } else if name.contains(".shortconv.") {
                lp.ssm_bytes = lp.ssm_bytes.saturating_add(sz);
                layers_with_shortconv.insert(il);
                if is_weight {
                    quants.ssm.record(ttype, sz);
                }
            } else if name.contains("_shexp.") {
                lp.shared_bytes = lp.shared_bytes.saturating_add(sz);
                has_shared_expert = true;
                if is_weight {
                    quants.shared_ffn.record(ttype, sz);
                }
            } else if name.contains(".attn_") || name.contains(".index_") {
                lp.attn_bytes = lp.attn_bytes.saturating_add(sz);
                if name.contains(".attn_k.")
                    || name.contains(".attn_v.")
                    || name.contains(".attn_kv_")
                    || name.contains(".attn_q.")
                    || name.contains(".attn_qkv.")
                {
                    layers_with_attn_kv.insert(il);
                }
                if is_weight {
                    quants.attn.record(ttype, sz);
                }
            } else if name.contains(".ffn_") {
                lp.dense_ffn_bytes = lp.dense_ffn_bytes.saturating_add(sz);
                if is_weight {
                    quants.dense_ffn.record(ttype, sz);
                }
            } else {
                lp.other_bytes = lp.other_bytes.saturating_add(sz);
                if is_weight {
                    quants.other.record(ttype, sz);
                }
            }
        } else if is_weight {
            quants.other.record(ttype, sz);
        }
    }

    let has_shared_dense_mlp = !moe_by_layer.is_empty()
        && layer_map
            .values()
            .any(|l| l.has_routed_moe && l.dense_ffn_bytes > 0);
    let gpu_non_moe_bytes = if has_output_weight && non_moe_bytes > embd_bytes {
        non_moe_bytes - embd_bytes
    } else {
        non_moe_bytes
    };

    let mut n_layers = if block_count_meta > 0 {
        block_count_meta
    } else {
        layer_map
            .keys()
            .next_back()
            .map(|k| k + 1)
            .or_else(|| moe_by_layer.keys().next_back().map(|k| k + 1))
            .unwrap_or(0)
    };
    if has_mtp
        && !moe_by_layer.is_empty()
        && n_layers > 1
        && *moe_by_layer.get(&(n_layers - 1)).unwrap_or(&0) == 0
    {
        n_layers -= 1;
    }

    let moe_layers_mib: Vec<f64> = if moe_by_layer.is_empty() {
        Vec::new()
    } else {
        (0..n_layers)
            .map(|i| (*moe_by_layer.get(&i).unwrap_or(&0) as f64) / 1_048_576.0)
            .collect()
    };

    let loop_start_raw = get_int(&format!("{arch}.loop.start"), -1);
    let loop_end_raw = get_int(&format!("{arch}.loop.end"), -1);
    let loop_count_raw = get_int(&format!("{arch}.loop.count"), 1).max(1) as u64;
    let has_loop = loop_count_raw > 1
        && loop_start_raw >= 0
        && loop_start_raw < loop_end_raw
        && (loop_end_raw as usize) <= n_layers;

    let layer_exec_weights: Vec<u64> = (0..n_layers)
        .map(|il| {
            if has_loop && (il as i64) >= loop_start_raw && (il as i64) < loop_end_raw {
                loop_count_raw
            } else {
                1
            }
        })
        .collect();

    let embd_dim = get_int(&format!("{arch}.embedding_length"), 0).max(0) as u64;
    let context_length_train = get_int(&format!("{arch}.context_length"), 0).max(0) as u64;
    let vocab_size = get_int(&format!("{arch}.vocab_size"), 0).max(0) as u64;
    let ssm_conv_kernel = get_int(&format!("{arch}.ssm.conv_kernel"), 0).max(0) as u64;
    let ssm_inner_size = get_int(&format!("{arch}.ssm.inner_size"), 0).max(0) as u64;
    let ssm_state_size = get_int(&format!("{arch}.ssm.state_size"), 0).max(0) as u64;
    let ssm_time_step_rank = get_int(&format!("{arch}.ssm.time_step_rank"), 0).max(0) as u64;
    let ssm_group_count = get_int(&format!("{arch}.ssm.group_count"), 0).max(0) as u64;
    let wkv_head_size = get_int(&format!("{arch}.wkv.head_size"), 0).max(0) as u64;
    let token_shift_count = get_int(&format!("{arch}.token_shift_count"), 0).max(0) as u64;
    let shortconv_l_cache = get_int(&format!("{arch}.shortconv.l_cache"), 0).max(0) as u64;

    let has_ssm_meta = ssm_state_size > 0 || ssm_inner_size > 0 || ssm_conv_kernel > 0;
    let has_wkv_meta = wkv_head_size > 0 || !layers_with_wkv.is_empty();
    let has_shortconv_meta = shortconv_l_cache > 0 || !layers_with_shortconv.is_empty();
    let any_recurrent_signal =
        has_ssm_meta || has_wkv_meta || has_shortconv_meta || !layers_with_ssm.is_empty();

    let recurrent_kind = if !layers_with_deltanet.is_empty() {
        RecurrentKind::DeltaNet
    } else if has_wkv_meta {
        RecurrentKind::Rwkv
    } else if has_shortconv_meta && !has_ssm_meta && layers_with_ssm.is_empty() {
        RecurrentKind::ShortConv
    } else if has_ssm_meta || !layers_with_ssm.is_empty() {
        RecurrentKind::SsmMamba
    } else {
        RecurrentKind::None
    };

    let fa_interval = get_int(&format!("{arch}.full_attention_interval"), 0).max(0) as usize;
    let swa_window = get_int(&format!("{arch}.attention.sliding_window"), 0).max(0) as u64;
    let swa_pattern = match meta.get(&format!("{arch}.attention.sliding_window_pattern")) {
        Some(MetaVal::IntArray(v)) => Some(v.as_slice()),
        _ => None,
    };
    let recurrent_layers_arr = match meta.get(&format!("{arch}.attention.recurrent_layers")) {
        Some(MetaVal::IntArray(v)) => Some(v.as_slice()),
        _ => None,
    };
    let indexer_head_size =
        get_int(&format!("{arch}.attention.indexer.key_length"), 0).max(0) as u64;
    let indexer_top_k = get_int(&format!("{arch}.attention.indexer.top_k"), 0).max(0) as u64;
    let has_compress_ratios = match meta.get(&format!("{arch}.attention.compress_ratios")) {
        Some(MetaVal::IntArray(v)) => v.iter().any(|&r| r > 1),
        Some(MetaVal::Int(v)) => *v > 1,
        _ => false,
    };
    let has_sparse_indexer = indexer_head_size > 0 || has_indexer_tensors;
    let hyper_connection_count =
        get_int(&format!("{arch}.hyper_connection.count"), 0).max(0) as u64;

    let head_count = get_int(&format!("{arch}.attention.head_count"), 0).max(0) as u64;
    let head_kv_key = format!("{arch}.attention.head_count_kv");
    let has_head_kv_meta = meta.contains_key(&head_kv_key);
    let head_kv = |il: usize| -> u64 {
        match meta.get(&head_kv_key) {
            Some(MetaVal::IntArray(arr)) => arr
                .get(il)
                .or_else(|| arr.first())
                .copied()
                .unwrap_or(0)
                .max(0) as u64,
            Some(MetaVal::Int(v)) => (*v).max(0) as u64,
            _ => {
                if any_recurrent_signal && layers_with_attn_kv.is_empty() && head_count == 0 {
                    0
                } else if head_count > 0 {
                    head_count
                } else {
                    2
                }
            }
        }
    };

    let default_head_dim = if embd_dim > 0 && head_count > 0 {
        (embd_dim / head_count).max(1)
    } else {
        256
    };
    let k_len = get_int(
        &format!("{arch}.attention.key_length"),
        default_head_dim as i64,
    )
    .max(0) as u64;
    let v_len = get_int(&format!("{arch}.attention.value_length"), k_len as i64).max(0) as u64;
    let k_len_swa =
        get_int(&format!("{arch}.attention.key_length_swa"), k_len as i64).max(0) as u64;
    let v_len_swa =
        get_int(&format!("{arch}.attention.value_length_swa"), v_len as i64).max(0) as u64;

    let rec_proto = RecurrentTopology {
        kind: recurrent_kind,
        recurrent_layers: 0,
        conv_kernel: ssm_conv_kernel,
        state_size: ssm_state_size,
        inner_size: ssm_inner_size,
        group_count: ssm_group_count,
        time_step_rank: ssm_time_step_rank,
        wkv_head_size,
        token_shift_count,
        shortconv_l_cache,
        state_bytes_per_seq: 0,
    };
    let per_rec_layer_state_bytes = if any_recurrent_signal {
        compute_recurrent_layer_state_bytes(embd_dim, &rec_proto)
    } else {
        0
    };

    let mut kv_elems_per_token: u64 = 0;
    let mut swa_kv_elems_fixed: u64 = 0;
    let mut full_attn_layers = 0usize;
    let mut swa_layers = 0usize;
    let mut recurrent_layers = 0usize;
    let mut layers_vec: Vec<LayerWeightProfile> = Vec::with_capacity(n_layers);

    if n_layers > 0 {
        for (il, &mult) in layer_exec_weights.iter().enumerate() {
            let mut lp = layer_map.remove(&il).unwrap_or_else(|| LayerWeightProfile {
                layer_idx: il,
                ..Default::default()
            });
            lp.exec_weight = mult;

            let tensor_is_rec = layers_with_ssm.contains(&il)
                || layers_with_wkv.contains(&il)
                || layers_with_shortconv.contains(&il);
            let h_kv = head_kv(il);
            let meta_is_rec = recurrent_layers_arr
                .and_then(|arr| arr.get(il).copied())
                .map(|v| v != 0);
            let layer_is_rec = meta_is_rec.unwrap_or_else(|| {
                tensor_is_rec
                    || (any_recurrent_signal && h_kv == 0 && !layers_with_attn_kv.contains(&il))
                    || (any_recurrent_signal && fa_interval > 0 && (il + 1) % fa_interval != 0)
            });

            if layer_is_rec {
                lp.is_recurrent = true;
                lp.rec_state_bytes_per_seq = per_rec_layer_state_bytes;
                recurrent_layers += 1;
                layers_vec.push(lp);
                continue;
            }
            if h_kv == 0 {
                layers_vec.push(lp);
                continue;
            }

            let is_swa_layer = if let Some(pat) = swa_pattern {
                il < pat.len() && pat[il] != 0 && swa_window > 0
            } else if swa_window > 0 && fa_interval > 0 {
                (il + 1) % fa_interval != 0
            } else {
                swa_window > 0
            };

            if is_swa_layer {
                let e = mult
                    .saturating_mul(swa_window)
                    .saturating_mul(h_kv)
                    .saturating_mul(k_len_swa.saturating_add(v_len_swa));
                swa_kv_elems_fixed = swa_kv_elems_fixed.saturating_add(e);
                lp.is_swa = true;
                lp.swa_kv_elems_fixed = e;
                swa_layers += 1;
            } else if fa_interval == 0 || (il + 1) % fa_interval == 0 || swa_pattern.is_some() {
                let e = mult
                    .saturating_mul(h_kv)
                    .saturating_mul(k_len.saturating_add(v_len));
                kv_elems_per_token = kv_elems_per_token.saturating_add(e);
                lp.is_full_attn = true;
                lp.kv_elems_per_token = e;
                full_attn_layers += 1;
            }
            layers_vec.push(lp);
        }
    } else if !any_recurrent_signal && has_head_kv_meta {
        kv_elems_per_token = head_kv(0).saturating_mul(k_len.saturating_add(v_len));
    }

    let is_lora = (get_str("general.type").as_deref() == Some("adapter")
        && get_str("adapter.type").as_deref() == Some("lora"))
        || tensors
            .iter()
            .any(|(_, name, _)| name.ends_with(".lora_a") || name.ends_with(".lora_b"));

    let clip_projector_type = get_str("clip.projector_type");
    let clip_has_vision = get_int("clip.has_vision_encoder", 0) != 0;
    let clip_proj_dim = get_int("clip.vision.projection_dim", 0).max(0) as u64;
    let is_mmproj = clip_has_vision
        || clip_projector_type.is_some()
        || arch.eq_ignore_ascii_case("clip")
        || tensors
            .iter()
            .any(|(_, n, _)| n.starts_with("v.blk.") || n.starts_with("mm."));

    let pooling_code = get_int_opt(&format!("{arch}.pooling_type"));
    let causal_attn = get_int_opt(&format!("{arch}.attention.causal"))
        .map(|v| v != 0)
        .unwrap_or_else(|| !(pooling_code.is_some_and(|c| c > 0) && !has_output_weight));
    let is_embedding_only = !is_lora
        && !is_mmproj
        && (!causal_attn
            || (pooling_code.is_some_and(|c| c > 0) && !has_output_weight)
            || arch.contains("bert")
            || arch.contains("embedding"));

    let model_kind = if is_lora {
        ModelKind::LoraAdapter
    } else if is_mmproj {
        ModelKind::MultimodalProjector
    } else if is_embedding_only {
        ModelKind::Embedding
    } else if arch.is_empty() && n_layers == 0 {
        ModelKind::Unknown
    } else {
        ModelKind::CausalLm
    };

    let has_recognized_layer_weights = quants.attn.total_bytes > 0
        || quants.dense_ffn.total_bytes > 0
        || quants.moe_exps.total_bytes > 0
        || quants.ssm.total_bytes > 0;
    let detection_confidence = if matches!(
        model_kind,
        ModelKind::LoraAdapter | ModelKind::MultimodalProjector
    ) {
        DetectionConfidence::Full
    } else if arch.is_empty()
        || n_layers == 0
        || !has_recognized_layer_weights
        || (full_attn_layers == 0 && swa_layers == 0 && recurrent_layers == 0)
    {
        DetectionConfidence::UnknownUpstream
    } else if !has_head_kv_meta && full_attn_layers > 0 && head_count == 0 {
        DetectionConfidence::PartialFallback
    } else {
        DetectionConfidence::Full
    };

    let moe_weight_types_vec: Vec<u32> = moe_weight_types.iter().copied().collect();
    let moe_q4_0 = moe_weight_types.len() == 1 && moe_weight_types.contains(&2);
    let moe_repack_bytes_ratio = if moe_weight_bytes_total > 0 {
        (moe_weight_bytes_repackable as f64) / (moe_weight_bytes_total as f64)
    } else {
        0.0
    };
    let moe_total_mib: f64 = moe_layers_mib.iter().sum();
    let p3_arena_mib = moe_layers_mib.iter().copied().fold(0.0_f64, f64::max);
    let expert_count = get_int(&format!("{arch}.expert_count"), 0).max(0) as u64;
    let expert_used_count = get_int(&format!("{arch}.expert_used_count"), 0).max(0) as u64;
    let total_weight_mib =
        ((non_moe_bytes.saturating_add(moe_by_layer.values().copied().sum::<u64>())) as f64)
            / 1_048_576.0;
    let ple_mib = (ple_bytes as f64) / 1_048_576.0;
    let mtp_non_moe_mib = (mtp_non_moe_bytes as f64) / 1_048_576.0;
    let mtp_moe_mib = (mtp_moe_bytes as f64) / 1_048_576.0;
    let indexer_kpool_row = if has_compress_ratios { 2u64 } else { 1u64 };
    let indexer_kv_elems_per_token = if has_sparse_indexer && indexer_head_size > 0 {
        (full_attn_layers as u64)
            .saturating_mul(indexer_head_size)
            .saturating_mul(indexer_kpool_row)
    } else {
        0
    };

    let capabilities = ModelCapabilities {
        arch_raw: arch.clone(),
        model_kind,
        n_layers,
        attention: AttentionTopology {
            full_attn_layers,
            swa_layers,
            swa_window,
            head_count,
            head_count_kv: head_kv(0),
            head_dim_k: k_len,
            head_dim_v: v_len,
            head_dim_k_swa: k_len_swa,
            head_dim_v_swa: v_len_swa,
            full_attention_interval: fa_interval,
            has_kv_sharing,
            has_sparse_indexer,
            indexer_head_size,
            indexer_top_k,
            indexer_kv_elems_per_token,
            kv_elems_per_token,
            swa_kv_elems_fixed,
        },
        recurrent: RecurrentTopology {
            recurrent_layers,
            state_bytes_per_seq: per_rec_layer_state_bytes.saturating_mul(recurrent_layers as u64),
            ..rec_proto
        },
        experts: ExpertTopology {
            routed_moe_layers: moe_by_layer.len(),
            expert_count,
            expert_used_default: expert_used_count,
            has_shared_expert,
            has_shared_dense_mlp,
            moe_total_mib,
            p3_arena_mib,
        },
        structure: StructuralTraits {
            has_loop_layers: has_loop,
            loop_start: if has_loop { loop_start_raw } else { -1 },
            loop_end: if has_loop { loop_end_raw } else { -1 },
            loop_count: if has_loop { loop_count_raw } else { 1 },
            has_per_layer_embd,
            ple_mib,
            hyper_connection_count,
            has_mtp_nextn: has_mtp,
            mtp_non_moe_mib,
            mtp_moe_mib,
            shard_count,
            has_output_weight,
            context_length_train,
            vocab_size,
            embd_dim,
        },
        embedding: EmbeddingCapability {
            is_embedding_only,
            default_pooling: pooling_type_name(pooling_code.unwrap_or(if is_embedding_only {
                1
            } else {
                0
            }))
            .into(),
            causal_attn,
        },
        vision: VisionCapability {
            is_projector_file: is_mmproj,
            has_vision_encoder: clip_has_vision,
            projector_type: clip_projector_type,
            projection_dim: clip_proj_dim,
            paired_mmproj_path: None,
            mmproj_size_mib: 0.0,
        },
        quants,
        layers: layers_vec,
        detection_confidence,
        embd_mib: (embd_bytes as f64) / 1_048_576.0,
        lm_head_mib: (lm_head_bytes as f64) / 1_048_576.0,
        total_weight_mib,
    };

    Ok(GgufLayout {
        architecture: arch,
        is_lora,
        block_count: n_layers,
        has_mtp,
        has_output_weight,
        moe_q4_0,
        moe_weight_types: moe_weight_types_vec,
        moe_repack_bytes_ratio,
        moe_total_mib,
        non_moe_mib: (non_moe_bytes as f64) / 1_048_576.0,
        gpu_non_moe_mib: (gpu_non_moe_bytes as f64) / 1_048_576.0,
        ple_mib,
        mtp_non_moe_mib,
        mtp_moe_mib,
        shard_count,
        moe_layers_mib,
        p3_arena_mib,
        kv_elems_per_token: kv_elems_per_token.saturating_add(indexer_kv_elems_per_token),
        swa_kv_elems_fixed,
        sliding_window: swa_window,
        loop_start: if has_loop { loop_start_raw } else { -1 },
        loop_end: if has_loop { loop_end_raw } else { -1 },
        loop_count: if has_loop { loop_count_raw } else { 1 },
        layer_exec_weights,
        expert_count,
        expert_used_count,
        general_name: get_str("general.name"),
        general_basename: get_str("general.basename"),
        base_model_name: get_str("general.base_model.0.name"),
        base_model_repo_url: get_str("general.base_model.0.repo_url"),
        tensor_shapes,
        capabilities,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    enum KvItem<'a> {
        Str(&'a str, &'a str),
        U32(&'a str, u32),
        Bool(&'a str, bool),
    }

    fn write_synthetic_gguf(kvs: &[KvItem<'_>], tensors: &[(&str, u32, u64)]) -> NamedTempFile {
        let mut f = NamedTempFile::new().unwrap();
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for kv in kvs {
            match kv {
                KvItem::Str(k, v) => {
                    buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
                    buf.extend_from_slice(k.as_bytes());
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    buf.extend_from_slice(v.as_bytes());
                }
                KvItem::U32(k, v) => {
                    buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
                    buf.extend_from_slice(k.as_bytes());
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                KvItem::Bool(k, v) => {
                    buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
                    buf.extend_from_slice(k.as_bytes());
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.push(u8::from(*v));
                }
            }
        }
        let mut offset = 0u64;
        for (name, ttype, sz) in tensors {
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&128u64.to_le_bytes());
            buf.extend_from_slice(&128u64.to_le_bytes());
            buf.extend_from_slice(&ttype.to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
            offset += *sz;
        }
        let pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + pad + offset as usize, 0);
        f.write_all(&buf).unwrap();
        f
    }

    #[test]
    fn classifies_pure_ssm_embedding_hybrid_and_unknown_ggufs() {
        let ssm_f = write_synthetic_gguf(
            &[
                KvItem::Str("general.architecture", "mamba"),
                KvItem::U32("mamba.block_count", 2),
                KvItem::U32("mamba.embedding_length", 1024),
                KvItem::U32("mamba.ssm.conv_kernel", 4),
                KvItem::U32("mamba.ssm.inner_size", 2048),
                KvItem::U32("mamba.ssm.state_size", 16),
                KvItem::U32("mamba.ssm.group_count", 1),
            ],
            &[
                ("token_embd.weight", 12, 4096),
                ("blk.0.ssm_in.weight", 12, 8192),
                ("blk.1.ssm_in.weight", 12, 8192),
                ("output.weight", 12, 4096),
            ],
        );
        let ssm = inspect_gguf_layout(ssm_f.path(), false).unwrap();
        assert!(ssm.capabilities.is_pure_recurrent());
        assert_eq!(ssm.capabilities.recurrent.kind, RecurrentKind::SsmMamba);
        assert_eq!(ssm.capabilities.recurrent.recurrent_layers, 2);
        assert_eq!(ssm.capabilities.kv_cache_mib(32_768, 2.0), 0.0);
        assert!(ssm.capabilities.recurrent_state_mib(1) > 0.0);

        let emb_f = write_synthetic_gguf(
            &[
                KvItem::Str("general.architecture", "nomic-bert"),
                KvItem::U32("nomic-bert.block_count", 2),
                KvItem::U32("nomic-bert.embedding_length", 768),
                KvItem::U32("nomic-bert.attention.head_count", 12),
                KvItem::U32("nomic-bert.attention.head_count_kv", 12),
                KvItem::U32("nomic-bert.pooling_type", 1),
                KvItem::Bool("nomic-bert.attention.causal", false),
            ],
            &[
                ("token_embd.weight", 8, 4096),
                ("blk.0.attn_qkv.weight", 8, 4096),
                ("blk.1.attn_qkv.weight", 8, 4096),
            ],
        );
        let emb = inspect_gguf_layout(emb_f.path(), false).unwrap();
        assert_eq!(emb.capabilities.model_kind, ModelKind::Embedding);
        assert!(emb.capabilities.embedding.is_embedding_only);
        assert_eq!(emb.capabilities.embedding.default_pooling, "mean");
        assert!(!emb.capabilities.embedding.causal_attn);

        let unk_f = write_synthetic_gguf(
            &[
                KvItem::Str("general.architecture", "future_arch_2030"),
                KvItem::U32("future_arch_2030.block_count", 28),
            ],
            &[("blk.0.mystery_op.weight", 1, 1024)],
        );
        let unk = inspect_gguf_layout(unk_f.path(), false).unwrap();
        assert_eq!(
            unk.capabilities.detection_confidence,
            DetectionConfidence::UnknownUpstream
        );
    }

    #[test]
    fn rejects_corrupt_and_adversarial_gguf_headers() {
        let mut f = NamedTempFile::new().unwrap();
        f.write_all(b"GGUF\x03\x00\x00\x00").unwrap();
        assert!(inspect_gguf_layout(f.path(), false).is_err());

        let mut f2 = NamedTempFile::new().unwrap();
        f2.write_all(&[0u8; 64]).unwrap();
        assert!(inspect_gguf_layout(f2.path(), false).is_err());

        let mut f3 = NamedTempFile::new().unwrap();
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        hdr.extend_from_slice(&u64::MAX.to_le_bytes());
        f3.write_all(&hdr).unwrap();
        assert!(inspect_gguf_layout(f3.path(), false).is_err());

        let mut f4 = NamedTempFile::new().unwrap();
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&(u64::MAX - 4).to_le_bytes());
        f4.write_all(&buf).unwrap();
        assert!(inspect_gguf_layout(f4.path(), false).is_err());

        let mut f5 = NamedTempFile::new().unwrap();
        let mut buf5 = Vec::new();
        buf5.extend_from_slice(b"GGUF");
        buf5.extend_from_slice(&3u32.to_le_bytes());
        buf5.extend_from_slice(&1u64.to_le_bytes());
        buf5.extend_from_slice(&0u64.to_le_bytes());
        buf5.extend_from_slice(&1u64.to_le_bytes());
        buf5.push(b'a');
        buf5.extend_from_slice(&999u32.to_le_bytes());
        f5.write_all(&buf5).unwrap();
        assert!(inspect_gguf_layout(f5.path(), false).is_err());
    }
}
