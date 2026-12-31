// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Declarative `@MMA` `"xylo_ext"` extension schema for PCIe NPU card `.n40` containers
//! and `.n40pack` unified bundles.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Current `@MMA` `"xylo_ext"` schema revision.
pub const XYLO_EXT_SCHEMA_VERSION: u32 = 1;

/// Top-level key stored inside the `@MMA` MessagePack map.
pub const XYLO_EXT_MMA_KEY: &str = "xylo_ext";

/// Default PCIe NPU card Cluster 0 BAR4 dynamic parameter base address.
pub const NPU40_C0_DYN_PARAM_BASE: u64 = 0x1_08c0_0000;

/// Default PCIe NPU card Cluster 1 BAR4 dynamic parameter base address.
pub const NPU40_C1_DYN_PARAM_BASE: u64 = 0x1_18c0_0000;

/// Default PCIe NPU card per-card DDR capacity (16 GiB).
pub const NPU40_DEFAULT_CARD_DDR_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Top-level `xylo_ext` metadata namespace embedded in `@MMA["xylo_ext"]` or `.n40pack` manifests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XyloExt {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xylo_dyn_params: Option<XyloDynParams>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xylo_arch: Option<XyloArch>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xylo_io_hints: Option<XyloIoHints>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xylo_quant: Option<XyloQuant>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xylo_mesh: Option<XyloMesh>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xylo_hybrid: Option<XyloHybridGraph>,
}

fn default_schema_version() -> u32 {
    XYLO_EXT_SCHEMA_VERSION
}

impl Default for XyloExt {
    fn default() -> Self {
        Self {
            schema_version: XYLO_EXT_SCHEMA_VERSION,
            xylo_dyn_params: None,
            xylo_arch: None,
            xylo_io_hints: None,
            xylo_quant: None,
            xylo_mesh: None,
            xylo_hybrid: None,
        }
    }
}

impl XyloExt {
    /// Returns true if none of the six extension subsections are populated.
    pub fn is_empty(&self) -> bool {
        self.xylo_dyn_params.is_none()
            && self.xylo_arch.is_none()
            && self.xylo_io_hints.is_none()
            && self.xylo_quant.is_none()
            && self.xylo_mesh.is_none()
            && self.xylo_hybrid.is_none()
    }
}

// ---------------------------------------------------------------------------
// 1. xylo_dyn_params: declarative BAR4 dynamic slot bindings
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynParamCluster {
    pub cluster_id: u32,
    pub bar4_base: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DynParamBinding {
    InDelta,
    OutDelta,
    SeqLen,
    CacheSizePlusSeqLen,
    CachePos,
    Const(u32),
    Named(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynParamSlot {
    pub name: String,
    pub offset: u32,
    pub binding: DynParamBinding,
    #[serde(default = "default_cluster_mask")]
    pub cluster_mask: u32,
}

fn default_cluster_mask() -> u32 {
    0x3
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XyloDynParams {
    pub clusters: Vec<DynParamCluster>,
    pub slots: Vec<DynParamSlot>,
}

impl XyloDynParams {
    /// Default PCIe NPU card 2-cluster BAR4 dynamic parameter register layout.
    pub fn npu40_pciecard_default() -> Self {
        Self {
            clusters: vec![
                DynParamCluster {
                    cluster_id: 0,
                    bar4_base: NPU40_C0_DYN_PARAM_BASE,
                },
                DynParamCluster {
                    cluster_id: 1,
                    bar4_base: NPU40_C1_DYN_PARAM_BASE,
                },
            ],
            slots: vec![
                DynParamSlot {
                    name: "in_delta".into(),
                    offset: 0x00,
                    binding: DynParamBinding::InDelta,
                    cluster_mask: 0x3,
                },
                DynParamSlot {
                    name: "out_delta".into(),
                    offset: 0x04,
                    binding: DynParamBinding::OutDelta,
                    cluster_mask: 0x3,
                },
                DynParamSlot {
                    name: "seq_len".into(),
                    offset: 0x08,
                    binding: DynParamBinding::SeqLen,
                    cluster_mask: 0x3,
                },
                DynParamSlot {
                    name: "cache_end".into(),
                    offset: 0x0c,
                    binding: DynParamBinding::CacheSizePlusSeqLen,
                    cluster_mask: 0x3,
                },
            ],
        }
    }

    /// Append an arbitrary named BAR4 slot (for VLM, ASR, or MoE dynamic metadata).
    pub fn with_named_slot(
        mut self,
        name: impl Into<String>,
        offset: u32,
        cluster_mask: u32,
    ) -> Self {
        let key = name.into();
        self.slots.push(DynParamSlot {
            name: key.clone(),
            offset,
            binding: DynParamBinding::Named(key),
            cluster_mask,
        });
        self
    }
}

// ---------------------------------------------------------------------------
// 2. xylo_arch: self-contained model architecture specification
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArchFamily {
    Qwen2_5,
    Qwen3,
    Qwen3MoE,
    Qwen3_5,
    Qwen35MoE,
    Qwen4MoE,
    Llama3,
    Gemma4,
    Gemma4MoE,
    Mistral,
    Whisper,
    SenseVoice,
    Vlm,
    Yolo,
    DepthAnything,
    DinoV2,
    Classifier,
    OnnxGraph,
    Raon1Nano,
    MiniCpm5MoE,
    Inkling2Loop,
    NemotronH,
    GptOss,
    Glm4MoELite,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchComponentRef {
    pub name: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_shape: Vec<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub output_shape: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XyloArch {
    pub family: ArchFamily,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intermediate_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_hidden_layers: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_attention_heads: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_key_value_heads: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_dim: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_position_embeddings: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_theta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_norm_eps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bos_token_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub eos_token_ids: Vec<u32>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_chunk_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_experts: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_experts_per_tok: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<ArchComponentRef>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl XyloArch {
    pub fn new(family: ArchFamily) -> Self {
        Self {
            family,
            model_name: None,
            hidden_size: None,
            intermediate_size: None,
            vocab_size: None,
            num_hidden_layers: None,
            num_attention_heads: None,
            num_key_value_heads: None,
            head_dim: None,
            max_position_embeddings: None,
            rope_theta: None,
            rms_norm_eps: None,
            bos_token_id: None,
            eos_token_ids: Vec::new(),
            tie_word_embeddings: false,
            prefill_chunk_size: None,
            num_experts: None,
            num_experts_per_tok: None,
            chat_template: None,
            components: Vec::new(),
            extra: BTreeMap::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// 3. xylo_io_hints: fast SIMD pre/post-processing descriptors
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TensorLayout {
    #[default]
    Nhwc,
    Nchw,
    SeqHidden,
    AudioMel,
    Raw,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RgbNormalizeHint {
    pub mean: [f32; 3],
    pub std: [f32; 3],
    #[serde(default = "default_rgb_scale")]
    pub scale: f32,
    #[serde(default)]
    pub bgr_order: bool,
    #[serde(default)]
    pub letterbox: bool,
    pub target_hw: [u32; 2],
}

fn default_rgb_scale() -> f32 {
    1.0 / 255.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct YoloDecodeHint {
    pub num_classes: u32,
    pub conf_threshold: f32,
    pub iou_threshold: f32,
    pub max_detections: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub strides: Vec<u32>,
    #[serde(default)]
    pub reg_max: u32,
    #[serde(default = "default_true")]
    pub anchor_free: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassificationHint {
    #[serde(default = "default_true")]
    pub apply_softmax: bool,
    #[serde(default = "default_top_k")]
    pub top_k: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<String>,
}

fn default_top_k() -> u32 {
    5
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioMelHint {
    pub sample_rate: u32,
    pub n_fft: u32,
    pub hop_length: u32,
    pub n_mels: u32,
    pub f_min: f32,
    pub f_max: f32,
    #[serde(default = "default_true")]
    pub log_mel: bool,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct XyloIoHints {
    #[serde(default)]
    pub input_layout: TensorLayout,
    #[serde(default)]
    pub output_layout: TensorLayout,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_alignment: Option<[u32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simd_stride_bytes: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rgb_normalize: Option<RgbNormalizeHint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yolo_decode: Option<YoloDecodeHint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classification: Option<ClassificationHint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_mel: Option<AudioMelHint>,
}

// ---------------------------------------------------------------------------
// 4. xylo_quant: per-layer / per-group quantization & outlier metadata
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantScheme {
    W8A8,
    W4A8,
    W4A16,
    Int8,
    MixedBit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantMethodTag {
    MinMax,
    Mse,
    SmoothQuant,
    Gptq,
    Awq,
    Mixed,
}

/// W6-plane layout of one projection (`LayerQuantMeta.weight_bits = 6`): codes `c = 4h + l` in
/// `[-34, 29]` stored as a W4 plane `h` and a W2 plane `l` concatenated along `K`, so every
/// subgraph of the projection takes `2k` A16 input channels `[factor * q ; q]` with
/// `|q| <= a16_code_max`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct W6PlanesMeta {
    /// Logical input channels `K` of the projection (the subgraphs see `2K`).
    pub k: u32,
    /// Weight of the W4 plane (`4`).
    pub factor: u32,
    /// Largest A16 input code `q` the host may write (`8159`).
    pub a16_code_max: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerQuantMeta {
    pub name: String,
    pub weight_bits: u8,
    pub act_bits: u8,
    pub group_size: u32,
    pub method: QuantMethodTag,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scales: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zero_points: Vec<i32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub smooth_scales: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outlier_channels: Vec<u32>,
    /// Present only on W6-plane projections (`weight_bits = 6`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w6_planes: Option<W6PlanesMeta>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XyloQuant {
    pub scheme: QuantScheme,
    pub default_weight_bits: u8,
    pub default_act_bits: u8,
    pub default_group_size: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<LayerQuantMeta>,
    /// Importance matrix the build used (`compile-llm --imatrix`); absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imatrix: Option<ImatrixMeta>,
    /// Per-projection width map the build used (`compile-llm --bits-map`); absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bits_map: Option<BitsMapMeta>,
    /// GPTQ Hessian prior of the calibration alone (`compile-llm --imatrix-lambda` without
    /// `--imatrix`); absent otherwise. With `--imatrix` the strength is in [`ImatrixMeta`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gptq_prior: Option<GptqPriorMeta>,
}

/// GPTQ Hessian prior built from the calibration's own mean square input
/// (`xylo_quant.gptq_prior`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GptqPriorMeta {
    /// Strength of the prior (`--imatrix-lambda`).
    pub lambda: f64,
}

/// Importance matrix of a build (`xylo_quant.imatrix`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImatrixMeta {
    /// SHA-256 of the imatrix file (lowercase hex).
    pub sha256: String,
    /// File format: `"gguf"` or `"dat"`.
    pub format: String,
    /// Calibration data sets the file names.
    pub datasets: Vec<String>,
    /// Chunks the file was collected over.
    pub chunk_count: u32,
    /// Tokens per chunk (`0` in legacy files).
    pub chunk_size: u32,
    /// Blend weight `W` of the imatrix against the calibration diagonal.
    pub weight: f64,
    /// Strength of the GPTQ Hessian prior.
    pub lambda: f64,
    /// Entries of the file that describe an input of the build.
    pub entries_used: u32,
}

/// Per-projection width map of a build (`xylo_quant.bits_map`). `{"rules": rules}` is itself a
/// valid `--bits-map` document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BitsMapMeta {
    /// SHA-256 of the `--bits-map` file (lowercase hex).
    pub sha256: String,
    /// The rules in file order.
    pub rules: Vec<BitsMapRuleMeta>,
}

/// One `--bits-map` rule: `layers` as written in the file, the canonical `role` name, `bits`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BitsMapRuleMeta {
    pub layers: String,
    pub role: String,
    pub bits: u8,
}

// ---------------------------------------------------------------------------
// 5. xylo_mesh: multi-card Tensor-Parallel / Pipeline-Parallel sharding spec
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CollectiveOp {
    AllReduceSum,
    AllReduceAvg,
    AllGather,
    SendRecv,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshCollectiveSpec {
    pub stage_name: String,
    pub op: CollectiveOp,
    pub participating_cards: Vec<u32>,
    pub tensor_elements: u64,
    pub dtype_bytes: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardMemoryBudget {
    pub card_index: u32,
    pub ddr_total_bytes: u64,
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub scratch_bytes: u64,
    pub assigned_layers: [u32; 2],
}

impl CardMemoryBudget {
    pub fn total_used_bytes(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.kv_cache_bytes)
            .saturating_add(self.scratch_bytes)
    }

    pub fn fits_in_ddr(&self) -> bool {
        self.total_used_bytes() <= self.ddr_total_bytes
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XyloMesh {
    pub cards: u32,
    pub tp: u32,
    pub pp: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub device_paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub collectives: Vec<MeshCollectiveSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_card_budgets: Vec<CardMemoryBudget>,
}

// ---------------------------------------------------------------------------
// 6. xylo_hybrid: CPU/NPU hybrid cut-graph DAG descriptor
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HostOpKind {
    RmsNorm,
    LayerNorm,
    RoPE,
    SwiGLU,
    GeGLU,
    Softmax,
    TopK,
    YoloNms,
    RgbNormalize,
    MelSpectrogram,
    RouterTopK,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HybridNodeKind {
    NpuSubgraph {
        component: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        entry_point: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        core_mode: Option<String>,
    },
    HostOp {
        op: HostOpKind,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        attrs: BTreeMap<String, serde_json::Value>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridNode {
    pub id: String,
    pub node: HybridNodeKind,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XyloHybridGraph {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub nodes: Vec<HybridNode>,
}
