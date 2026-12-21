// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Schema definitions shared by `.dxnn` v9 `xylo_ext` and `.dxpack` (`DXPK` v1) bundles.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Current `xylo_ext` schema version.
pub const XYLO_EXT_VERSION: u32 = 1;

/// Current `.dxpack` manifest schema version.
pub const DXPACK_MANIFEST_VERSION: u32 = 1;

/// Supported packed weight bitwidths on DX-M1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum WeightBits {
    W2,
    W4,
    W5,
    W6,
    W7,
    W8,
}

impl WeightBits {
    pub fn bits(self) -> u8 {
        match self {
            WeightBits::W2 => 2,
            WeightBits::W4 => 4,
            WeightBits::W5 => 5,
            WeightBits::W6 => 6,
            WeightBits::W7 => 7,
            WeightBits::W8 => 8,
        }
    }

    pub fn from_bits(bits: u8) -> Option<Self> {
        match bits {
            2 => Some(WeightBits::W2),
            4 => Some(WeightBits::W4),
            5 => Some(WeightBits::W5),
            6 => Some(WeightBits::W6),
            7 => Some(WeightBits::W7),
            8 => Some(WeightBits::W8),
            _ => None,
        }
    }
}

/// Optional `xylo_ext` extension attached to a `.dxnn` v9 container.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct XyloExt {
    #[serde(default = "default_xylo_ext_version")]
    pub version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant: Option<QuantExt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub io_hints: Option<IoHints>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_dag: Option<HybridDag>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exec_chain: Option<ExecChainSpec>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

fn default_xylo_ext_version() -> u32 {
    XYLO_EXT_VERSION
}

impl Default for XyloExt {
    fn default() -> Self {
        Self { version: XYLO_EXT_VERSION, quant: None, io_hints: None, hybrid_dag: None, exec_chain: None, metadata: BTreeMap::new() }
    }
}

/// Per-block mixed-bitwidth, two-plane residual, outlier channel, and group quantization metadata.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct QuantExt {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_bits: Option<WeightBits>,
    #[serde(default)]
    pub two_plane_residual: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocks: Vec<QuantBlock>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outliers: Vec<OutlierChannelSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_group: Option<GroupQuantSpec>,
    /// Weight quantizer that produced the codes (for example `plus`, `gptq`, `rtn`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// Importance matrix the weight quantizer used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imatrix: Option<ImatrixRef>,
    /// Calibration data behind the activation ranges and Hessians (free text).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<String>,
}

/// An importance matrix (llama.cpp `imatrix`, GGUF or legacy `.dat`) by content hash.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImatrixRef {
    /// SHA-256 of the file bytes, 64 lowercase hex digits.
    pub sha256: String,
    /// `gguf` or `dat`.
    pub format: String,
    /// `imatrix.datasets` of a GGUF file, or the dataset name a legacy file ends with.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub datasets: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_size: Option<u32>,
    /// Tensor entries read for this graph (for example `blk.0.attn_q.weight`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entries: Vec<String>,
}

/// Quantization specification for a single block, layer, or tile range.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantBlock {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cmd_range: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tile_indices: Vec<u32>,
    pub weight_bits: WeightBits,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub act_bits: Option<u8>,
    #[serde(default)]
    pub two_plane_residual: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scales: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zero_points: Vec<i32>,
}

/// Outlier channel masks and host-side scale/weight references.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutlierChannelSpec {
    pub tensor: String,
    pub channel_indices: Vec<u32>,
    pub scales: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zero_points: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_tensor_ref: Option<String>,
}

/// Group-wise quantization parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroupQuantSpec {
    pub group_size: u32,
    #[serde(default = "default_true")]
    pub symmetric: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scales: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zero_points: Vec<i32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_scales: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bias: Vec<f32>,
}

fn default_true() -> bool {
    true
}

/// Tensor memory layout hint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TensorLayout {
    #[default]
    Nchw,
    Nhwc,
}

/// Declarative pre- and post-processing hints for vision, classification, and audio models.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct IoHints {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rgb_normalize: Option<RgbNormalizeHint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yolo: Option<YoloHint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classification: Option<ClassificationHint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_mel: Option<AudioMelHint>,
}

/// RGB image normalization, layout stride, and letterbox resizing parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RgbNormalizeHint {
    pub mean: [f32; 3],
    pub std: [f32; 3],
    #[serde(default = "default_u8_scale")]
    pub scale: f32,
    #[serde(default)]
    pub bgr: bool,
    #[serde(default)]
    pub output_layout: TensorLayout,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nhwc_stride_bytes: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub letterbox: Option<LetterboxHint>,
}

fn default_u8_scale() -> f32 {
    1.0 / 255.0
}

/// Aspect-ratio preserving letterbox parameters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LetterboxHint {
    pub target_width: u32,
    pub target_height: u32,
    #[serde(default = "default_pad_value")]
    pub pad_value: u8,
    #[serde(default = "default_stride_align")]
    pub stride_align: u32,
}

fn default_pad_value() -> u8 {
    114
}

fn default_stride_align() -> u32 {
    32
}

/// Anchor-free YOLO decode and NMS parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct YoloHint {
    #[serde(default = "default_true")]
    pub anchor_free: bool,
    pub num_classes: u32,
    #[serde(default = "default_reg_max")]
    pub reg_max: u32,
    #[serde(default = "default_yolo_strides")]
    pub strides: Vec<u32>,
    #[serde(default = "default_conf_threshold")]
    pub conf_threshold: f32,
    #[serde(default = "default_iou_threshold")]
    pub iou_threshold: f32,
    #[serde(default = "default_max_detections")]
    pub max_detections: usize,
    pub input_width: u32,
    pub input_height: u32,
    #[serde(default)]
    pub class_agnostic: bool,
}

fn default_reg_max() -> u32 {
    16
}

fn default_yolo_strides() -> Vec<u32> {
    vec![8, 16, 32]
}

fn default_conf_threshold() -> f32 {
    0.25
}

fn default_iou_threshold() -> f32 {
    0.45
}

fn default_max_detections() -> usize {
    300
}

/// Softmax and Top-K classification post-processing parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassificationHint {
    #[serde(default = "default_true")]
    pub apply_softmax: bool,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
}

fn default_top_k() -> usize {
    5
}

fn default_temperature() -> f32 {
    1.0
}

/// Audio Mel-spectrogram / STFT frontend parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioMelHint {
    pub sample_rate: u32,
    pub n_fft: u32,
    pub hop_length: u32,
    pub win_length: u32,
    pub n_mels: u32,
    #[serde(default)]
    pub f_min: f32,
    pub f_max: f32,
    #[serde(default = "default_log_floor")]
    pub log_floor: f32,
    #[serde(default = "default_true")]
    pub center: bool,
}

fn default_log_floor() -> f32 {
    1e-10
}

/// Tensor specification for DAG boundary edges.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DagTensorSpec {
    pub name: String,
    pub dtype: HostDType,
    pub shape: Vec<usize>,
}

/// Multi-cut CPU/NPU subgraph execution DAG.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HybridDag {
    pub inputs: Vec<DagTensorSpec>,
    pub outputs: Vec<DagTensorSpec>,
    pub nodes: Vec<DagNode>,
}

/// Single node in a [`HybridDag`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DagNode {
    pub id: String,
    pub op: DagOp,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

/// Built-in NPU and host operators supported in a [`HybridDag`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum DagOp {
    NpuGraph {
        graph_name: String,
    },
    RmsNorm {
        eps: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight_tensor: Option<String>,
    },
    LayerNorm {
        eps: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight_tensor: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bias_tensor: Option<String>,
    },
    RoPE {
        head_dim: usize,
        rope_theta: f32,
        #[serde(default)]
        interleaved: bool,
        #[serde(default)]
        position_offset: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cos_sin_tensor: Option<String>,
    },
    SwiGLU {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        split_dim: Option<usize>,
    },
    GeGLU {
        #[serde(default)]
        approximate: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        split_dim: Option<usize>,
    },
    Softmax {
        #[serde(default = "default_last_axis")]
        axis: i32,
        #[serde(default = "default_temperature")]
        temperature: f32,
    },
    TopK {
        k: usize,
        #[serde(default = "default_true")]
        largest: bool,
        #[serde(default = "default_true")]
        sorted: bool,
    },
    ShortConv {
        kernel_size: usize,
        channels: usize,
        #[serde(default = "default_true")]
        causal: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight_tensor: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bias_tensor: Option<String>,
    },
    Concat {
        #[serde(default = "default_last_axis")]
        axis: i32,
    },
    Scatter {
        #[serde(default)]
        axis: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        indices_tensor: Option<String>,
    },
    YoloNms {
        hint: YoloHint,
    },
    RgbNormalize {
        hint: RgbNormalizeHint,
    },
    MelSpectrogram {
        hint: AudioMelHint,
    },
}

fn default_last_axis() -> i32 {
    -1
}

/// On-device LPDDR5 inter-graph chain and 3-core async pipeline schedule (`dxm1-open 3.2.2` ABI 4).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecChainSpec {
    #[serde(default = "default_abi_version")]
    pub abi_version: u32,
    #[serde(default = "default_max_chain")]
    pub max_chain: u32,
    pub steps: Vec<ChainStep>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<BufferAlias>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_pipeline: Option<AsyncPipelineSpec>,
}

fn default_abi_version() -> u32 {
    4
}

fn default_max_chain() -> u32 {
    8
}

/// Core scheduling mode for a chained NPU step.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode")]
pub enum CoreSchedule {
    #[default]
    SingleCore,
    ThreeCoreBatch {
        batch_group: String,
    },
    AsyncOverlap {
        pipeline_stage: u32,
    },
}

/// Single step in an [`ExecChainSpec`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChainStep {
    pub step_id: u32,
    pub graph_name: String,
    #[serde(default)]
    pub schedule: CoreSchedule,
    #[serde(default)]
    pub skip_in: bool,
    #[serde(default)]
    pub skip_out: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin_us: Option<u32>,
}

/// On-device LPDDR5 output-to-input buffer alias binding between two chain steps.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferAlias {
    pub src_step: u32,
    pub src_output_offset: u64,
    pub dst_step: u32,
    pub dst_input_offset: u64,
    pub byte_len: u64,
    #[serde(default = "default_true")]
    pub zero_copy: bool,
}

/// 3-core async pipeline configuration for `EXEC_SUBMIT` / `EXEC_CHAIN`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncPipelineSpec {
    pub stages: u32,
    #[serde(default = "default_num_cores")]
    pub num_cores: u32,
    #[serde(default = "default_true")]
    pub use_exec_submit: bool,
    #[serde(default = "default_true")]
    pub use_exec_chain: bool,
}

fn default_num_cores() -> u32 {
    3
}

/// Supported model architecture families for declarative `.dxpack` bundles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArchFamily {
    Llama,
    Qwen2,
    Qwen3,
    #[serde(rename = "Qwen3_5")]
    Qwen3_5,
    Qwen4,
    #[serde(rename = "Lfm2_5")]
    Lfm2_5,
    Lfm3,
    Gemma4,
    MiniCpm5,
    Mistral,
    Whisper,
    SenseVoice,
    Vlm,
    OpenPilot,
    Vision,
}

/// Normalization operator family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum NormKind {
    #[default]
    RmsNorm,
    LayerNorm,
    RmsNormUnitOffset,
}

/// Feed-forward activation family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActivationKind {
    #[default]
    SwiGLU,
    GeGLU,
    SiLU,
    GeLU,
    ReLU,
}

/// Per-layer mixer type for hybrid architectures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerKind {
    Attention,
    SlidingAttention,
    ShortConv,
    LinearAttention,
    GatedDeltaNet,
    Ssm,
    Moe,
    VisionBlock,
    AudioBlock,
    Conv2d,
}

/// RoPE frequency scaling parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RopeScaling {
    pub kind: String,
    pub factor: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_freq_factor: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_freq_factor: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_max_position_embeddings: Option<u32>,
}

/// Linked vision or audio encoder inside a multimodal `.dxpack` bundle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EncoderLink {
    pub graph_prefix: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projector_graph: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_mels: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub io_hints: Option<IoHints>,
}

/// Declarative architecture and hyperparameter specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArchSpec {
    pub family: ArchFamily,
    pub model_name: String,
    #[serde(default)]
    pub num_layers: u32,
    #[serde(default)]
    pub hidden_size: u32,
    #[serde(default)]
    pub intermediate_size: u32,
    #[serde(default)]
    pub num_attention_heads: u32,
    #[serde(default)]
    pub num_kv_heads: u32,
    #[serde(default)]
    pub head_dim: u32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_scaling: Option<RopeScaling>,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f64,
    #[serde(default)]
    pub norm_type: NormKind,
    #[serde(default)]
    pub activation: ActivationKind,
    #[serde(default)]
    pub vocab_size: u32,
    #[serde(default)]
    pub max_position_embeddings: u32,
    #[serde(default)]
    pub tie_embeddings: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bos_token_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub eos_token_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_kinds: Vec<LayerKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_conv_kernel: Option<u32>,
    #[serde(default)]
    pub qk_norm: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sliding_window: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_encoder: Option<EncoderLink>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_encoder: Option<EncoderLink>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, serde_json::Value>,
}

fn default_rope_theta() -> f64 {
    10_000.0
}

fn default_norm_eps() -> f64 {
    1e-5
}

impl ArchSpec {
    pub fn minimal(family: ArchFamily, model_name: impl Into<String>) -> Self {
        Self {
            family,
            model_name: model_name.into(),
            num_layers: 0,
            hidden_size: 0,
            intermediate_size: 0,
            num_attention_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            rope_theta: default_rope_theta(),
            rope_scaling: None,
            norm_eps: default_norm_eps(),
            norm_type: NormKind::RmsNorm,
            activation: ActivationKind::SwiGLU,
            vocab_size: 0,
            max_position_embeddings: 0,
            tie_embeddings: false,
            bos_token_id: None,
            eos_token_ids: Vec::new(),
            layer_kinds: Vec::new(),
            short_conv_kernel: None,
            qk_norm: false,
            sliding_window: None,
            vision_encoder: None,
            audio_encoder: None,
            extra: BTreeMap::new(),
        }
    }
}

/// Element data type for aligned host tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HostDType {
    F32,
    F16,
    Bf16,
    I8,
    U8,
    I16,
    U16,
    I32,
    I64,
    Raw,
}

impl HostDType {
    pub fn elem_size(self) -> usize {
        match self {
            HostDType::F32 | HostDType::I32 => 4,
            HostDType::F16 | HostDType::Bf16 | HostDType::I16 | HostDType::U16 => 2,
            HostDType::I8 | HostDType::U8 | HostDType::Raw => 1,
            HostDType::I64 => 8,
        }
    }
}

/// Semantic role of a host tensor inside `.dxpack`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum HostTensorRole {
    Embedding,
    Norm,
    RopeTable,
    OutlierWeights,
    LmHeadShard,
    Scales,
    Bias,
    ShortConv,
    #[default]
    Generic,
}

/// Descriptor for an aligned host tensor stored in a `.dxpack` section.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostTensorEntry {
    pub name: String,
    pub dtype: HostDType,
    pub shape: Vec<usize>,
    pub role: HostTensorRole,
    pub section_id: u32,
    pub offset_in_section: u64,
    pub byte_len: u64,
}

/// Execution role of a bundled NPU graph.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum GraphRole {
    Prefill {
        seq_len: u32,
    },
    Decode,
    LmHead {
        shard: u32,
    },
    VisionEncoder,
    AudioEncoder,
    Projector,
    #[default]
    Generic,
}

/// Summary of an NPU graph input or output tensor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphTensorDesc {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u32>,
    pub offset: u32,
    pub bytes: u32,
}

/// Reference to a slice inside a shared weight pool.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightSliceRef {
    pub pool_id: u32,
    pub pool_offset: u64,
    pub graph_weight_offset: u64,
    pub byte_len: u64,
    pub direct_alias: bool,
}

/// Descriptor for one deduplicated shared weight pool section.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightPoolDesc {
    pub pool_id: u32,
    pub name: String,
    pub section_id: u32,
    pub total_bytes: u64,
    pub logical_bytes: u64,
    pub dedup_saved_bytes: u64,
    pub direct_alias_saved_bytes: u64,
    pub unique_chunks: usize,
    pub reused_chunks: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bitwidths: Vec<u8>,
}

/// Descriptor for one compiled NPU graph bundled inside `.dxpack`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BundledGraphDesc {
    pub name: String,
    #[serde(default)]
    pub role: GraphRole,
    pub target: String,
    pub npu_graph_name: String,
    pub rmap_section_id: u32,
    pub meta_section_id: u32,
    pub commands: u32,
    pub rmap_bytes: u32,
    pub weight_bytes: u32,
    pub input_bytes: u32,
    pub output_bytes: u32,
    pub output_arena: u32,
    pub inputs: Vec<GraphTensorDesc>,
    pub outputs: Vec<GraphTensorDesc>,
    pub weight_refs: Vec<WeightSliceRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xylo_ext: Option<XyloExt>,
}

/// Top-level JSON manifest stored inside a `.dxpack` (`DXPK` v1) archive.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DxPackManifest {
    #[serde(default = "default_manifest_version")]
    pub format_version: u32,
    pub bundle_name: String,
    pub created_by: String,
    pub arch: ArchSpec,
    #[serde(default)]
    pub weight_pools: Vec<WeightPoolDesc>,
    #[serde(default)]
    pub graphs: Vec<BundledGraphDesc>,
    #[serde(default)]
    pub host_tensors: Vec<HostTensorEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_section_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_section_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_dag: Option<HybridDag>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exec_chain: Option<ExecChainSpec>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
}

fn default_manifest_version() -> u32 {
    DXPACK_MANIFEST_VERSION
}
