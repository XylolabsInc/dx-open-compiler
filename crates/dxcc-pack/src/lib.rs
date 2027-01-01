// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Open format extensions for DEEPX DX-M1:
//! - Optional `xylo_ext` JSON section inside standard `.dxnn` v9 files (100% backward-compatible).
//! - Unified `.dxpack` (`DXPK` v1) multi-graph shared-weight bundle format.

pub mod bundle;
pub mod convert;
pub mod format;
pub mod pool;
pub mod schema;
pub mod xylo_ext;

pub use dx_pack::xyloq_layout::XYLOQ_MAGIC;
pub use bundle::{BuildReport, DxPackBuilder, DxPackReader, DxPackValidator, GraphMetaPayload, ValidationReport};
pub use convert::{ConvertOptions, convert_dir_to_dxpack, infer_graph_role};
pub use format::{
    Compression, DXPK_MAGIC, DXPK_VERSION, DxPackHeader, FLAG_HAS_COMPRESSION, FLAG_HAS_SHA256, FLAG_HAS_SHARED_WEIGHT_POOL, HEADER_SIZE,
    PAGE_ALIGN, SectionKind, TOC_ENTRY_SIZE, TOC_FLAG_PAGE_ALIGNED, TocEntry, hex_digest, sha256_bytes,
};
pub use pool::{DEFAULT_CHUNK_SIZE, SharedWeightPool, WEIGHT_ALIGN, reconstruct_weight_blob};
pub use schema::{
    ActivationKind, ArchFamily, ArchSpec, AsyncPipelineSpec, AudioMelHint, BufferAlias, BundledGraphDesc, ChainStep, ClassificationHint,
    CoreSchedule, DXPACK_MANIFEST_VERSION, DagNode, DagOp, DagTensorSpec, DxPackManifest, EncoderLink, ExecChainSpec, GraphRole,
    GraphTensorDesc, GroupQuantSpec, HostDType, HostTensorEntry, HostTensorRole, HybridDag, ImatrixRef, IoHints, LayerKind, LetterboxHint,
    NormKind, OutlierChannelSpec, QuantBlock, QuantExt, RgbNormalizeHint, RopeScaling, TensorLayout, WeightBits, WeightPoolDesc,
    WeightSliceRef, XYLO_EXT_VERSION, XyloExt, YoloHint,
};
pub use xylo_ext::{
    XYLO_EXT_SECTION, attach_xylo_ext, attach_xylo_ext_bytes, read_xylo_ext, read_xylo_ext_from_bytes, strip_xylo_ext, validate_exec_chain,
    validate_hybrid_dag, validate_xylo_ext,
};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("format error: {0}")]
    Format(String),
    #[error("checksum mismatch: {0}")]
    Checksum(String),
    #[error("compression error: {0}")]
    Compression(String),
    #[error("invalid argument: {0}")]
    Invalid(String),
    #[error("container: {0}")]
    Container(#[from] dxcc_container::Error),
    #[error("xyloq: {0}")]
    Xyloq(#[from] xyloq::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
