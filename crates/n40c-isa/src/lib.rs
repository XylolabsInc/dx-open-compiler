// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! PCIe NPU card 64-bit instruction decoder, encoder, bootstrap emitter, static validator, and differ.

pub mod diff;
pub mod isa;
pub mod ledger;
pub mod mac_pairing;
pub mod npu40u;
mod npu40u_trace;
pub mod scalar;
pub mod silicon;
pub mod startup;
pub mod validate;

pub use diff::{DiffEntry, diff_containers, first_difference};
pub use isa::{
    DEP_CH3_COMMIT_FLAG, DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_DMA_SYS_LOAD, DEP_MAC_ENG,
    DEP_MAC_OUT, DEP_MAC0, DEP_MAC1, DEP_SFU, DEP_SRAM_REGION, DEP_SYNC_ACT_MAC, DEP_SYNC_MAC_OUT,
    DEP_VEC, DecodedOp, Instruction, MAC_WEIGHT_W2_FLAG, MAC_WEIGHT_W4_FLAG, SRAM_ACT_0A,
    SRAM_ACT_0B, SRAM_ACT_1A, SRAM_ACT_1B, SRAM_ACT_2A, SRAM_ACT_2B, SRAM_BCAST_SCRATCH,
    SRAM_CLUSTER_L2_BASE, SRAM_DONE_DOORBELL, SRAM_DUMMY_SCRATCH, SRAM_GLOBAL_IMEM_BASE,
    SRAM_GLOBAL_SCRATCH, SRAM_IMEM_BASE, SRAM_LUT_BASE, SRAM_PARAM_BASE, SRAM_WEIGHT_B0,
    SRAM_WEIGHT_B1, decode_stream, encode_stream,
};
pub use silicon::{INPUT_REGION_NUMBERS, find_input_regions_out_of_range};
pub use startup::{
    finish_local, finish_single, is_first_load_gate, program_loader, start_all_engines,
    start_engines, starts_first_load,
};
pub use validate::{
    Finding, SRAM_REGION_MIN_ALIGN, Severity, ValidationReport, dma_sync_u0_in_counted_loop,
    fence_in_counted_loop, find_sub_line_strided_dmas, find_unaligned_sram_regions,
    find_unprecedented_sram_regions, is_dma_sync_u0, sram_region_precedented, sub_line_strided,
    validate_container,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn movi_and_movi_pair_roundtrip() {
        let i1 = Instruction::movi(40, 0x0004_2340);
        assert_eq!(i1.hi, 0x2000_0028);
        assert_eq!(i1.lo, 0x0004_2340);
        assert_eq!(
            i1.decode(),
            DecodedOp::Movi {
                reg: 40,
                imm: 0x0004_2340,
                extra_flags: 0,
            }
        );

        let i2 = Instruction::movi_pair(6, 7, 0x1000, 4);
        assert_eq!(i2.hi, 0x2400_0187);
        assert_eq!(i2.lo, (0x1000u32 << 16) | 4);
        assert_eq!(
            i2.decode(),
            DecodedOp::MoviPair {
                reg_hi: 6,
                reg_lo: 7,
                imm_hi: 0x1000,
                imm_lo: 4,
            }
        );
    }

    #[test]
    fn dma_load_and_store_encode_their_fields() {
        // DDR[r2] -> r3, lines=r5, chunk=r4
        assert_eq!(
            Instruction::dma_load_1d(2, 3, 5, 4),
            Instruction::new(0x0c21_0820, 0xa188_0800)
        );
        // DDR[r40] -> r33, lines=r12, chunk=r9: register numbers above 31
        assert_eq!(
            Instruction::dma_load_1d(40, 33, 12, 9),
            Instruction::new(0x0c34_1249, 0x9092_0800)
        );
        // DMA_STORE has unit=5 (0xa0_0000), b_src=0, b_dst=8
        let st = Instruction::dma_store_1d(22, 27, 7, 6);
        assert_eq!(st.major_opcode(), 0x0c);
        assert_eq!((st.hi >> 21) & 0x7, 5);
        assert_eq!(st.lo & 0xf, 8);
        assert_eq!((st.lo >> 8) & 0xf, 0);
    }

    #[test]
    fn mac_exec_10_and_sram_region_encode_their_fields() {
        // One operand register per 5-bit field
        let mac = Instruction::mac_exec_10([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0x00);
        assert_eq!(mac, Instruction::new(0x1022_190a, 0x63a1_2a00));
        assert_eq!(
            mac.decode(),
            DecodedOp::MacExec {
                regs: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                flags: 0x00,
                raw_hi: mac.hi & 0x03ff_ffff,
                raw_lo: mac.lo,
            }
        );

        // A first register above 7 reaches into the opcode byte
        let high = Instruction::mac_exec_10([31, 30, 29, 28, 27, 26, 25, 24, 23, 22], 0x00);
        assert_eq!(high, Instruction::new(0x13fe_ef37, 0xace2_f600));

        // SRAM_08 ch=0x9 slot=r48 umask=r52 zero=r0 sram=r58 len=r60
        let s8 = Instruction::sram_region(0x9, 48, 52, 0, 58, 60);
        assert_eq!(s8, Instruction::new(0x089c_3403, 0xaf00_0801));
    }

    #[test]
    fn phase2_isa_encoders_place_their_fields() {
        // DYN_DEP_00 ch=0 sig=r50 wait=r51
        assert_eq!(
            Instruction::dyn_dep(false, 0x0, 50, 51),
            Instruction::new(0x0000_000c, 0xb2cb_3cf3)
        );
        // SFU_EXEC fl=0x12, one operand register per field
        assert_eq!(
            Instruction::sfu_exec_10([31, 30, 29, 28, 27, 26, 25, 24, 23, 22], 0x12),
            Instruction::new(0x1bfe_ef37, 0xace2_f612)
        );
        // ALU_REG 0x4c mul (sub=0x20, rd=r50, rs1=r51, rs2=r52)
        assert_eq!(
            Instruction::alu_reg_4c(0x20, 50, 51, 52),
            Instruction::new(0x4c83_4cf2, 0x0000_0000)
        );
        // ALU_REG 0x4d sub (sub=0x00, rd=r50, rs1=r51, rs2=r52)
        assert_eq!(
            Instruction::alu_reg_4d(0x00, 50, 51, 52),
            Instruction::new(0x4d03_4cf2, 0x0000_0000)
        );
        // CTRL 0x77 r50, mode=0
        assert_eq!(
            Instruction::ctrl_77(50, 0),
            Instruction::new(0x7700_0032, 0x0000_0000)
        );
    }
}
