//! The kernels of a raw job: a block's wide tensors, computed in L1, then its recurrence.

use std::sync::Arc;
use tensix_isa::backend::Gpr;
use tensix_isa::l1::SLOT_DATA;

use tensix_isa::dm::TILE_SLOT;
use tensix_isa::tile::L1Format;

use super::raw::{plan_raw_slots, probing_raw, raw_tiles_needed, RawSlots};
use super::{kernels, shape_error};
use crate::emit;
use crate::job::slot;
use crate::laid;
use crate::matmul::{self, Arithmetic, KernelForm, OutputTile, SrcRoute};
use crate::memo::{Keep, KeptPrograms};
use crate::sfpu::kernel as sk;
use crate::sfpu::ops::Broadcast;
use crate::sfpu::SfpuOp;
use crate::sfpu_roles::SfpuRoles;
use crate::tensor::{Result, Step};

/// `Dst` row holding `g_scan` (`G[i]` broadcast across columns) in `prep_g_beta` while `OUT_ROW`
/// computes `exp(G[i])`. Disjoint from `A_ROW..SPILL_ROW` (0..320); well inside 32-bit `Dst` (512).
pub(super) const G_SCAN_ROW: u32 = 320;

/// GPRs for multi-tile unpack/pack helpers in `delta_blocks_raw`.
pub(super) const RAW_A_GPR: Gpr = Gpr::R32;
pub(super) const RAW_B_GPR: Gpr = Gpr::R33;
pub(super) const RAW_OUT_GPR: Gpr = Gpr::R34;

/// Pack one `Dst` tile base (`row`) to L1 slot `dst` using `RAW_OUT_GPR`.
fn pack_one_tile(pack: &mut Vec<tensix_isa::isa::Instruction>, dst: u32, row: u32) {
    use tensix_isa::backend::set_gpr;
    pack.extend(set_gpr(
        RAW_OUT_GPR,
        crate::datapath::pack_dest_units(dst + SLOT_DATA),
    ));
    pack.extend(crate::datapath::pack_tile_from_dst_gpr_as(
        RAW_OUT_GPR,
        None,
        row,
        L1Format::Fp32,
    ));
}

/// SFPU math body for K0a (`prep_g_beta`):
/// - Inputs: `A_ROW` (`g_tile`), `B_ROW` (`beta_tile`).
/// - Outputs:
///   - `B_ROW`: `beta_col` (`beta[i]` broadcast across all 32 cols)
///   - `G_SCAN_ROW`: `g_scan` (`G[i] = cumsum(g)[i]` broadcast across all 32 cols)
///   - `OUT_ROW`: `grow` (`exp(G[i])`)
///   - `C_ROW`: `gamma` (`exp(G[31])`)
///   - `SPILL_ROW`: `tail` (`exp(G[31] - G[i])`)
pub(crate) fn prep_g_beta_code([g_col, beta_col]: [u32; 2], skip_decay: bool) -> crate::code::Code {
    use crate::sfpu::{Format, LReg, LoopPolicy, Program};
    use sk::{A_ROW, B_ROW, C_ROW, OUT_ROW, SPILL_ROW};
    let mut p = Program::with_policy(LoopPolicy::Replay);
    // 1. Broadcast the head's column of `beta` in `B_ROW` and of `g` in `A_ROW`.
    p.broadcast_col(B_ROW, beta_col);
    p.broadcast_col(A_ROW, g_col);

    // 2. Inclusive sum scan along rows `0..32` on col-half 0 (identical across all cols).
    //    Matches `sfpu::scan::ScanOp::Sum`'s exact `transpose4` + `add` order.
    p.loadi_bits(LReg::L4, 0);
    for g in 0..8u32 {
        let row = if g < 4 { 4 * g } else { 32 + 4 * (g - 4) };
        p.load(LReg::L0, Format::Fp32, A_ROW + row);
        p.transpose4();
        for reg in [LReg::L0, LReg::L1, LReg::L2, LReg::L3] {
            p.add(LReg::L4, reg, LReg::L4);
            p.mov(LReg::L4, reg);
        }
        p.transpose4();
        for d in [0u32, 2, 16, 18] {
            p.store(LReg::L0, Format::Int32, G_SCAN_ROW + row + d);
            p.store(LReg::L0, Format::Int32, OUT_ROW + row + d);
        }
    }

    // 3. Broadcast `G[31]` (lane row 3 of `G_SCAN_ROW + 44`) into every row & col of `C_ROW`.
    p.load(LReg::L0, Format::Int32, G_SCAN_ROW + 44);
    p.transpose4();
    p.mov(LReg::L3, LReg::L0);
    p.mov(LReg::L3, LReg::L1);
    p.mov(LReg::L3, LReg::L2);
    p.transpose4();
    p.for_each_row_group(64, |p, o| {
        p.store(LReg::L0, Format::Int32, C_ROW + o);
    });

    // 4. `SPILL_ROW = C_ROW - G_SCAN_ROW` (`G[31] - G[i]`), or zeroed under `skip_decay`.
    p.for_each_row_group(64, |p, o| {
        if skip_decay {
            p.store(LReg::ZERO, Format::Int32, SPILL_ROW + o);
        } else {
            p.load(LReg::L0, Format::Fp32, C_ROW + o);
            p.load(LReg::L1, Format::Fp32, G_SCAN_ROW + o);
            p.sub(LReg::L0, LReg::L1, LReg::L0);
            p.store(LReg::L0, Format::Fp32, SPILL_ROW + o);
        }
    });

    // 5. `exp` on `OUT_ROW` (`grow`), `C_ROW` (`gamma`), `SPILL_ROW` (`tail`).
    for dst in [OUT_ROW, C_ROW, SPILL_ROW] {
        p.for_each_row_group(64, |p, o| {
            if skip_decay {
                p.store(LReg::ONE, Format::Fp32, dst + o);
            } else {
                p.load(LReg::L0, Format::Fp32, dst + o);
                crate::sfpu::ops::exp_program(p, LReg::L0, LReg::L7);
                p.store(LReg::L7, Format::Fp32, dst + o);
            }
        });
    }
    p.finish_code()
}

/// SFPU math body for K0b (`decay_masks`):
/// - Input: `A_ROW` (`g_scan`, where every column of row `i` holds `G[i]`).
/// - Outputs:
///   - `OUT_ROW`: `strict` (`i > j ? exp(G[i] - G[j]) : 0.0`)
///   - `C_ROW`: `lower` (`i >= j ? exp(G[i] - G[j]) : 0.0`)
pub(crate) fn decay_masks_code(skip_decay: bool) -> crate::code::Code {
    use crate::sfpu::{Cond, Format, LReg, LoopPolicy, Program};
    use sk::{A_ROW, B_ROW, C_ROW, OUT_ROW, SPILL_ROW};
    let mut p = Program::with_policy(LoopPolicy::Replay);

    // 1. Construct `G_col[i, j] = G[j]` in `B_ROW` across the 4 8-column blocks.
    //    `SFPTRANSP` transposes both `L0..L3` and `L4..L7`, so keep the running `G_col`
    //    row in `SPILL_ROW` across each `transpose4()` and match `2 * col_lane = LANE_X2 & 14`.
    for face_col in 0..2u32 {
        for parity in 0..2u32 {
            let block_off = 16 * face_col + 2 * parity;
            p.store(LReg::ZERO, Format::Int32, SPILL_ROW);
            for k in 0..4u32 {
                let g_src = 4 * face_col + k;
                let row_src = if g_src < 4 {
                    4 * g_src
                } else {
                    32 + 4 * (g_src - 4)
                };
                p.load(LReg::L0, Format::Int32, A_ROW + row_src);
                p.mov(LReg::L0, LReg::L1);
                p.mov(LReg::L0, LReg::L2);
                p.mov(LReg::L0, LReg::L3);
                p.transpose4();
                let (even_r, odd_r) = if parity == 0 {
                    (LReg::L0, LReg::L2)
                } else {
                    (LReg::L1, LReg::L3)
                };
                p.load(LReg::L4, Format::Int32, SPILL_ROW);
                p.loadi_bits(LReg::L6, 14);
                p.and(LReg::LANE_X2, LReg::L6, LReg::L5);
                p.iadd_imm(LReg::L5, -(4 * k as i32), LReg::L6);
                p.if_(Cond::Eq0(LReg::L6), |p| p.mov(even_r, LReg::L4));
                p.iadd_imm(LReg::L5, -(4 * k as i32 + 2), LReg::L6);
                p.if_(Cond::Eq0(LReg::L6), |p| p.mov(odd_r, LReg::L4));
                p.store(LReg::L4, Format::Int32, SPILL_ROW);
            }
            p.load(LReg::L4, Format::Int32, SPILL_ROW);
            for row_base in [0u32, 32] {
                for r in 0..4u32 {
                    p.store(
                        LReg::L4,
                        Format::Int32,
                        B_ROW + row_base + block_off + 4 * r,
                    );
                }
            }
        }
    }

    // 2. Compute `diff = A_ROW - B_ROW` into `SPILL_ROW`, zero `OUT_ROW` and `C_ROW`.
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, B_ROW + o);
        p.sub(LReg::L0, LReg::L1, LReg::L0);
        p.store(LReg::L0, Format::Fp32, SPILL_ROW + o);
        p.store(LReg::ZERO, Format::Int32, OUT_ROW + o);
        p.store(LReg::ZERO, Format::Int32, C_ROW + o);
    });

    // 3. `exp(diff)` via ONE `REPLAY`-looped row group over all 64 rows, then zero F1 (16..32).
    //    `F2` (32..48) has all `i > j`; `F0`/`F3` get masked in step 4.
    p.for_each_row_group(64, |p, o| {
        if skip_decay {
            p.store(LReg::ONE, Format::Fp32, OUT_ROW + o);
            p.store(LReg::ONE, Format::Fp32, C_ROW + o);
        } else {
            p.load(LReg::L0, Format::Fp32, SPILL_ROW + o);
            crate::sfpu::ops::exp_program(p, LReg::L0, LReg::L7);
            p.store(LReg::L7, Format::Fp32, OUT_ROW + o);
            p.store(LReg::L7, Format::Fp32, C_ROW + o);
        }
    });
    for r in 0..4u32 {
        for half in [0u32, 2] {
            let o = 16 + 4 * r + half;
            p.store(LReg::ZERO, Format::Int32, OUT_ROW + o);
            p.store(LReg::ZERO, Format::Int32, C_ROW + o);
        }
    }

    // 4. Mask upper triangle of F0 (0..16) and F3 (48..64): `strict` zeros `i <= j`, `lower` zeros `i < j`.
    //    Inside a 16x16 face: `row = 4 * r + lane_row`, `col = 2 * col_lane + parity`.
    p.loadi_bits(LReg::L4, (-4i32) as u32);
    p.mov(LReg::LANE_X2, LReg::L5);
    p.shr_by(LReg::L4, LReg::L5); // L5 = lane_row (0..3)
    p.loadi_bits(LReg::L6, 14);
    p.and(LReg::LANE_X2, LReg::L6, LReg::L6); // L6 = 2 * col_lane (0,2,..,14)
    for r in 0..4u32 {
        p.iadd_imm(LReg::L5, 4 * r as i32, LReg::L1); // L1 = row (0..15)
        for parity in 0..2u32 {
            let half = 2 * parity;
            if parity == 0 {
                p.mov(LReg::L6, LReg::L2);
            } else {
                p.iadd_imm(LReg::L6, 1, LReg::L2);
            }
            p.isub_from(LReg::L1, LReg::L2); // L2 = row - col
                                             // lower (`C_ROW`): zero where `row - col < 0`.
            p.if_(Cond::Lt0(LReg::L2), |p| {
                for face in [0u32, 48] {
                    p.store(LReg::ZERO, Format::Int32, C_ROW + face + 4 * r + half);
                }
            });
            // strict (`OUT_ROW`): zero where `row - col - 1 < 0` (i.e., `row <= col`).
            p.iadd_imm(LReg::L2, -1, LReg::L3);
            p.if_(Cond::Lt0(LReg::L3), |p| {
                for face in [0u32, 48] {
                    p.store(LReg::ZERO, Format::Int32, OUT_ROW + face + 4 * r + half);
                }
            });
        }
    }
    p.finish_code()
}

/// K0a (`prep_g_beta`): a block's `beta` and running gate sums, for a head in the columns `cols` of the
/// tiles of `g` and `beta`.
fn prep_g_beta_step(keep: &Keep, at: &RawSlots, cols: [u32; 2], skip_decay: bool) -> Result<Step> {
    let planned = sk::plan_layout(1, sk::Operands::Binary).map_err(shape_error)?;
    let mut roles = SfpuRoles::new(at.g_tile, planned.sems);
    roles.unpacks(None, |unpack| {
        unpack.unpack_tile(RAW_A_GPR, at.g_tile, sk::A_ROW);
        unpack.unpack_tile(RAW_B_GPR, at.beta_tile, sk::B_ROW);
    });
    roles.computes(None, |math| math.code(&prep_g_beta_code(cols, skip_decay)));
    roles.packs(None, |pack| {
        for (to, row) in [
            (at.beta_col, sk::B_ROW),
            (at.g_scan, G_SCAN_ROW),
            (at.grow, sk::OUT_ROW),
            (at.inner.gamma, sk::C_ROW),
            (at.tail, sk::SPILL_ROW),
        ] {
            pack.pack_tile(RAW_OUT_GPR, to, row);
        }
    });
    let roles = roles.finish("prep_g_beta").map_err(shape_error)?;
    Ok(Step::kernel(keep.programs(roles), planned.init, None))
}

/// K0b (`decay_masks`): the decay between every two rows of a block, below the diagonal and from it.
fn decay_masks_step(keep: &Keep, at: &RawSlots, skip_decay: bool) -> Result<Step> {
    let planned = sk::plan_layout(1, sk::Operands::Binary).map_err(shape_error)?;
    let mut roles = SfpuRoles::new(at.g_scan, planned.sems);
    roles.unpacks(None, |unpack| {
        unpack.unpack_tile(RAW_A_GPR, at.g_scan, sk::A_ROW);
    });
    roles.computes(None, |math| math.code(&decay_masks_code(skip_decay)));
    roles.packs(None, |pack| {
        pack.pack_tile(RAW_OUT_GPR, at.strict, sk::OUT_ROW);
        pack.pack_tile(RAW_OUT_GPR, at.lower, sk::C_ROW);
    });
    let roles = roles.finish("decay_masks").map_err(shape_error)?;
    Ok(Step::kernel(keep.programs(roles), planned.init, None))
}

/// Hardware L1 tile transpose (`kt` tiles from `src` to `dst`) via `unpack_src_transposed_config`
/// (`Haloize_mode = 1`, TF32 matching `outer`'s `SrcRoute::Tf32FromFp32`) + `MOVA2D(move8_rows=1)`.
fn transpose_kdt_step(
    keep: &Keep,
    src_base: u32,
    dst_base: u32,
    kt: usize,
    route: SrcRoute,
    sems: sk::SfpuSemaphores,
    init: Vec<(tensix_isa::sync::Semaphore, u8, u8)>,
) -> Result<Step> {
    use tensix_isa::backend::{self, Before};
    use tensix_isa::cfg::generated::alu;
    use tensix_isa::isa::generated::typed;
    use tensix_isa::isa::Bits;
    use tensix_isa::matrix::Banks;
    use tensix_isa::sync::{self, Unit};
    let mut unpack = crate::datapath::src_thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut math = matmul::math_prelude();
    let mut pack = vec![crate::datapath::state_id()];

    let mut banks = Banks::after_reset();
    for t in 0..kt {
        let src = slot(src_base, t);
        let dst = slot(dst_base, t);
        for (out_f, src_f) in [0u32, 2, 1, 3].into_iter().enumerate() {
            let last_face = out_f == 3;
            unpack.extend(sync::take(sems.free, Before::UNPACKER));
            let mut words = backend::ConfigWords::new();
            crate::datapath::unpack_src_transposed_config(
                &mut words,
                crate::datapath::flat_descriptor(256),
                src + src_f * 1024,
                route.formats().1,
            )
            .map_err(|e| shape_error(format!("transpose_kdt config: {e:?}")))?;
            emit::built(words.set_all(&[
                (alu::ALU_ACC_CTRL_Fp32_enabled, 1),
                (alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 1),
            ]));
            unpack.extend(crate::datapath::config_program(&words));
            unpack.push(crate::datapath::set_adc_x(
                crate::datapath::Unpacker::SrcA,
                0,
                255,
            ));
            let (u, next) = banks.unpack_a(crate::datapath::UNPACK);
            unpack.push(u);
            unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));

            math.extend(sync::take(sems.unpacked, Before::MATRIX));
            let (m0, next) = next.mova2d(typed::Mova2D {
                move8_rows: Bits::ONE,
                dst_row: emit::dst_row(out_f as u32 * 16),
                ..typed::Mova2D::ZERO
            });
            math.push(m0);
            let (m1, next) = next.mova2d(typed::Mova2D {
                move8_rows: Bits::ONE,
                src_row: Bits::of::<8>(),
                dst_row: emit::dst_row(out_f as u32 * 16 + 8),
                ..typed::Mova2D::ZERO
            });
            math.push(m1);
            math.push(backend::wait_for_matrix(Before::EVERYTHING));
            let (rel, next) = next.release_a();
            math.push(rel);
            banks = next;
            math.extend(sync::post_after(
                Unit::Matrix,
                if last_face { sems.computed } else { sems.free },
            ));
        }
        pack.extend(sync::take(sems.computed, Before::PACKER));
        pack_one_tile(&mut pack, dst, 0);
        pack.extend(sync::post_after(Unit::Packer, sems.free));
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING));
    pack.push(backend::wait_for_packer(Before::EVERYTHING));

    Ok(Step::kernel(keep.plain([unpack, math, pack]), init, None))
}

/// The 17 kernels of [`delta_blocks_raw`] that no head's column is in, for a block whose first `live` rows are
/// tokens.
///
/// [`delta_blocks_raw`]: super::delta_blocks_raw
fn raw_shared_kernels(
    [kt, vt]: [usize; 2],
    live: usize,
    how: Arithmetic,
    skip_decay: bool,
) -> Result<Arc<Vec<Step>>> {
    type Key = ([usize; 2], usize, Arithmetic, bool);
    static KEPT: KeptPrograms<Key, Arc<Vec<Step>>> = KeptPrograms::new("raw delta block kernels");
    let key = ([kt, vt], live, how, skip_decay);
    KEPT.get_or_try_build(key, (), |keep, k, ()| {
        let &([kt, vt], live, how, skip_decay) = k;
        let at =
            plan_raw_slots([kt, vt]).ok_or_else(|| shape_error("a raw job does not fit L1"))?;
        crate::l1::note_planned_top(
            crate::l1::arena().base + raw_tiles_needed([kt, vt]) as u64 * TILE_SLOT,
        );
        let planned_1 = sk::plan_layout(1, sk::Operands::Binary).map_err(shape_error)?;
        let masks = decay_masks_step(keep, &at, skip_decay)?;

        let sfpu_on = |kind: SfpuOp, bcast: Broadcast, tiles: usize, a: u32, b: u32, out: u32| {
            laid::binary(keep, kind, bcast, tiles, [a, b, out]).map_err(shape_error)
        };

        let kbeta = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            kt,
            at.k_raw,
            at.beta_col,
            at.kbeta,
        )?;
        let rw = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            kt,
            at.kbeta,
            at.grow,
            at.inner.r,
        )?;
        let ru = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            vt,
            at.v_raw,
            at.beta_col,
            slot(at.inner.r, kt),
        )?;
        let qg = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            kt,
            at.q_raw,
            at.grow,
            at.inner.qg,
        )?;
        let kd_tmp = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            kt,
            at.k_raw,
            at.tail,
            at.kd_tmp,
        )?;

        // `A_raw = kbeta @ k_raw^T`, `P_raw = q_raw @ k_raw^T` (1 matmul kernel, `b_transposed = true`).
        let ap_outs = vec![
            OutputTile {
                pairs: (0..kt)
                    .map(|kk| (slot(at.kbeta, kk), slot(at.k_raw, kk)))
                    .collect(),
                out: at.a_raw + SLOT_DATA,
            },
            OutputTile {
                pairs: (0..kt)
                    .map(|kk| (slot(at.q_raw, kk), slot(at.k_raw, kk)))
                    .collect(),
                out: at.p_raw + SLOT_DATA,
            },
        ];
        let transposed = KernelForm {
            b_transposed: true,
            ..KernelForm::PLAIN
        };
        let ap_mm =
            laid::product(keep, &ap_outs, [2, kt, 1], how, transposed).map_err(shape_error)?;

        let mask_a = sfpu_on(
            crate::kind::MUL,
            Broadcast::None,
            1,
            at.a_raw,
            at.strict,
            at.inner.a,
        )?;
        let mask_p = sfpu_on(
            crate::kind::MUL,
            Broadcast::None,
            1,
            at.p_raw,
            at.lower,
            at.inner.p,
        )?;
        let kdt = transpose_kdt_step(
            keep,
            at.kd_tmp,
            at.inner.kdt,
            kt,
            how.route,
            planned_1.sems,
            planned_1.init,
        )?;

        let inner = kernels([kt, vt], live, how)?;
        let mut all = vec![masks, kbeta, rw, ru, qg, kd_tmp, ap_mm, mask_a, mask_p, kdt];
        all.extend(inner.iter().cloned());
        Ok(Arc::new(all))
    })
}

/// The kernels of a block of [`delta_blocks_raw`], in order, for a head in the columns `cols` of the tiles
/// of `g` and `beta`: the first is those columns' own, the others [`raw_shared_kernels`].
///
/// [`delta_blocks_raw`]: super::delta_blocks_raw
fn build_raw_kernels(
    keep: &Keep,
    [kt, vt]: [usize; 2],
    (cols, live): ([u32; 2], usize),
    how: Arithmetic,
    skip_decay: bool,
) -> Result<Vec<Step>> {
    let at = plan_raw_slots([kt, vt]).ok_or_else(|| shape_error("a raw job does not fit L1"))?;
    let prep_g = prep_g_beta_step(keep, &at, cols, skip_decay)?;
    let shared = raw_shared_kernels([kt, vt], live, how, skip_decay)?;
    let mut all = Vec::with_capacity(1 + shared.len());
    all.push(prep_g);
    all.extend(shared.iter().cloned());
    Ok(all)
}

///
/// The first `live` rows of the block are tokens, the others zeros ([`clear_dead_rows`]).
pub(super) fn raw_kernels(
    tiles: [usize; 2],
    (cols, live): ([u32; 2], usize),
    how: Arithmetic,
) -> Result<Arc<Vec<Step>>> {
    type Key = ([usize; 2], ([u32; 2], usize), Arithmetic, bool);
    static KEPT: KeptPrograms<Key, Arc<Vec<Step>>> =
        KeptPrograms::new("raw delta block kernels by column");
    let key = (tiles, (cols, live), how, probing_raw());
    KEPT.get_or_try_build(key, (), |keep, k, ()| {
        let &(tiles, head, how, skip_decay) = k;
        build_raw_kernels(keep, tiles, head, how, skip_decay).map(Arc::new)
    })
}

/// What a block's tokens are there for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Part {
    Both,
    /// The state they leave; their `Q` is not read.
    State,
    /// What they say, the state not taking them.
    Outputs,
}

impl Part {
    /// The kernels of [`raw_kernels`] the part needs, in order.
    pub(super) fn of(self, all: &[Step]) -> impl Iterator<Item = Step> + '_ {
        // `prep_g`, `masks`, `kbeta`, `rw`, `ru`, `qg`, `kd_tmp`, `ap`, `mask_a`, `mask_p`, `kdt`, the
        // solve, `ws`, `sub`, `o`, `decay`, `outer` and `add`.
        const ALL: usize = 18;
        assert_eq!(all.len(), ALL, "a raw block's kernels");
        let skipped: &[usize] = match self {
            Part::Both => &[],
            Part::State => &[5, 9, 14],
            Part::Outputs => &[6, 10, 15, 16, 17],
        };
        let kept = (0..ALL).filter(|i| !skipped.contains(i));
        kept.map(|i| all[i].clone())
    }
}

/// The math program of [`clear_dead_rows`]: a tile whose rows from `live` on are zeros.
pub(super) fn dead_rows_code(live: usize) -> crate::code::Code {
    use crate::sfpu::{Cond, Format, LReg, LoopPolicy, Program};
    use sk::{A_ROW, OUT_ROW};
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    // At least 0 in the lane rows from `live` on of the row group it falls in (`LANE_X2` is `16 k` and up
    // in lane row `k`).
    p.iadd_imm(LReg::LANE_X2, -16 * (live % 4) as i32, LReg::L1);
    for g in 0..8 {
        let first = 4 * g;
        for half in [0u32, 2, 16, 18] {
            let at = 32 * (g as u32 / 4) + 4 * (g as u32 % 4) + half;
            if first >= live {
                p.store(LReg::ZERO, Format::Int32, OUT_ROW + at);
                continue;
            }
            p.load(LReg::L0, Format::Int32, A_ROW + at);
            if first + 4 > live {
                p.if_(Cond::Gte0(LReg::L1), |p| p.mov(LReg::ZERO, LReg::L0));
            }
            p.store(LReg::L0, Format::Int32, OUT_ROW + at);
        }
    }
    p.finish_code()
}

/// Zeros in the rows from `live` (1 to 31) on of the `tiles` slots from `first`.
pub(super) fn clear_dead_rows(first: u32, tiles: usize, live: usize) -> Result<Step> {
    static KEPT: KeptPrograms<(u32, usize, usize), Step> =
        KeptPrograms::new("raw delta block dead rows");
    KEPT.get_or_try_build(
        (first, tiles, live),
        (),
        |keep, &(first, tiles, live), ()| {
            let clear = laid::Elementwise {
                operands: sk::Operands::Unary,
                code: dead_rows_code(live),
                tiles,
                a: first,
                b: None,
                c: None,
                out: first,
                takes_b: laid::TakesB::Each,
            };
            clear.step(keep, None).map_err(shape_error)
        },
    )
}

/// Zeros in the rows of the `tiles` slots from `first` where the tile of booleans at `refused` is set.
pub(super) fn clear_refused(first: u32, tiles: usize, refused: u32) -> Result<Step> {
    static KEPT: KeptPrograms<(u32, usize, u32), Step> =
        KeptPrograms::new("raw delta block refused rows");
    KEPT.get_or_try_build(
        (first, tiles, refused),
        (),
        |keep, &(first, tiles, refused), ()| {
            let (kind, whole) = (
                crate::sfpu::ops::kind_sfpu::MASK_FILL,
                crate::sfpu::Scope::TILE,
            );
            let (operands, code) =
                laid::code_of(kind, [0.0; 2], Broadcast::None, whole).map_err(shape_error)?;
            let clear = laid::Elementwise {
                operands,
                code,
                tiles,
                a: first,
                b: Some(refused),
                c: None,
                out: first,
                takes_b: laid::TakesB::One,
            };
            clear.step(keep, None).map_err(shape_error)
        },
    )
}
