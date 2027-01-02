//! The delta rule and its blocks.

use tt_device::Transport;

use crate::delta_blocks::{Columns, DeltaBlocks, Round};
use crate::delta_rule::DeltaRule;
use crate::matmul::Arithmetic;
use crate::session::Session;
use crate::tensor::{self, DramTensor, TensorError};

/// The raw rule's operands but the state, `[q, k, v, g, beta]`, as their whole tiles.
fn whole_blocks(operands: &[&DramTensor; 6]) -> Result<Vec<DramTensor>, TensorError> {
    let whole = |t: &&DramTensor| {
        let rows = t.rows.next_multiple_of(crate::delta_blocks::BLOCK);
        t.tiles_view(rows, t.cols)
    };
    operands[1..].iter().map(whole).collect()
}

impl<T: Transport> Session<T> {
    /// The Gated DeltaNet's delta rule, as one op: `rule`'s output (padding undefined), and its state
    /// where `rule` names no tensor to write it to. One head a job, a unit a head while there are
    /// units.
    pub fn delta_rule_with(
        &mut self,
        rule: DeltaRule<'_>,
        budget: u64,
    ) -> Result<(DramTensor, Option<DramTensor>), TensorError> {
        let [kd, vd] = rule.dims;
        let heads = rule.items.len();
        let units = self.spread_for(heads * 3 * (kd / 32) * (vd / 32));
        let units = units.min(heads).max(1);
        let (work, fresh) = (self.dram_state()).and_then(|s| rule.work(&mut s.alloc))?;
        let units = units.min(work.jobs.len()).max(1);
        // Three products a token and head, `k S`, `q S` and `k^T d`: `2 kd vd` each.
        let tokens: usize = rule.items.iter().map(|it| it.tokens.len()).sum();
        self.note_flops(
            6 * tokens as u64 * kd as u64 * vd as u64,
            Some(rule.how.fidelity),
        );
        let out = self.execute_on(work, units, budget)?;
        out.set_pad(tensor::Pad::Undefined);
        if let Some(t) = &fresh {
            t.set_pad(tensor::Pad::Undefined);
        }
        Ok((out, fresh))
    }

    /// The chunkwise delta rule's in-order part, as one op: `rule`'s output (padding undefined), and
    /// its state where `rule` names no tensor to write it to. `rule`'s items are whole heads, whose
    /// value columns may be split over several jobs ([`crate::delta_blocks::slices`]: as many as
    /// divide its tiles while every job has a unit), each job a slice's state, `U` and outputs, bit
    /// for bit the head's own columns there.
    pub fn delta_blocks_with(
        &mut self,
        rule: DeltaBlocks<'_>,
        budget: u64,
    ) -> Result<(DramTensor, Option<DramTensor>), TensorError> {
        let [kd, vd] = rule.dims;
        let heads = rule.items.len();
        let spread = self.spread_for(heads * 3 * (kd / 32) * (vd / 32)).max(1);
        let n = crate::delta_blocks::slices(heads, [kd, vd], spread);
        let rule = DeltaBlocks {
            items: &crate::delta_blocks::sliced(rule.items, vd, n),
            dims: [kd, vd / n],
            ..rule
        };
        let units = spread.min(rule.items.len()).max(1);
        let (work, fresh) = (self.dram_state()).and_then(|s| rule.work(&mut s.alloc))?;
        let units = units.min(work.jobs.len()).max(1);
        // Four products a block and job, `W S`, `Qg S`, `P V'` and `Kd^T V'`: `2 32 kd vd` each
        // but `P V'`'s `2 32 32 vd` (`vd` a job's); the forward substitution's
        // `2 (32 31 / 2) (kd + vd)` beside them (on the SFPU).
        let blocks: usize = rule.items.iter().map(|it| it.blocks.len()).sum();
        let b = crate::delta_blocks::BLOCK as u64;
        let [kd, jvd] = rule.dims.map(|n| n as u64);
        self.note_flops(
            blocks as u64 * 2 * b * jvd * (3 * kd + b),
            Some(rule.how.fidelity),
        );
        self.note_flops(blocks as u64 * b * (b - 1) * (kd + jvd), None);
        let out = self.execute_on(work, units, budget)?;
        out.set_pad(tensor::Pad::Undefined);
        if let Some(t) = &fresh {
            t.set_pad(tensor::Pad::Undefined);
        }
        Ok((out, fresh))
    }

    /// A round of tokens that may yet be refused, as one op ([`crate::delta_blocks::delta_blocks_round`]):
    /// what its next tokens say, token-major, and the settled state where the round names no tensor for it.
    pub fn delta_blocks_round_with(
        &mut self,
        round: &Round<'_>,
        budget: u64,
    ) -> Result<(DramTensor, Option<DramTensor>), TensorError> {
        use crate::delta_blocks::BLOCK;
        let ([_, vh, kd, vd], held) = (round.dims, round.held);
        let live = round.next[0].0.rows;
        if held.rows.rows > BLOCK || live > BLOCK || round.next.iter().any(|t| t.0.rows != live) {
            return Err(TensorError::Shape(format!(
                "a delta rule's round of {live} tokens after {}: at most {BLOCK} each",
                held.rows.rows
            )));
        }
        let spread = self.spread_for(vh * 3 * (kd / 32) * (vd / 32)).max(1);
        let tokens = held.rows.tiles_view(BLOCK, held.rows.cols)?;
        let views = round.next.iter().map(|t| t.0.tiles_view(BLOCK, t.0.cols));
        let views = views.collect::<Result<Vec<_>, _>>()?;
        let whole = Round {
            held: crate::delta_blocks::Held {
                rows: &tokens,
                live: held.live.min(held.rows.rows),
                ..held
            },
            next: std::array::from_fn(|i| Columns(&views[i], round.next[i].1)),
            ..*round
        };
        let (work, fresh) = self.dram_state().and_then(|s| {
            crate::delta_blocks::delta_blocks_round(&mut s.alloc, &whole, live, spread)
        })?;
        let units = spread.min(work.jobs.len()).max(1);
        // Each block's products as `delta_blocks_raw_with` counts them: all but the outputs' of the first,
        // all but the state's of the second.
        let (b, jobs) = (BLOCK as u64, work.jobs.len() as u64);
        let (kd, vd) = (kd as u64, (vh * vd) as u64 / jobs);
        self.note_flops(
            jobs * 2 * b * (vd * (4 * kd + b) + 2 * b * kd),
            Some(round.how.fidelity),
        );
        self.note_flops(jobs * 2 * b * (b - 1) * (kd + vd), None);
        let out = self.execute_on(work, units, budget)?;
        out.set_pad(tensor::Pad::Undefined);
        if let Some(t) = &fresh {
            t.set_pad(tensor::Pad::Undefined);
        }
        let cols = out.cols;
        Ok((out.into_tiles(live, cols)?, fresh))
    }

    /// The fused L1-resident chunkwise delta rule starting directly from token-major
    /// `[s, q, k, v, g, beta]` and writing token-major `[T, vh * vd_full]`
    /// ([`crate::delta_blocks::delta_blocks_raw`]). `T` need not be whole blocks: the last block's
    /// missing rows are rows of zeros, bit for bit (`step428_delta_wy_raw`).
    pub fn delta_blocks_raw_with(
        &mut self,
        operands: [&DramTensor; 6],
        s_out: Option<&DramTensor>,
        dims: [usize; 4],
        how: Arithmetic,
        budget: u64,
    ) -> Result<(DramTensor, Option<DramTensor>), TensorError> {
        let [_, vh, kd, vd] = dims;
        let work_est = vh * 3 * (kd / 32) * (vd / 32);
        let spread = self.spread_for(work_est).max(1);
        let t_rows = operands[1].rows;
        let nb = t_rows.div_ceil(crate::delta_blocks::BLOCK);
        let split = crate::delta_blocks::slices(vh, [kd, vd], spread);
        let job_vd = vd / split;
        let in_two = crate::delta_blocks::split_pays(nb, vh * split, spread)
            && crate::delta_blocks::fits_split([kd, vd], job_vd);
        // Rows short of a block: the block's rest decays by `exp(0)` and writes nothing, as zeros in
        // every operand say. The op then reads and writes whole tiles, the result's rest undefined.
        // Operands of unlike rows are refused below.
        let short = t_rows % crate::delta_blocks::BLOCK != 0
            && operands[1..].iter().all(|t| t.rows == t_rows);
        if short && in_two {
            let mut copies: Vec<Option<DramTensor>> = Vec::with_capacity(5);
            for t in &operands[1..] {
                match self.meet(t, tensor::PadNeed::Zero) {
                    Ok(met) => copies.push(met),
                    Err(e) => {
                        for t in copies.into_iter().flatten() {
                            let _ = self.free(t);
                        }
                        return Err(e);
                    }
                }
            }
            let met = std::array::from_fn(|i| match i {
                0 => operands[0],
                _ => copies[i - 1].as_ref().unwrap_or(operands[i]),
            });
            let made = whole_blocks(&met).and_then(|v| {
                let of = std::array::from_fn(|i| v.get(i.wrapping_sub(1)).unwrap_or(met[0]));
                self.delta_blocks_split(of, s_out, dims, how, spread, budget)
            });
            for t in copies.into_iter().flatten() {
                self.free(t)?;
            }
            let (out, fresh) = made?;
            let cols = out.cols;
            return Ok((out.into_tiles(t_rows, cols)?, fresh));
        }
        if in_two {
            return self.delta_blocks_split(operands, s_out, dims, how, spread, budget);
        }
        let views;
        let (of, live) = if short {
            views = whole_blocks(&operands)?;
            let of = std::array::from_fn(|i| views.get(i.wrapping_sub(1)).unwrap_or(operands[0]));
            (of, t_rows % crate::delta_blocks::BLOCK)
        } else {
            (operands, crate::delta_blocks::BLOCK)
        };
        let (work, fresh) = self.dram_state().and_then(|s| {
            crate::delta_blocks::delta_blocks_raw(&mut s.alloc, of, s_out, dims, live, how, spread)
        })?;
        let units = spread.min(work.jobs.len()).max(1);
        let b = crate::delta_blocks::BLOCK as u64;
        let (kd_u, jvd) = (kd as u64, (vd / split) as u64);
        let jobs = (vh * split) as u64;
        self.note_flops(
            jobs * nb as u64 * 2 * b * (jvd * (3 * kd_u + b) + b * kd_u),
            Some(how.fidelity),
        );
        self.note_flops(jobs * nb as u64 * b * (b - 1) * (kd_u + jvd), None);
        let out = self.execute_on(work, units, budget)?;
        out.set_pad(tensor::Pad::Undefined);
        if let Some(t) = &fresh {
            t.set_pad(tensor::Pad::Undefined);
        }
        if short {
            let cols = out.cols;
            return Ok((out.into_tiles(t_rows, cols)?, fresh));
        }
        Ok((out, fresh))
    }

    /// [`Session::delta_blocks_raw_with`] as two ops, bit for bit
    /// ([`crate::delta_blocks::delta_blocks_split`]).
    fn delta_blocks_split(
        &mut self,
        operands: [&DramTensor; 6],
        s_out: Option<&DramTensor>,
        dims: [usize; 4],
        how: Arithmetic,
        spread: usize,
        budget: u64,
    ) -> Result<(DramTensor, Option<DramTensor>), TensorError> {
        let crate::delta_blocks::SplitWork {
            wide,
            wide_desc,
            recurrence,
            recurrence_planned,
            fresh,
            between,
        } = self.dram_state().and_then(|s| {
            crate::delta_blocks::delta_blocks_split(
                &mut s.alloc,
                operands,
                s_out,
                dims,
                how,
                spread,
            )
        })?;
        let [_, vh, kd, vd] = dims.map(|d| d as u64);
        let b = crate::delta_blocks::BLOCK as u64;
        let blocks = vh * operands[1].rows as u64 / b;
        // `A` and `P`; then `W S`, the outputs and `Kd^T V'`.
        self.note_flops(blocks * 2 * b * (2 * b * kd), Some(how.fidelity));
        self.note_flops(blocks * b * (b - 1) * (kd + vd), None);
        let units = wide.len();
        let first = self.submit_jobs_on(wide, wide_desc, units, budget);
        self.note_flops(blocks * 2 * b * vd * (3 * kd + b), Some(how.fidelity));
        let units = spread.min(recurrence.jobs.len()).max(1);
        first?;
        crate::l1::note_planned(recurrence_planned);
        let out = self.execute_on(recurrence, units, budget)?;
        self.free(between)?;
        for t in [Some(&out), fresh.as_ref()].into_iter().flatten() {
            t.set_pad(tensor::Pad::Undefined);
        }
        Ok((out, fresh))
    }
}
