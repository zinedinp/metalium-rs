//! Attention over whole rows with a running softmax, a block of keys at a time, and the merge of a
//! chain's pieces.

use std::sync::Arc;

use super::kernels::{kernels, JobOf};
use super::plan::{gathers_of_a_block, kv_format, kv_route, plan_slots, Slots};
use super::{shape_error, Operands, Softmax};
use crate::job::{in_rounds, push_block, read_tiles, slot, write_tiles, Entry, ListNames};
use crate::matmul::{Fidelity, SrcRoute};
use crate::probe::{Probe, Switch};
use crate::tensor::{
    block_ref, share_semaphore_init, DramAlloc, DramTensor, Elem, Job, Result, Step, Work,
};
use tensix_isa::dm::record::GatherWord;

/// [`Softmax::Online`]'s steps as `build_kernels` lays them: the block's part (`0..part`), the
/// combine of parity `p` (`part + p combine..`, `combine` long), the state's start (`init..`, 3
/// long), the result from parity `p` (`result[p]..`, 2 long).
pub(super) struct OnlineSteps {
    part: usize,
    combine: usize,
    init: usize,
    pub(super) result: [usize; 2],
}

/// The online steps' SFPU trim, bit for bit (`docs/learnings/performance-log.md`, the online
/// attention's SFPU trim), always taken: (E) the scale folded into the queries, once a chain, where
/// it is a power of two (`(q s) k = (q k) s` exactly), so a block has no scale step; (A) the
/// combine's column steps (`M`'s merge, its two exponentials, `L`'s update) computed in column 0
/// alone, which is all their readers read ([`crate::sfpu::Scope::column_zero`]); (B1) the exponentials of
/// the scores less their maximum and of `M - M'`, `m_b - M'`, whose arguments are never positive
/// or NaN, with the lower range check alone ([`crate::sfpu::Scope::nonpositive_exponents`]); and `a`
/// and `c` made whole tiles where they are computed (column 0 copied into every column, once a
/// head), so the `O` rescale and `L`'s update hold each head's tile over its run instead of
/// copying the column out again tile by tile.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct OnlineTrim {
    /// The scale is a power of two, so it folds into the queries (E).
    pub(super) fold_scale: bool,
    /// A gate's fault in it, if any.
    pub(super) wrong: Option<TrimFault>,
}

/// What a gate gets wrong in the trim, which must show in its **results**
/// (`probe_attn_trim_wrong`).
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TrimFault {
    /// The `O` rescale, whose every column is read, computed in column 0 alone.
    RescaleInOneColumn,
    /// Every head's `O` rescaled by the first head's `c`.
    FirstHeadsRescale,
}

/// `probe_attn_trim_wrong`'s setting.
static ATTN_TRIM_WRONG: Probe<TrimFault> = Probe::unset();

/// The trim with `fault` in it, or as it is (`None`, the default): a gate's negative controls.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_attn_trim_wrong(fault: Option<TrimFault>) {
    ATTN_TRIM_WRONG.set(fault);
}

/// The trim the online steps take for `scale`: the fold only for a power of two.
pub(super) fn online_trim(scale: f32) -> OnlineTrim {
    OnlineTrim {
        fold_scale: scale.is_normal() && scale.to_bits() & 0x007f_ffff == 0,
        wrong: ATTN_TRIM_WRONG.get(),
    }
}

pub(super) const ONLINE_STEPS: OnlineSteps = OnlineSteps {
    part: 7,
    combine: 10,
    init: 27,
    result: [30, 32],
};

/// One chain of [`attention_online`]: `g` query heads of one key/value head, one tile row of
/// positions each, against `blocks` in order, on one unit.
#[derive(Clone, Debug)]
pub struct OnlineChain {
    /// Each head's tile row of queries: its first row in the queries (a multiple of 32).
    pub q: Vec<usize>,
    /// The key/value head's first key and value: `[row, col]` of its position 0.
    pub k: [usize; 2],
    pub v: [usize; 2],
    /// The positions' first mask row (a multiple of 32) where the mask has a row a position.
    pub row: usize,
    /// Each block's first key, in the order the blocks are taken.
    pub blocks: Vec<usize>,
    /// The keys of each, where they are not [`OnlineHeads::dims`]'.
    pub lb: Option<usize>,
    /// Each head's first result row (a multiple of 32).
    pub o: Vec<usize>,
    /// A piece of a chain (its `blocks` a contiguous part of the chain's): its index among the
    /// pieces of [`attention_online`]'s `partials`, where its last block writes the running state
    /// (`O`, `L`, `M`) instead of `O / L`, for [`attention_online_merge`] to combine. `None`: a
    /// whole chain, its result written at `o`.
    pub partial: Option<usize>,
}

/// One merge of [`attention_online_merge`]: a chain's pieces' states (indices into `partials`, in
/// the chain's block order) combined in that order, `O / L` written at each head's `o`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnlineMerge {
    pub pieces: Vec<usize>,
    pub o: Vec<usize>,
    /// The piece whose place takes the state of them all instead, one of them, for a later merge
    /// ([`merges_in_turn`]).
    pub into: Option<usize>,
}

/// `chain`'s keys cut into `n` runs as even as whole tiles make them, each in as few blocks of one length as
/// `fits` allows: a run's blocks' first keys and their length. `None` where its blocks (`lb` keys each) are
/// not one stretch, or the runs would take no fewer of them.
pub(crate) fn even_blocks(
    chain: &OnlineChain,
    lb: usize,
    n: usize,
    fits: impl Fn(usize) -> bool,
) -> Option<Vec<(Vec<usize>, usize)>> {
    let first = *chain.blocks.first()?;
    let stretch = |(i, &block): (usize, &usize)| block == first + i * lb;
    if n == 0 || !chain.blocks.iter().enumerate().all(stretch) {
        return None;
    }
    let tiles = chain.blocks.len() * lb / 32;
    for blocks in 1..chain.blocks.len().div_ceil(n) {
        let (each, more) = (tiles / (n * blocks), tiles % (n * blocks));
        let sizes = [each, each + usize::from(more > 0)];
        if more % blocks != 0 || !sizes.iter().all(|&tiles| fits(32 * tiles)) {
            continue;
        }
        let mut next = first;
        let run = |i: usize| {
            let keys = 32 * (each + usize::from(i < more / blocks));
            let of = (0..blocks).map(|b| next + b * keys).collect();
            next += blocks * keys;
            (of, keys)
        };
        return Some((0..n).map(run).collect());
    }
    None
}

/// What one piece more costs a merge, and a turn of merges its op, in microseconds (a 27B's step and round,
/// `docs/guide/attention.md`).
const FOLD_US: usize = 28;
const TURN_US: usize = 10;

/// The runs that `n` pieces of one chain are merged in, turn after turn, the last time all at once (1):
/// those that take least, at most `most` units a chain.
fn runs_by_turn(n: usize, most: usize) -> Vec<usize> {
    let turn = |from: usize, runs: usize| (from.div_ceil(runs) - 1) * FOLD_US + TURN_US;
    // `best[k]`: what `k` pieces take to the end, and the runs they are merged in first.
    let mut best = vec![(0, 1); n + 1];
    for k in 2..=n {
        let first = (1..=k.div_ceil(2).min(most)).map(|runs| (turn(k, runs) + best[runs].0, runs));
        best[k] = first.min().expect("one run at least");
    }
    let (mut left, mut turns) = (n, Vec::new());
    while left > 1 {
        left = best[left].1;
        turns.push(left);
    }
    turns
}

/// `merges` as ops one after another, on `units`: where a chain has many pieces, runs of them are merged at
/// once, each on a unit of its own, then what those left, and so on. One unit folding a decode step's 30
/// pieces in turn took 804 us, longer than the pieces themselves.
pub(crate) fn merges_in_turn(merges: Vec<OnlineMerge>, units: usize) -> Vec<Vec<OnlineMerge>> {
    let most = (units / merges.len().max(1)).max(1);
    // A chain of fewer pieces joins the last turns.
    let plans: Vec<Vec<usize>> = (merges.iter())
        .map(|m| runs_by_turn(m.pieces.len(), most))
        .collect();
    let turns = plans.iter().map(Vec::len).max().unwrap_or(0);
    let mut out: Vec<Vec<OnlineMerge>> = vec![Vec::new(); turns];
    for (merge, plan) in merges.into_iter().zip(plans) {
        let late = turns - plan.len();
        let mut left = merge.pieces;
        for (turn, runs) in plan.into_iter().enumerate() {
            let cut = |run: usize| run * left.len() / runs;
            let of = |run: usize| left[cut(run)..cut(run + 1)].to_vec();
            let next: Vec<usize> = (0..runs).map(|run| left[cut(run)]).collect();
            out[late + turn].extend((0..runs).map(of).filter(|run| run.len() > 1).map(|run| {
                OnlineMerge {
                    o: merge.o.clone(),
                    into: (runs > 1).then_some(run[0]),
                    pieces: run,
                }
            }));
            left = next;
        }
    }
    out
}

/// Columns of [`attention_online`]'s `partials` a head's state takes: `O` (`dv`), then `L` and `M`
/// a tile each (a tile row of 32 positions a head and piece, at rows `(piece g + head) 32`).
pub fn online_partial_cols(dv: usize) -> usize {
    dv + 64
}

/// The negative control of the split's gate: each chain's last merge leaves its last piece out (**results
/// wrong**).
static MERGE_DROP_LAST: Switch = Switch::off();

#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_online_merge_drop_last(on: bool) {
    MERGE_DROP_LAST.set(on);
}

pub(crate) fn merge_drop_last() -> bool {
    MERGE_DROP_LAST.on()
}

/// Merges [`attention_online_merge`] has built in this process: a gate's proof the split ran.
static ONLINE_MERGES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[doc(hidden)]
pub fn online_merges() -> usize {
    ONLINE_MERGES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether [`attention_online`] takes `g` heads of `d`, blocks of `lb` keys and values of `dv` and
/// `kv`: whole tiles, the scores' runs as long as a head's result (they hold the combine's terms),
/// and the job and the plans of its two products inside the data arena.
pub fn online_fits([d, lb, dv]: [usize; 3], g: usize, kv: Elem) -> bool {
    let Some(route) = kv_route(kv) else {
        return false;
    };
    let tiles = [d / 32, lb / 32, dv / 32];
    [d, lb, dv].iter().all(|&x| x > 0 && x % 32 == 0)
        && lb >= dv
        && plan_slots(tiles, g, route.b_slot(), Softmax::Online { row_mask: true }).is_some()
        && crate::laid::product_fits([1, tiles[0], g * tiles[1]])
        && crate::laid::product_fits([1, tiles[1], g * tiles[2]])
}

/// The heads of an online attention: `d` wide, over blocks of `lb` keys, with values of `dv`; their
/// scores multiplied by `scale`.
#[derive(Copy, Clone, Debug)]
pub struct OnlineHeads {
    /// `[d, lb, dv]`.
    pub dims: [usize; 3],
    pub scale: f32,
    pub fidelity: Fidelity,
}

impl OnlineHeads {
    fn tiles(&self) -> [usize; 3] {
        self.dims.map(|x| x / 32)
    }

    /// They over the blocks of `chain`.
    fn of(&self, chain: &OnlineChain) -> Self {
        let [d, lb, dv] = self.dims;
        Self {
            dims: [d, chain.lb.unwrap_or(lb), dv],
            ..*self
        }
    }

    /// The kernels and the slots of a job of `g` of them, over keys and values in slots of `route`.
    fn job(&self, g: usize, route: SrcRoute, row_mask: bool) -> Result<(Arc<Vec<Step>>, Slots)> {
        let softmax = Softmax::Online { row_mask };
        let steps = kernels(JobOf {
            tiles: self.tiles(),
            heads: g,
            rows: 32,
            scale: self.scale.into(),
            how: (route, self.fidelity).into(),
            unpack_b: true,
            softmax,
        })?;
        let at = plan_slots(self.tiles(), g, route.b_slot(), softmax)
            .ok_or_else(|| shape_error("the job does not fit L1"))?;
        Ok((steps, at))
    }
}

/// Whether a tile row starts at row `x` of `n`.
fn tile_row(x: usize, n: usize) -> bool {
    x % 32 == 0 && x + 32 <= n
}

/// A flash-style attention's whole rows as one op (`Softmax::Online`): for each chain, its `g`
/// heads' tile rows against its blocks in order on one unit, each block a job that reads the
/// block's keys, values and mask once for all `g` heads and folds it into a running maximum, sum
/// and output kept in L1; the last writes `O / L`, each head's 32 rows of `dv` (F32) at its `o`.
/// The queries are read by a chain's first job and stay. `mask` is Bool, one row (every row's) or
/// a row a position from the chains' `row`; `k` and `v` F32 or BF16 (read as they lie).
pub fn attention_online(
    alloc: &mut DramAlloc,
    of: Operands<'_>,
    chains: &[OnlineChain],
    partials: Option<&DramTensor>,
    heads: &OnlineHeads,
    rows: usize,
    units: usize,
) -> Result<Work> {
    let Operands { q, k, v, mask } = of;
    q.expect("an online attention's queries", Elem::F32)?;
    v.expect("an online attention's values", k.elem)?;
    mask.expect("an online attention's mask", Elem::Bool)?;
    let route = kv_route(k.elem)
        .ok_or_else(|| shape_error(format!("keys and values of {:?}: F32 or BF16", k.elem)))?;
    let b_format = kv_format(route).map_err(shape_error)?;
    check_chains(of, chains, partials, heads, rows)?;
    let g = chains[0].q.len();
    let out = DramTensor::alloc(alloc, rows, heads.dims[2])?;
    // Each chain's jobs in order on one unit.
    let lists = chains
        .iter()
        .map(|c| {
            let heads = &heads.of(c);
            let (steps, at) = heads.job(g, route, mask.rows > 1)?;
            let jobs = ChainJobs {
                of,
                out: &out,
                partials,
                heads,
                b_format,
                steps: &steps,
                at,
            };
            (0..c.blocks.len()).map(|b| jobs.block(c, b)).collect()
        })
        .collect::<Result<Vec<Vec<Job>>>>()?;
    Ok(Work {
        desc: match partials {
            Some(p) => crate::graph::OpDesc::new("attention_online", [q, k, v, mask], [&out, p]),
            None => crate::graph::OpDesc::new("attention_online", [q, k, v, mask], [&out]),
        },
        jobs: in_rounds(lists, units),
        out,
    })
}

/// Whether [`attention_online`] can run `chains`: each inside its operands and its result, and no two
/// writing one row.
fn check_chains(
    Operands { q, k, v, mask }: Operands<'_>,
    chains: &[OnlineChain],
    partials: Option<&DramTensor>,
    heads: &OnlineHeads,
    rows: usize,
) -> Result<()> {
    let [d, lb, dv] = heads.dims;
    let g = chains.first().map_or(0, |c| c.q.len());
    if g == 0 || !online_fits([d, lb, dv], g, k.elem) || q.cols != d {
        return Err(shape_error(format!(
            "{} chains of {g} heads of {d} over blocks of {lb} keys, values of {dv}",
            chains.len()
        )));
    }
    for c in chains {
        let [_, lb, _] = heads.of(c).dims;
        let bad = c.q.len() != g
            || c.lb.is_some_and(|lb| !online_fits([d, lb, dv], g, k.elem))
            || c.o.len() != g
            || c.blocks.is_empty()
            || c.q.iter().any(|&r| !tile_row(r, q.rows))
            || c.o.iter().any(|&r| !tile_row(r, rows))
            || (mask.rows > 1 && !tile_row(c.row, mask.rows))
            || c.partial.is_some_and(|pi| {
                partials.is_none_or(|p| {
                    p.elem != Elem::F32
                        || p.cols != online_partial_cols(dv)
                        || (pi + 1) * g * 32 > p.rows
                })
            })
            || c.blocks.iter().any(|&c0| {
                c0 % 32 != 0
                    || c0 + lb > mask.cols
                    || c.k[0] + c0 + lb > k.rows
                    || c.v[0] + c0 + lb > v.rows
                    || c.k[1] + d > k.cols
                    || c.v[1] + dv > v.cols
            });
        if bad {
            return Err(shape_error(format!("chain {c:?}")));
        }
    }
    let mut written: Vec<usize> = chains
        .iter()
        .filter(|c| c.partial.is_none())
        .flat_map(|c| c.o.iter().copied())
        .collect();
    written.sort_unstable();
    if written.windows(2).any(|w| w[0] == w[1]) {
        return Err(shape_error("two chains' rows written to one row"));
    }
    Ok(())
}

/// What the jobs of an online attention's chains are made from.
struct ChainJobs<'a> {
    of: Operands<'a>,
    out: &'a DramTensor,
    partials: Option<&'a DramTensor>,
    heads: &'a OnlineHeads,
    b_format: GatherWord,
    steps: &'a [Step],
    at: Slots,
}

impl ChainJobs<'_> {
    /// The job of block `b` of `chain`.
    fn block(&self, chain: &OnlineChain, b: usize) -> Result<Job> {
        let mut writes = Vec::new();
        if b + 1 == chain.blocks.len() {
            if let (Some(piece), Some(p)) = (chain.partial, self.partials) {
                let (s, dvt) = (chain.blocks.len() % 2, self.heads.tiles()[2]);
                writes = write_state(&self.at, s, (piece, chain.q.len(), dvt), p)?;
            }
            if chain.partial.is_none() {
                writes.extend(write_results(&self.at, self.out, &chain.o)?);
            }
        }
        let mut job = Job::new();
        let (gather, kernels) = (self.gather(chain, b)?, self.kernels(chain, b));
        push_block(
            &mut job,
            LISTS,
            gather,
            kernels.into_iter().cloned(),
            writes,
        );
        share_semaphore_init(&mut job);
        Ok(job)
    }

    /// The block's mask, keys and values, after the chain's queries on its first.
    fn gather(&self, chain: &OnlineChain, b: usize) -> Result<Vec<Entry>> {
        let (Operands { q, k, v, mask }, at) = (self.of, &self.at);
        let ([d, lb, dv], tiles) = (self.heads.dims, self.heads.tiles());
        let c0 = chain.blocks[b];
        let mut gather = Vec::with_capacity(16 + 3 * chain.q.len());
        if b == 0 {
            for (i, &r) in chain.q.iter().enumerate() {
                let (to, what) = (slot(at.q, i * tiles[0]), "a head's tile row of queries");
                gather.extend(read_tiles(q, [r, 0], [32, d], to, what)?);
            }
        }
        gather.extend(if mask.rows > 1 {
            let from = [chain.row, c0];
            read_tiles(mask, from, [32, lb], at.mask, "a block's mask")?
        } else {
            read_tiles(mask, [0, c0], [1, lb], at.mask, "a block's mask row")?
        });
        let (from_k, from_v) = ([chain.k[0] + c0, chain.k[1]], [chain.v[0] + c0, chain.v[1]]);
        let rk = block_ref(k, from_k, [lb, d], "a block's keys")?;
        let rv = block_ref(v, from_v, [lb, dv], "a block's values")?;
        let (rq, block) = (q.tensor_ref().encode(), [rk.encode(), rv.encode()]);
        let records = gathers_of_a_block(at, tiles, self.b_format, rq, block);
        gather.extend(records.into_iter().flatten());
        Ok(gather)
    }

    /// The state started on the first block; each block's part, then the combine of its parity; after the
    /// last, the result from the parity it left.
    fn kernels(&self, chain: &OnlineChain, b: usize) -> Vec<&Step> {
        let OnlineSteps {
            part,
            combine,
            init,
            result,
        } = ONLINE_STEPS;
        let (steps, nb, p) = (self.steps, chain.blocks.len(), b % 2);
        let folded = online_trim(self.heads.scale).fold_scale;
        let mut chosen: Vec<&Step> = Vec::new();
        if b == 0 {
            chosen.extend(&steps[init..init + 3]);
            if folded {
                // The queries scaled once, before the chain's first products.
                chosen.push(&steps[1]);
            }
        }
        // Folded, the part has no scale step.
        let of_the_part = steps[..part].iter().enumerate();
        chosen.extend(
            of_the_part
                .filter(|&(i, _)| !(folded && i == 1))
                .map(|(_, s)| s),
        );
        chosen.extend(&steps[part + p * combine..part + (p + 1) * combine]);
        if b + 1 == nb && chain.partial.is_none() {
            let r = result[nb % 2];
            chosen.extend(&steps[r..r + 2]);
        }
        chosen
    }
}

/// The pieces of split chains ([`OnlineChain::partial`]) combined, each [`OnlineMerge`] on one unit:
/// the first piece's state (`O`, `L`, `M`) read as the running state, each next piece's as a
/// block's (`o_b`, `l_b`, `m_b`) and folded in by [`attention_online`]'s own combine steps, in the
/// chain's block order; the last writes `O / L` at each head's `o` in `out`, in place (the rows
/// [`attention_online`] left to the pieces), or the state over one of the pieces ([`OnlineMerge::into`]:
/// every merge of `merges` or none). The same steps as a whole chain's, in another
/// association: [`Softmax::Online`]'s performance contract (ADR 0008), each block's weight through
/// at most as many exponentials and roundings as along the whole chain.
pub fn attention_online_merge(
    partials: &DramTensor,
    out: &DramTensor,
    merges: &[OnlineMerge],
    g: usize,
    kv: Elem,
    heads: &OnlineHeads,
    units: usize,
) -> Result<(Vec<Job>, crate::graph::OpDesc)> {
    partials.expect("an online attention's pieces", Elem::F32)?;
    out.expect("an online attention's result", Elem::F32)?;
    let route = kv_route(kv).ok_or_else(|| shape_error(format!("keys and values of {kv:?}")))?;
    let [d, lb, dv] = heads.dims;
    if g == 0
        || !online_fits([d, lb, dv], g, kv)
        || partials.cols != online_partial_cols(dv)
        || out.cols != dv
        || merges.iter().any(|m| {
            m.pieces.len() < 2
                || m.o.len() != g
                || m.o.iter().any(|&r| !tile_row(r, out.rows))
                || m.pieces.iter().any(|&p| (p + 1) * g * 32 > partials.rows)
                || m.into.is_some_and(|p| !m.pieces.contains(&p))
                || m.into.is_some() != merges[0].into.is_some()
        })
    {
        return Err(shape_error(format!(
            "{} merges of {g} heads into [{}, {}] from [{}, {}]",
            merges.len(),
            out.rows,
            out.cols,
            partials.rows,
            partials.cols
        )));
    }
    let dvt = dv / 32;
    let (steps, at) = heads.job(g, route, true)?;
    let OnlineSteps {
        part,
        combine,
        result,
        ..
    } = ONLINE_STEPS;
    let state = |piece: usize, to: [u32; 3]| -> Result<Vec<Entry>> {
        let mut entries = Vec::with_capacity(9 * g);
        for (to, row, cols) in state_of_a_piece(to, piece, g, dvt) {
            entries.extend(read_tiles(partials, row, cols, to, "a piece's state")?);
        }
        Ok(entries)
    };
    let mut lists = Vec::with_capacity(merges.len());
    for merge in merges {
        let pieces: &[usize] = if merge_drop_last() && merge.into.is_none() {
            &merge.pieces[..merge.pieces.len() - 1]
        } else {
            &merge.pieces
        };
        let folds = pieces.len() - 1;
        let mut jobs = Vec::with_capacity(folds.max(1));
        for j in 1..=folds.max(1) {
            let mut gather = Vec::new();
            if j == 1 {
                gather.extend(state(pieces[0], [at.os[0], at.ls[0], at.mm[0]])?);
            }
            if j <= folds {
                gather.extend(state(pieces[j], [at.o, at.sum, at.max])?);
            }
            let mut chosen: Vec<&Step> = Vec::new();
            if j <= folds {
                let p = (j - 1) % 2;
                chosen.extend(&steps[part + p * combine..part + (p + 1) * combine]);
            }
            let mut writes = Vec::new();
            if j == folds.max(1) {
                let s = folds % 2;
                match merge.into {
                    Some(piece) => {
                        writes = write_state(&at, s, (piece, g, dvt), partials)?;
                    }
                    None => {
                        chosen.extend(&steps[result[s]..result[s] + 2]);
                        writes = write_results(&at, out, &merge.o)?;
                    }
                }
            }
            let mut job = Job::new();
            let kernels = chosen.into_iter().cloned();
            push_block(&mut job, MERGE_LISTS, gather, kernels, writes);
            share_semaphore_init(&mut job);
            jobs.push(job);
        }
        lists.push(jobs);
    }
    ONLINE_MERGES.fetch_add(merges.len(), std::sync::atomic::Ordering::Relaxed);
    let desc = match merges.iter().any(|m| m.into.is_some()) {
        true => crate::graph::OpDesc::new("attention_online merge", [partials], [partials]),
        false => crate::graph::OpDesc::new("attention_online merge", [partials, out], [out]),
    };
    Ok((in_rounds(lists, units), desc))
}

const LISTS: ListNames = ListNames {
    reads: "online attention gather",
    writes: "online attention scatter",
};
const MERGE_LISTS: ListNames = ListNames {
    reads: "online attention merge gather",
    writes: "online attention merge scatter",
};

/// Where the running state of piece `piece` of a chain of `g` heads lies in the pieces' tensor, head by
/// head: `O` (`dvt` tiles) at the slots `o`, `L` and `M` (a tile each) at `l` and `m`, each with its
/// place and its extent there ([`online_partial_cols`]).
fn state_of_a_piece(
    [o, l, m]: [u32; 3],
    piece: usize,
    g: usize,
    dvt: usize,
) -> impl Iterator<Item = (u32, [usize; 2], [usize; 2])> {
    (0..g).flat_map(move |i| {
        let row = (piece * g + i) * 32;
        [
            (slot(o, i * dvt), 0, dvt),
            (slot(l, i), dvt, 1),
            (slot(m, i), dvt + 1, 1),
        ]
        .map(|(at, col, tiles)| (at, [row, col * 32], [32, tiles * 32]))
    })
}

/// The running state of parity `s`, each of `g` heads' `O` (`dvt` tiles), `L` and `M` (a tile each), written
/// over piece `piece` of `to`.
fn write_state(
    at: &Slots,
    s: usize,
    (piece, g, dvt): (usize, usize, usize),
    to: &DramTensor,
) -> Result<Vec<Entry>> {
    let state = [at.os[s], at.ls[s], at.mm[s]];
    let mut writes = Vec::with_capacity(9 * g);
    for (from, row, cols) in state_of_a_piece(state, piece, g, dvt) {
        writes.extend(write_tiles(to, row, cols, from, "a piece's state")?);
    }
    Ok(writes)
}

/// Each head's `O / L`, which the last kernel leaves in the scores' slots, written at its rows of `out`.
fn write_results(at: &Slots, out: &DramTensor, rows: &[usize]) -> Result<Vec<Entry>> {
    let dvt = out.cols / 32;
    let mut writes = Vec::with_capacity(3 * rows.len());
    for (i, &row) in rows.iter().enumerate() {
        let (from, what) = (slot(at.s, i * dvt), "a head's tile row out");
        writes.extend(write_tiles(out, [row, 0], [32, out.cols], from, what)?);
    }
    Ok(writes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every piece is folded once, in its chain's order, whatever the pieces and the units, runs of them into
    /// their first piece, turn after turn, and the last into the result.
    #[test]
    fn many_pieces_are_merged_in_runs_and_then_the_runs() {
        let chain = |c: usize, n: usize| OnlineMerge {
            pieces: (c * 40..c * 40 + n).collect(),
            o: vec![c],
            into: None,
        };
        for (pieces, units) in [
            ([30; 4], 120),
            ([7; 4], 120),
            ([30; 4], 16),
            ([30; 4], 4),
            ([2; 4], 120),
            ([30, 5, 2, 29], 120),
        ] {
            let merges: Vec<_> = (0..4).map(|c| chain(c, pieces[c])).collect();
            let turns = merges_in_turn(merges.clone(), units);
            // What each piece's place holds: the pieces folded into it, in order.
            let mut held: std::collections::HashMap<usize, Vec<usize>> = merges
                .iter()
                .flat_map(|m| m.pieces.iter().map(|&p| (p, vec![p])))
                .collect();
            let mut results = Vec::new();
            let mut us = 0;
            for turn in &turns {
                assert!(turn.len() <= units.max(4), "{pieces:?} on {units} units");
                assert!(turn
                    .iter()
                    .all(|m| m.into.is_some() == turn[0].into.is_some()));
                us += TURN_US + FOLD_US * turn.iter().map(|m| m.pieces.len() - 1).max().unwrap();
                for m in turn {
                    let all: Vec<usize> = m.pieces.iter().flat_map(|p| held[p].clone()).collect();
                    match m.into {
                        Some(into) => {
                            assert_eq!(into, m.pieces[0]);
                            held.insert(into, all);
                        }
                        None => results.push((m.o.clone(), all)),
                    }
                }
            }
            results.sort();
            let want: Vec<_> = merges
                .iter()
                .map(|m| (m.o.clone(), m.pieces.clone()))
                .collect();
            assert_eq!(results, want, "{pieces:?} on {units} units");
            let at_once = TURN_US + FOLD_US * (pieces.iter().max().unwrap() - 1);
            assert!(
                us <= at_once,
                "{pieces:?} on {units} units: {us} of {at_once} us"
            );
            if (pieces, units) == ([30; 4], 120) {
                assert_eq!(us, 190);
            }
        }
    }

    /// What [`online_fits`] takes, a job's kernels are made of, whatever the heads and the keys' format. Its slots
    /// are not the only bound: the products plan their operands in FP32 slots, and packed keys fit beyond that.
    #[test]
    fn what_fits_has_kernels() {
        use tensix_isa::format::TileFormat;
        let mut planned_out = 0;
        for format in [TileFormat::BFP4, TileFormat::BFP8, TileFormat::BF16] {
            let kv = match format {
                TileFormat::BF16 => Elem::BF16,
                packed => Elem::Packed(packed),
            };
            let route = kv_route(kv).unwrap();
            for (g, nt) in (1..=4).flat_map(|g| (8..48).map(move |nt| (g, nt))) {
                let heads = OnlineHeads {
                    dims: [256, 32 * nt, 256],
                    scale: 1.0,
                    fidelity: Fidelity::HiFi2,
                };
                let made = heads.job(g, route, true).is_ok();
                assert_eq!(
                    online_fits(heads.dims, g, kv),
                    made,
                    "{kv:?}, {g} heads, {nt} tiles"
                );
                let softmax = Softmax::Online { row_mask: true };
                let slots = plan_slots(heads.tiles(), g, route.b_slot(), softmax);
                planned_out += usize::from(slots.is_some() && !made);
            }
        }
        assert!(planned_out > 0, "the products' plans bound nothing");
    }

    /// A chain's keys cut into runs as even as tiles make them, each its own block; not where its blocks
    /// leave keys out, nor where a run does not fit.
    #[test]
    fn a_chain_is_cut_into_even_blocks() {
        let chain = |blocks: Vec<usize>| OnlineChain {
            q: vec![0],
            k: [0, 0],
            v: [0, 0],
            row: 0,
            blocks,
            lb: None,
            o: vec![0],
            partial: None,
        };
        let whole = chain((0..128).map(|b| 256 * b).collect());
        for (most, blocks) in [(35, 1), (34, 2), (18, 2), (17, 4), (9, 4)] {
            let fits = |keys: usize| keys <= 32 * most;
            let runs = even_blocks(&whole, 256, 30, fits).unwrap();
            assert_eq!(runs.len(), 30);
            let mut next = 0;
            for (of, keys) in runs {
                assert!(
                    of.len() == blocks && fits(keys),
                    "{blocks} blocks of {keys}"
                );
                for first in of {
                    assert_eq!(first, next);
                    next += keys;
                }
            }
            assert_eq!(next, 32768);
        }
        assert!(even_blocks(&whole, 256, 30, |keys| keys <= 256).is_none());
        assert!(even_blocks(&chain(vec![0, 512]), 256, 2, |_| true).is_none());
    }
}
