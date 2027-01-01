//! Blocked products: the blocks that fit, the candidates to time, and the plan taken.

use super::block_model::{
    block_stream_model, blocked_paths_model, chunk_plan, BlockStreamShape, BLOCK_FIT_TRIES,
    BLOCK_SIDE_MAX,
};
use super::measured::{BlockChoice, BlockQuestion};
use super::reads::{BlockStream, Reuse};
use crate::matmul::{self, Fidelity, SrcRoute};
use crate::memo::MemoCache;
use crate::tensor::error::Result;
use crate::tensor::work::blocks;

/// The question of a `[mt, kt, nt]`-tile product whose other paths are `[mc, kc, nc]` chunks
/// on `units` units, in the current arena.
pub(super) fn block_question(
    [mt, kt, nt]: [usize; 3],
    [mc, kc, nc]: [usize; 3],
    transposed: [bool; 2],
    units: usize,
    route: SrcRoute,
    fidelity: Fidelity,
) -> BlockQuestion {
    let [bmc, bnc] = blocks([mt, nt], [mc, nc], units);
    BlockQuestion {
        tiles: [mt, kt, nt],
        transposed,
        units,
        route,
        fidelity,
        other_bits: blocked_paths_model([mt, kt, nt], [bmc, kc, bnc], units).to_bits(),
    }
}

/// Whether `q`'s product can run as `block` here: inside the product, its chunks a job even, its
/// layout and programs fitting the current arena ([`measured_fits`]). A sweep's filter.
pub fn block_stream_fits(q: &BlockQuestion, block: [usize; 3]) -> bool {
    let ([mt, kt, nt], [mb, kq, nb]) = (q.tiles, block);
    (1..=mt).contains(&mb)
        && (1..=nt).contains(&nb)
        && (1..=kt).contains(&kq)
        && mb.max(nb) <= 63
        && kt.div_ceil(kq) % 2 == 0
        && measured_fits(q, block)
}

/// Whether `q`'s product fits `block` in the current arena, its layout and programs as
/// [`block_stream_plan`] checks them.
pub(super) fn measured_fits(q: &BlockQuestion, block: [usize; 3]) -> bool {
    let arena = crate::l1::arena();
    matmul::block_stream_bytes(block, q.route.slots()) + 256 <= arena.len()
        && crate::l1::unnoted(|| {
            matmul::block_stream_layout(block, q.route.slots())
                .is_ok_and(|layout| block_stream_programs_fit(&layout, q.route, q.fidelity))
        })
}

/// The question [`matmul_dram`](super::matmul_dram) asks of `op(A) @ op(B)`, `[m, k, n]`, `transposed`
/// saying which operands are, on `units` units, where it may run as 2-D blocks: `None` for one
/// tile row or one `K` tile.
pub fn product_question(
    [m, k, n]: [usize; 3],
    transposed: [bool; 2],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    pipeline: bool,
) -> Result<Option<BlockQuestion>> {
    let tiles = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    if tiles[0] < 2 || tiles[1] < 2 {
        return Ok(None);
    }
    let (_, _, chunks) = chunk_plan([m, k, n], route, fidelity, units, pipeline, None)?;
    Ok(Some(block_question(
        tiles, chunks, transposed, units, route, fidelity,
    )))
}

/// The blocks [`BlockStream::Measured`] times first, `[mb, kq, nb]` and whether `A` is pulled:
/// re-swept for the subblocked kernel (`docs/guide/matmul.md`;
/// `silicon_probe_block_sweep`, card 0, 2026-10-30, `1793346207`-`1793351145`) over the four F4b
/// shapes with an FP32, BF16 and BFP8 `B` and three model shapes (the MOSS-Image DiT's qkv and
/// down projections at 1,024 tokens, Qwen3.5's gate at 512) with an FP32 and BF16 `B`: the fewest
/// blocks that, with `Auto`'s own, come within 4% of each sweep's best (greedy, every case 96% or
/// more); the list before reached 79-92% at four of the 18. Two kept from it: the packed formats'
/// `[6, 4, 12]` (BFP4 and BFP2 were not re-swept) and a 512-row prefill's `[4, 4, 18]`. The
/// analytical models rank none of these near their top, and the peaks are narrow.
pub const MEASURED_BLOCKS: [([usize; 3], bool); 16] = [
    // Deep `K` chunks at large blocks, beside both FP32 sets (review K1, 2026-11-26): a climb
    // from `[8,3,9]` cannot reach them (`[8,5,9]` and deeper do not fit). `[2048,8192]@[8192,2048]`
    // LoFi takes `[8,8,6]`, -9-11%; the 1.7B's 1,024-row `gate|up` too (performance-log.md).
    ([8, 8, 6], true),
    ([6, 8, 8], true),
    ([7, 8, 7], true),
    ([8, 8, 5], true),
    ([8, 4, 6], true),
    ([8, 2, 9], true),
    ([7, 4, 4], true),
    ([4, 8, 5], true),
    ([4, 4, 10], true),
    ([4, 4, 8], true),
    ([7, 4, 9], true),
    ([5, 8, 8], true),
    ([5, 3, 16], true),
    ([8, 1, 10], true),
    ([6, 4, 12], true),
    // A 512-row prefill's: few block rows over many units.
    ([4, 4, 18], false),
];

/// Products of at most this many tile rows also time [`SHORT_MEASURED_BLOCKS`]: a short prefill
/// chunk's (64-256 rows).
pub const SHORT_ROWS: usize = 8;

/// The blocks [`BlockStream::Measured`] times first for a product of at most [`SHORT_ROWS`] tile
/// rows, after [`MEASURED_BLOCKS`] (H14, `docs/learnings/dataflow-compiler.md` §13): swept with a
/// BF16 `B` (`silicon_probe_block_sweep`, card 1, 2026-10-31, `1793473918`, `1793474596`,
/// `1793475537`, `1793475578`, `1793475681`) over the SmolLM2-1.7B's four products at 64, 128 and
/// 256 rows and Qwen3.5-4B's `gate|up` and `down` at 64 and 128: the fewest blocks that, with
/// `Auto`'s own, come within 4% of each sweep's best (greedy; every case within 1.4%). Every block
/// of [`MEASURED_BLOCKS`] is four rows or more, so at 64 rows none fitted and only
/// `Auto`'s block and a climb from it were timed: the climb stops at `K` chunks of 4-5 where these
/// stream 8-16, and a 1.7B layer's four 64-row products ran 835 us against these blocks' 691.
/// Re-swept at the performance contract (BF16 `A`, BFP8 `B`, HiFi2; every block a climb can reach,
/// `silicon_probe_performance_contract::prefill_map`, card 0, 2026-11-17, `1794928260`-`1794938195`):
/// the 1.7B's eight products at 128 and 256 rows chose within 2% of their sweep's best but the
/// 256-row `gate|up`, `[8,4,8]` at 276 us against `[4,8,9]` pulled at 252.6; `[4,4,9]` pulled is
/// listed, and a climb from it stops at `K` chunks of 5 and 6, which gain nothing.
pub const SHORT_MEASURED_BLOCKS: [([usize; 3], bool); 12] = [
    ([2, 8, 9], false),
    ([2, 16, 3], false),
    ([1, 16, 2], false),
    ([2, 8, 4], false),
    ([2, 8, 3], false),
    ([2, 8, 2], false),
    ([2, 16, 5], false),
    ([2, 16, 2], false),
    ([4, 8, 4], false),
    ([4, 4, 10], false),
    ([4, 4, 9], true),
    ([4, 8, 9], true),
];

/// The sides and `K` chunks a measured climb steps between ([`block_stream_neighbours`]).
const MEASURE_SIDES: [usize; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 24];
const MEASURE_KQS: [usize; 9] = [1, 2, 3, 4, 5, 6, 8, 12, 16];

/// `c` with `A` pulled as `pull` says, or not.
pub(in crate::tensor) fn choice(
    block: [usize; 3],
    pulled: bool,
    pull: Option<Reuse>,
) -> Option<BlockChoice> {
    match (pulled, pull) {
        (false, _) => Some(BlockChoice {
            block,
            reuse: Reuse::Off,
        }),
        (true, Some(reuse)) => Some(BlockChoice { block, reuse }),
        (true, None) => None,
    }
}

/// How a measured product's units may share their reads: what its candidates are made with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sharing {
    /// How a pulled candidate's `A` is pulled; `None`: none is.
    pub pull: Option<Reuse>,
    /// The columns and whole rows of the grid the units make
    /// ([`crate::tile_op::distribute::grid_of`]), whose blocks ([`grid_blocks`]) are timed with `B`
    /// multicast; `None`: nothing is.
    pub grid: Option<[usize; 2]>,
}

/// `B` read once a grid column and multicast down it, each unit reading its own `A`.
const B_DOWN: Reuse = Reuse::Multicast { a: false, b: true };

/// The `K` chunks of a [`grid_blocks`] candidate, at most: the longer pays fewer reloads of its few rows.
const GRID_KQS: [usize; 2] = [16, 8];

/// The widths of a `K` chunk's [`grid_blocks`], the widest that fit.
const GRID_WIDTHS: usize = 2;

/// The width of a block of `nt` columns that a grid row of `width` units takes in `rounds` blocks a unit.
fn grid_width(nt: usize, width: usize, rounds: usize) -> usize {
    nt.div_ceil(width * rounds)
}

/// The blocks of `q`'s product that fill a grid of units ([`Sharing::grid`]): block rows as many as grid
/// rows and columns a whole number of rounds of its width, so that with `B` multicast ([`B_DOWN`])
/// every unit runs. A block of a few rows reads much of `B` for each, which is why
/// [`MEASURED_BLOCKS`] are 4-8 rows high and a chunk of 8 tile rows then has work for half the units:
/// a 27B's 256-row `down` (`[8, 544, 160]` tiles, BF16 x BFP4) took 990 us on 46 of 116 and 394 as
/// `[1, 16, 14]` on 96, its `B` read once.
fn grid_blocks(q: &BlockQuestion, [width, height]: [usize; 2]) -> Vec<BlockChoice> {
    let [mt, kt, nt] = q.tiles;
    if width < 2 || height < 2 {
        return Vec::new();
    }
    let mb = mt.div_ceil(height);
    let mut out = Vec::new();
    for kq in GRID_KQS.into_iter().filter_map(|kq| even_chunks(kt, kq)) {
        let mut widths: Vec<usize> = (1..=nt.div_ceil(width))
            .map(|rounds| grid_width(nt, width, rounds))
            .collect();
        widths.dedup();
        let fit = widths
            .into_iter()
            .map(|nb| BlockChoice {
                block: [mb, kq, nb],
                reuse: B_DOWN,
            })
            .filter(|c| block_stream_fits(q, c.block) && !out.contains(c))
            .take(GRID_WIDTHS);
        out.extend(fit.collect::<Vec<_>>());
    }
    out
}

/// What [`BlockStream::Measured`] times first for `q`: [`BlockStream::Auto`]'s block, unpulled
/// and pulled, then [`MEASURED_BLOCKS`] (and [`SHORT_MEASURED_BLOCKS`] for a short chunk's),
/// each `kq` the longest at most its own whose chunks a job are even here, those that fit
/// ([`block_stream_fits`]), then those that fill the grid ([`grid_blocks`]). A pulled one runs with
/// `share.pull` (`None`: the session shares nothing, and none is pulled). Empty where `Auto` blocks
/// nothing: the other paths run, measured or not.
pub fn block_stream_candidates(q: &BlockQuestion, share: Sharing) -> Vec<BlockChoice> {
    let Some((first, _)) = block_stream_plan(
        BlockStream::Auto,
        q.tiles,
        q.units,
        q.other_us(),
        q.route,
        q.fidelity,
    ) else {
        return Vec::new();
    };
    let kt = q.tiles[1];
    let short: &[([usize; 3], bool)] = if q.tiles[0] <= SHORT_ROWS {
        &SHORT_MEASURED_BLOCKS
    } else {
        &[]
    };
    let listed = MEASURED_BLOCKS
        .iter()
        .chain(short)
        .filter_map(|&([mb, kq, nb], pulled)| {
            even_chunks(kt, kq)
                .filter(|&k| k <= kq)
                .map(|k| ([mb, k, nb], pulled))
        });
    let mut out: Vec<BlockChoice> = Vec::new();
    for (block, pulled) in [(first.tiles, false), (first.tiles, true)]
        .into_iter()
        .chain(listed)
    {
        if let Some(c) = choice(block, pulled, share.pull) {
            if !out.contains(&c) && block_stream_fits(q, block) {
                out.push(c);
            }
        }
    }
    out.extend(
        share
            .grid
            .map_or_else(Vec::new, |grid| grid_blocks(q, grid)),
    );
    out
}

/// The blocks one step from `c`, which fills the grid `[width, _]` with `B` multicast, that do too and
/// fit `q`: a round of the width more or fewer, the next `K` chunk below and above, and `c` with `A`
/// multicast along the grid's rows or not.
fn grid_neighbours(q: &BlockQuestion, c: BlockChoice, [width, _]: [usize; 2]) -> Vec<BlockChoice> {
    let ([mb, kq, nb], nt) = (c.block, q.tiles[2]);
    let rounds = nt.div_ceil(width * nb);
    let a = matches!(c.reuse, Reuse::Multicast { a: true, .. });
    let other = BlockChoice {
        reuse: Reuse::Multicast { a: !a, b: true },
        ..c
    };
    let kqs = [
        MEASURE_KQS.iter().rev().find(|&&k| k < kq),
        MEASURE_KQS.iter().find(|&&k| k > kq),
    ];
    let widths = [rounds.checked_sub(1).filter(|&r| r > 0), Some(rounds + 1)];
    let stepped = (kqs.into_iter().flatten().map(|&k| [mb, k, nb]))
        .chain((widths.into_iter().flatten()).map(|r| [mb, kq, grid_width(nt, width, r)]))
        .map(|block| BlockChoice { block, ..c });
    std::iter::once(other)
        .chain(stepped)
        .filter(|n| *n != c && block_stream_fits(q, n.block))
        .collect()
}

/// The blocks one step from `c` that fit `q`: the next side or chunk below and above each of
/// `mb`, `kq` and `nb` ([`MEASURE_SIDES`], [`MEASURE_KQS`]), and `c` with `A` pulled or not. Of a block
/// with an operand multicast, those that fill the grid too ([`grid_blocks`]).
pub fn block_stream_neighbours(
    q: &BlockQuestion,
    c: BlockChoice,
    share: Sharing,
) -> Vec<BlockChoice> {
    if let (Reuse::Multicast { .. }, Some(grid)) = (c.reuse, share.grid) {
        return grid_neighbours(q, c, grid);
    }
    let steps = |v: usize, grid: &[usize]| {
        [
            grid.iter().rev().find(|&&g| g < v).copied(),
            grid.iter().find(|&&g| g > v).copied(),
        ]
    };
    let [mb, kq, nb] = c.block;
    let pulled = c.reuse != Reuse::Off;
    let mut blocks: Vec<([usize; 3], bool)> = vec![(c.block, !pulled)];
    for m in steps(mb, &MEASURE_SIDES).into_iter().flatten() {
        blocks.push(([m, kq, nb], pulled));
    }
    for k in steps(kq, &MEASURE_KQS).into_iter().flatten() {
        blocks.push(([mb, k, nb], pulled));
    }
    for n in steps(nb, &MEASURE_SIDES).into_iter().flatten() {
        blocks.push(([mb, kq, n], pulled));
    }
    blocks
        .into_iter()
        .filter_map(|(block, pulled)| choice(block, pulled, share.pull))
        .filter(|n| block_stream_fits(q, n.block))
        .collect()
}

/// Every block of `[mt, kt, nt]` tiles on `units` units that fits the arena with `route`'s
/// slots, by [`block_stream_model`]'s time, then its bytes; sides up to [`BLOCK_SIDE_MAX`].
pub(super) fn model_shapes(
    [mt, kt, nt]: [usize; 3],
    units: usize,
    route: SrcRoute,
) -> Vec<BlockStreamShape> {
    let arena = crate::l1::arena();
    let fits_arena = |tiles: [usize; 3]| {
        // Two semaphores pairs' worth of slack past the slots.
        matmul::block_stream_bytes(tiles, route.slots()) + 256 <= arena.len()
    };
    let mut kqs: Vec<usize> = (1..=kt).filter(|&kq| kt.div_ceil(kq) % 2 == 0).collect();
    // Of the `kq`s with the same chunks a job, the shortest: the same work and reloads
    // in fewer slots.
    kqs.dedup_by_key(|kq| kt.div_ceil(*kq));
    let mut all = Vec::new();
    for mb in 1..=mt.min(BLOCK_SIDE_MAX) {
        for nb in 1..=nt.min(BLOCK_SIDE_MAX) {
            for &kq in &kqs {
                if fits_arena([mb, kq, nb]) {
                    all.extend(block_stream_model([mt, kt, nt], [mb, kq, nb], units));
                }
            }
        }
    }
    all.sort_by(|a, b| a.us.total_cmp(&b.us).then(a.bytes.total_cmp(&b.bytes)));
    all
}

/// The largest `kq <= limit` whose chunks a job are even, or the smallest above it.
fn even_chunks(kt: usize, limit: usize) -> Option<usize> {
    let even = |kq: usize| kt.div_ceil(kq) % 2 == 0;
    (1..=limit.min(kt))
        .rev()
        .find(|&kq| even(kq))
        .or_else(|| (limit + 1..=kt).find(|&kq| even(kq)))
}

/// Whether a block's first and continuing chunks' programs, as they run
/// ([`matmul::block_stream_programs`]), fit a role's program slot and half the program cache, as
/// [`k_block_size`](super::k_blocks::k_block_size) asks of a K block's.
fn block_stream_programs_fit(
    layout: &matmul::BlockStreamLayout,
    route: SrcRoute,
    fidelity: Fidelity,
) -> bool {
    let dst = matmul::dst_row_plan(layout.tiles[2]);
    // Either `B` order (`BlockStreamLayout::b_by_column`): by column adds a word a subblock.
    let orders = [false, true].map(|b_by_column| matmul::BlockStreamLayout {
        b_by_column,
        ..layout.clone()
    });
    (0..2).all(|c| {
        orders.iter().all(|layout| {
            let (programs, _) = matmul::block_stream_programs(
                layout,
                c,
                layout.tiles,
                matmul::Arithmetic { route, fidelity },
                matmul::KernelForm::PLAIN,
                dst.as_ref(),
            );
            (0..3).all(|t| {
                programs.code(t).stored().is_ok_and(|(words, _)| {
                    words.len() <= tensix_isa::mailbox::PROGRAM_MAX as usize
                        && crate::program_cache::admitted(words.len())
                })
            })
        })
    })
}

/// The shape and layout a `[mt, kt, nt]`-tile product runs in under `mode` ([`BlockStream`]) on
/// `units` units, in the current arena; `None` where it runs another way: [`BlockStream::Off`], a
/// product of one tile row or one `K` tile, no shape that fits, or under [`BlockStream::Auto`] none
/// whose modelled time beats `other_us` (the other paths', [`blocked_paths_model`]) by a tenth.
/// Planned once a process for each question.
pub(crate) fn block_stream_plan(
    mode: BlockStream,
    [mt, kt, nt]: [usize; 3],
    units: usize,
    other_us: f64,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Option<(BlockStreamShape, matmul::BlockStreamLayout)> {
    // What is measured is chosen before ([`measured_choice`]); before it is, `Auto`'s.
    let mode = match mode {
        BlockStream::Measured => BlockStream::Auto,
        m => m,
    };
    // One tile row (a batch's decode, W3) only as a gate or a sweep asks (`Fixed`): `Auto`'s model
    // was fitted to products of several (`docs/guide/matmul.md`).
    let one_row = mt == 1 && matches!(mode, BlockStream::Fixed(_));
    if mode == BlockStream::Off || (mt < 2 && !one_row) || kt < 2 {
        return None;
    }
    type Key = (BlockStream, [usize; 3], usize, u64, SrcRoute, Fidelity, u64);
    type Value = Option<(BlockStreamShape, matmul::BlockStreamLayout)>;
    static CACHE: MemoCache<Key, Value> = MemoCache::new("blocked matmul shapes");
    let arena = crate::l1::arena();
    let key = (
        mode,
        [mt, kt, nt],
        units,
        other_us.to_bits(),
        route,
        fidelity,
        arena.end,
    );
    CACHE.get_or_build(key, || {
        let fits_arena = |tiles: [usize; 3]| {
            // Two semaphores pairs' worth of slack past the slots.
            matmul::block_stream_bytes(tiles, route.slots()) + 256 <= arena.len()
        };
        let mut candidates: Vec<BlockStreamShape> = match mode {
            BlockStream::Off | BlockStream::Measured => Vec::new(),
            BlockStream::Fixed([mb, kq, nb]) => {
                // The program cache's variant holds six bits a side (`tile_op::matmul::Schedule::BlockStream`).
                let (mb, nb) = (mb.min(mt).min(63), nb.min(nt).min(63));
                even_chunks(kt, kq)
                    .and_then(|kq| block_stream_model([mt, kt, nt], [mb, kq, nb], units))
                    .into_iter()
                    .collect()
            }
            BlockStream::Auto => model_shapes([mt, kt, nt], units, route),
        };
        candidates.sort_by(|a, b| a.us.total_cmp(&b.us).then(a.bytes.total_cmp(&b.bytes)));
        // The candidates' layouts are measurements: the chosen one is noted where it is placed
        // (`tile_op::allocate`).
        let value = crate::l1::unnoted(|| {
            candidates
                .into_iter()
                .filter(|s| mode != BlockStream::Auto || s.us < 0.9 * other_us)
                .filter(|s| fits_arena(s.tiles))
                .take(BLOCK_FIT_TRIES)
                .find_map(|s| {
                    matmul::block_stream_layout(s.tiles, route.slots())
                        .ok()
                        .filter(|layout| block_stream_programs_fit(layout, route, fidelity))
                        .map(|layout| (s, layout))
                })
        });
        if let (BlockStream::Fixed(asked), None) = (mode, &value) {
            // Once a question (the cache keeps the answer): a sweep must not time the other paths
            // as if they were the blocked one.
            eprintln!(
                "TT_MATMUL_BLOCK={asked:?}: no such blocked product of {mt} x {kt} x {nt} tiles \
             fits (L1 or a role's program); it runs the other paths"
            );
        }
        value
    })
}

/// The shape [`block_stream_plan`] chooses, without its layout: what a gate or a benchmark reports.
pub fn block_stream_choice(
    mode: BlockStream,
    tiles: [usize; 3],
    units: usize,
    other_us: f64,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Option<BlockStreamShape> {
    crate::l1::unnoted(|| block_stream_plan(mode, tiles, units, other_us, route, fidelity))
        .map(|(s, _)| s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensix_isa::format::TileFormat;

    /// A 256-row chunk's products in a 27B, `K` and `N` in tiles, and the block that gate cards found
    /// far ahead of the listed ones, on their grid of 12 columns and 9 whole rows.
    const GRID: [usize; 2] = [12, 9];

    fn question([kt, nt]: [usize; 2], b: TileFormat) -> BlockQuestion {
        let route = SrcRoute::edges(TileFormat::BF16, b).unwrap();
        let dims = [8, kt, nt].map(|t| t * 32);
        product_question(dims, [false; 2], route, Fidelity::HiFi4, 116, true)
            .unwrap()
            .unwrap()
    }

    /// Whether `block` gives the units of `GRID` whole rounds: as many block rows as fit its rows, and no
    /// round of its width short by more than the last block column's rounding.
    fn fills(q: &BlockQuestion, [mb, _, nb]: [usize; 3]) -> bool {
        let [mt, _, nt] = q.tiles;
        let rounds = nt.div_ceil(nb * GRID[0]);
        mt.div_ceil(mb) <= GRID[1] && nb == nt.div_ceil(GRID[0] * rounds)
    }

    #[test]
    fn the_blocks_of_a_grid_fill_it_and_multicast_b() {
        for (dims, b, best) in [
            ([544, 160], TileFormat::BFP4, [1, 16, 14]),
            ([160, 1088], TileFormat::BFP4, [1, 8, 23]),
            ([192, 160], TileFormat::BFP8, [1, 16, 14]),
        ] {
            let q = question(dims, b);
            let grid = grid_blocks(&q, GRID);
            for c in &grid {
                assert_eq!(c.reuse, B_DOWN);
                assert!(fills(&q, c.block), "{dims:?}: {c:?}");
            }
            // Listed only where the session shares over a grid, after what was listed before.
            let share = Sharing {
                pull: None,
                grid: Some(GRID),
            };
            let alone = block_stream_candidates(&q, Sharing::default());
            let listed = block_stream_candidates(&q, share);
            assert_eq!(listed, [alone, grid.clone()].concat());
            // The best is listed or one step away.
            let near = grid
                .iter()
                .flat_map(|&c| block_stream_neighbours(&q, c, share));
            let mut reach = grid.iter().copied().chain(near);
            assert!(reach.any(|c| c.block == best), "{dims:?}: {grid:?}");
            // A climb from one stays on the grid, and also tries `A` along its rows.
            for &c in &grid {
                let near = block_stream_neighbours(&q, c, share);
                assert!(near.iter().all(|n| fills(&q, n.block)), "{c:?}: {near:?}");
                assert!(near.iter().any(
                    |n| n.block == c.block && n.reuse == Reuse::Multicast { a: true, b: true }
                ));
            }
        }
    }

    #[test]
    fn a_grid_of_one_row_or_column_shares_nothing() {
        let q = question([544, 160], TileFormat::BFP4);
        for grid in [[116, 1], [1, 116], [0, 0]] {
            assert_eq!(grid_blocks(&q, grid), []);
        }
    }
}
