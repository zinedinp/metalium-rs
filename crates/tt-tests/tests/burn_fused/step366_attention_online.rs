//! A flash-style attention's whole rows as one op (`burn_tt::attention_online`,
//! `tt_kernels::attention::Softmax::Online`, `docs/guide/attention.md`): each chain of
//! `g` query heads of one key/value head, one tile row of positions each, runs its blocks in order on
//! one unit, each block's keys, values and mask read once for all `g` heads, the running maximum,
//! sum and output kept in L1: after each block `M' = max_pair(M, m_b)`, `a = exp(M - M')`,
//! `c = exp(m_b - M')`, `O' = O a + o_b c`, `L' = L a + l_b c`, from `M = -f32::MAX`, `O = L = 0`;
//! the last block writes `O / L`.
//!
//! **Under the performance contract (ADR 0008), within a derived bound.** Each block's steps are
//! `burn_tt::attention_partials`' over a zero bias (the same products, maximum, exponentials and
//! sum), so the op is held to the exact combine (`f64`) of the card's own partials: each block's
//! weight `w_j = exp(m_j - top)` off by under `w_j ((1 + u)^r e^(D_j u) (1 + EXP_BOUND)^k - 1)`
//! (`tt_models::attention_sinks`' derivation: `k = nb` exponentials and `r = 2 nb` roundings along
//! a chain of `nb` blocks, `D_j = top - m_j`), the quotient `3u`, and `2^-126` a flushed rounding.
//!
//! Cases: four and two query heads a key/value head (chains of 4 and 2), two key/value heads, a
//! chunk's causal rows at a position (a row a position of the mask) and one mask row for every row,
//! a block every key of which is masked for every row, two tile rows of positions.
//!
//! A refused shape is named (`attention_fallbacks_named`), never composed silently.
//!
//! **Negative controls:** the mask's rows shifted by one (each row then sees one key more or
//! fewer) fails the bound, as does the exact combine with one block left out: the op reads every
//! block and each row its own mask row.

use burn::tensor::{Bool, Tensor, TensorData};
use burn_tt::{TileChoice, TtBackend};
use tt_kernels::sfpu::ops::EXP_BOUND;
use tt_tests::burn_device::{assert_native_model, with_device, Config};
use tt_tests::data::attention_floats;

const U: f64 = 1.0 / 16_777_216.0;
/// A rounding's loss where its result flushes to zero (a subnormal), absolute.
const FLUSH: f64 = 1.1754943508222875e-38;

fn host(t: Tensor<TtBackend, 4>) -> Vec<f32> {
    t.into_data().to_vec::<f32>().unwrap()
}

/// A weight `exp(-gap)`'s largest error after `k` exponentials and `r` roundings along its chain
/// (whose arguments sum to `-gap`), absolute.
fn weight_error(gap: f64, k: usize, r: usize) -> f64 {
    let w = (-gap).exp();
    let hi = (-gap * (1.0 - U) + k as f64 * EXP_BOUND.ln_1p() + r as f64 * U.ln_1p()).exp();
    hi - w
}

#[derive(Clone)]
struct Case {
    what: String,
    kv: usize,
    groups: usize,
    t: usize,
    dim: usize,
    lb: usize,
    len: usize,
    q: Tensor<TtBackend, 4>,
    k: Tensor<TtBackend, 4>,
    v: Tensor<TtBackend, 4>,
    /// The mask the op reads, and the same rows shifted by one (the negative control).
    mask: Tensor<TtBackend, 4, Bool>,
    shifted: Tensor<TtBackend, 4, Bool>,
    /// The pieces the op cuts a chain into, a block each; 0: its blocks are `lb` keys.
    pieces: usize,
}

impl Case {
    /// The keys of each of the op's blocks: `lb` each, or, where its few chains are cut over the units
    /// (`pieces` a chain), runs as even as whole tiles make them.
    fn runs(&self) -> Vec<[usize; 2]> {
        let [n, tiles] = match self.pieces {
            0 => [self.len / self.lb, self.len / 32],
            n => [n, self.len / 32],
        };
        let mut next = 0;
        let run = |i: usize| {
            let keys = 32 * (tiles / n + usize::from(i < tiles % n));
            next += keys;
            [next - keys, keys]
        };
        (0..n).map(run).collect()
    }
    fn nb(&self) -> usize {
        self.runs().len()
    }
    /// It with each chain cut into `pieces`.
    fn cut(self, pieces: usize) -> Self {
        Case { pieces, ..self }
    }
    fn scale(&self) -> f64 {
        (self.dim as f64).powf(-0.5)
    }
}

/// `kv` key/value heads of `groups` query heads, `t` rows each at position `at` (row `r` sees
/// positions `0..=at + r`), `len` cached positions in blocks of `lb`; the mask a row a position, or
/// (`one_row`) the last row's for every row.
#[allow(clippy::too_many_arguments)]
fn case(
    d: &burn_tt::TtDevice,
    kv: usize,
    groups: usize,
    t: usize,
    len: usize,
    lb: usize,
    at: usize,
    one_row: bool,
    seed: u64,
) -> Case {
    case_dim(d, kv, groups, t, len, lb, at, one_row, seed, 32)
}

/// [`case`] with heads of `dim`.
#[allow(clippy::too_many_arguments)]
fn case_dim(
    d: &burn_tt::TtDevice,
    kv: usize,
    groups: usize,
    t: usize,
    len: usize,
    lb: usize,
    at: usize,
    one_row: bool,
    seed: u64,
    dim: usize,
) -> Case {
    let m = groups * t;
    // Resident before the op (as `step332`'s): an op reads what the device holds.
    let f = |x: Vec<f32>, s: [usize; 4]| {
        let x = Tensor::<TtBackend, 4>::from_data(TensorData::new(x, s), d);
        let _ = (x.clone() * 1.0).sum().into_data();
        x
    };
    let rows = if one_row { 1 } else { t };
    let mask_of = |shift: usize| {
        let data: Vec<bool> = (0..rows * len)
            .map(|i| {
                let (r, p) = (i / len, i % len);
                let r = if one_row { t - 1 } else { r };
                p > at + r + shift
            })
            .collect();
        Tensor::<TtBackend, 4, Bool>::from_data(TensorData::new(data, [1, 1, rows, len]), d)
    };
    Case {
        what: format!(
            "{kv} key/value heads of {groups} of {dim}, {t} rows at {at}, {len} positions in blocks of {lb}{}",
            if one_row { ", one mask row" } else { "" }
        ),
        kv,
        groups,
        t,
        dim,
        lb,
        len,
        pieces: 0,
        q: f(attention_floats(seed, kv * m * dim, false), [1, kv, m, dim]),
        k: f(attention_floats(seed + 1, kv * len * dim, false), [1, kv, len, dim]),
        v: f(attention_floats(seed + 2, kv * len * dim, false), [1, kv, len, dim]),
        mask: mask_of(0),
        shifted: mask_of(1),
    }
}

/// The op's result, `[kv m, dim]` row-major, and the jobs charged to `attention/online`.
fn online(c: &Case, mask: &Tensor<TtBackend, 4, Bool>) -> (Vec<f32>, u64) {
    let call = || {
        burn_tt::attention_online(&c.q, &c.k, &c.v, mask, c.scale(), c.lb, c.t)
            .expect("attention as one op")
    };
    tt_tests::kept::again("online attention", || host(call()));
    let (out, report) = burn_tt::with_report(call);
    assert_native_model(&report);
    (
        host(out),
        report.op("attention/online").map_or(0, |s| s.jobs),
    )
}

/// The card's own blocks' partials over a zero bias: `[o, m, l]`, each `[kv groups, nb, t, _]`.
fn partials(c: &Case, d: &burn_tt::TtDevice) -> [Vec<f32>; 3] {
    let m = c.groups * c.t;
    let bias = Tensor::<TtBackend, 4>::zeros([1, c.kv, m, c.len], d);
    // Each run's `[1, kv, m, nb, _]` with one block, side by side.
    let runs: Vec<[Vec<f32>; 3]> = (c.runs().into_iter())
        .map(|[first, keys]| {
            tt_tests::kept::again("partial attention", || {
                burn_tt::attention_partials(&burn_tt::PartialAttention {
                    q: c.q.clone(),
                    k: c.k.clone().narrow(2, first, keys),
                    v: c.v.clone().narrow(2, first, keys),
                    mask: c.mask.clone().narrow(3, first, keys),
                    bias: bias.clone().narrow(3, first, keys),
                    blocks: None,
                    scale: c.scale(),
                    lb: keys,
                    t: c.t,
                })
                .expect("the partials as one op")
                .map(host)
            })
        })
        .collect();
    let heads = c.kv * c.groups;
    std::array::from_fn(|of| {
        let each = runs[0][of].len() / heads;
        let part = |h: usize, run: &[Vec<f32>; 3]| run[of][h * each..(h + 1) * each].to_vec();
        (0..heads)
            .flat_map(|h| runs.iter().flat_map(move |run| part(h, run)))
            .collect()
    })
}

/// The exact combine (`f64`) of the partials with block `skip` left out (`None`: every block), each
/// element's bound for a chain of every block, `[kv groups t, dim]`.
fn exact(c: &Case, [o, mm, ll]: &[Vec<f32>; 3], skip: Option<usize>) -> (Vec<f64>, Vec<f64>) {
    let (n, nb, t, dv) = (c.kv * c.groups, c.nb(), c.t, c.dim);
    let (k, r) = (nb, 2 * nb);
    let mut want = vec![0f64; n * t * dv];
    let mut bound = vec![0f64; n * t * dv];
    let blocks: Vec<usize> = (0..nb).filter(|&j| Some(j) != skip).collect();
    for i in 0..n {
        for row in 0..t {
            let at = |j: usize| (i * nb + j) * t + row;
            let top = blocks
                .iter()
                .map(|&j| f64::from(mm[at(j)]))
                .fold(-f64::from(f32::MAX), f64::max);
            let gap = |j: usize| top - f64::from(mm[at(j)]);
            let den: f64 = blocks
                .iter()
                .map(|&j| (-gap(j)).exp() * f64::from(ll[at(j)]))
                .sum();
            let e_den: f64 = blocks
                .iter()
                .map(|&j| weight_error(gap(j), k, r) * f64::from(ll[at(j)]))
                .sum();
            for col in 0..dv {
                let ov = |j: usize| f64::from(o[at(j) * dv + col]);
                let num: f64 = blocks.iter().map(|&j| (-gap(j)).exp() * ov(j)).sum();
                let e_num: f64 = blocks
                    .iter()
                    .map(|&j| weight_error(gap(j), k, r) * ov(j).abs())
                    .sum();
                let out = num / den;
                let x = (i * t + row) * dv + col;
                want[x] = out;
                bound[x] = (e_num + out.abs() * e_den) / (den - e_den) * (1.0 + 3.0 * U)
                    + 3.0 * U * out.abs()
                    + (4 * nb + 2 * r + 8) as f64 * FLUSH * (1.0 + out.abs()) / den.min(1.0);
            }
        }
    }
    (want, bound)
}

/// The elements of `got` outside their bound around `want`, and the worst ratio of error to bound.
fn outside(got: &[f32], want: &[f64], bound: &[f64]) -> (usize, f64) {
    let mut worst = 0f64;
    let mut n = 0;
    for ((&g, &w), &b) in got.iter().zip(want).zip(bound) {
        let e = (f64::from(g) - w).abs();
        worst = worst.max(e / b.max(f64::MIN_POSITIVE));
        if e.is_nan() || e > b {
            n += 1;
        }
    }
    (n, worst)
}

fn check(c: &Case, d: &burn_tt::TtDevice) {
    let parts = partials(c, d);
    let (got, jobs) = online(c, &c.mask);
    assert!(jobs > 0, "{}: the op did not run as one op", c.what);
    let named = burn_tt::attention_fallbacks_named();
    assert!(named.is_empty(), "{}: refused as one op: {named:?}", c.what);
    let (want, bound) = exact(c, &parts, None);
    // The bound must be able to fail: a ten-thousandth of the output's scale.
    let scale = want.iter().fold(0f64, |a, x| a.max(x.abs()));
    let loose = bound.iter().fold(0f64, |a, &x| a.max(x));
    assert!(
        loose <= 1e-4 * scale,
        "{}: a bound too loose to mean anything: {loose:e} of {scale:e}",
        c.what
    );
    let (n, worst) = outside(&got, &want, &bound);
    assert_eq!(
        n, 0,
        "{}: {n} elements outside the bound (worst {worst:.3} of it)",
        c.what
    );
    eprintln!("{}: worst error {worst:.3} of the bound", c.what);
    // Negative controls: another mask, and a block left out, each fall outside.
    let (moved, _) = online(c, &c.shifted);
    let (n, _) = outside(&moved, &want, &bound);
    assert!(n > 0, "{}: the shifted mask gave the same rows", c.what);
    let (fewer, _) = exact(c, &parts, Some(0));
    let (n, _) = outside(&got, &fewer, &bound);
    assert!(n > 0, "{}: block 0 left out changed nothing", c.what);
}

fn config() -> Config {
    Config {
        tiles: Some(TileChoice::Count(4)),
        ..Config::default()
    }
}

#[test]
fn a_chunks_rows_are_their_blocks_combined_within_the_bound() {
    with_device(config(), |d| {
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            // Chains of four heads, two tile rows at position 120 of 256 in blocks of 64: the last
            // block (192..256) masked for every row.
            check(&case(&d, 2, 4, 64, 256, 64, 120, false, 3), &d);
            // Chains of two, one mask row for every row.
            check(&case(&d, 2, 2, 32, 256, 64, 150, true, 7).cut(2), &d);
            // A shape the op does not take (rows not whole tiles) is refused by name, never
            // composed silently.
            let c = case(&d, 2, 2, 32, 256, 64, 150, true, 7);
            let q = c.q.clone().narrow(2, 0, 40);
            let refused = burn_tt::attention_online(&q, &c.k, &c.v, &c.mask, c.scale(), c.lb, 20);
            assert!(refused.is_none(), "rows not whole tiles taken as one op");
            let named = burn_tt::attention_fallbacks_named();
            assert!(
                named.iter().any(|w| w.starts_with("online attention")),
                "the refusal was not named: {named:?}"
            );
        });
    });
}

/// A cache longer than what is attended to: the mask's columns say how many of its rows are read. The
/// op, and its composition, are bit for bit what they are over those rows alone, whatever lies past
/// them (here NaN, which any read of them would spread).
#[test]
fn a_longer_cache_is_read_to_the_masks_end_only() {
    with_device(config(), |d| {
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            let c = case(&d, 2, 4, 64, 128, 64, 60, false, 5);
            let folded = |k: &Tensor<TtBackend, 4>, v: &Tensor<TtBackend, 4>| {
                let (k, v, mask) = (k.clone(), v.clone(), c.mask.clone());
                burn_tt::attention_online_folded(c.q.clone(), k, v, mask, c.scale(), c.t)
            };
            let longer = |x: &Tensor<TtBackend, 4>| {
                let past = Tensor::full([1, c.kv, 192, c.dim], f32::NAN, &d);
                Tensor::cat(vec![x.clone(), past], 2)
            };
            let (k, v) = (longer(&c.k), longer(&c.v));
            let same = |got: &[f32], want: &[f32], what: &str| {
                let apart = got
                    .iter()
                    .zip(want)
                    .position(|(g, w)| g.to_bits() != w.to_bits());
                assert_eq!(apart, None, "{what}, {}", c.what);
            };
            same(&host(folded(&k, &v)), &host(folded(&c.k, &c.v)), "composed");
            let (want, _) = online(&c, &c.mask);
            let (got, jobs) = online(&Case { k, v, ..c.clone() }, &c.mask);
            assert!(jobs > 0, "the op did not run");
            same(&got, &want, "as one op");
        });
    });
}

/// The balance (`Session::attention_online`): six chains on four units,
/// the two past the units' whole round each cut into two pieces of its blocks, dealt one a unit after
/// the whole chains, and a second op merging each chain's pieces with the op's own combine steps.
/// Held to the same derived bound as a whole chain: a block's weight goes through no more
/// exponentials and roundings (its piece's combines and the merge's, at most the chain's `nb`).
///
/// **Negative control:** a merge that leaves its last piece out falls outside the bound.
#[test]
fn chains_split_over_the_units_are_combined_within_the_bound() {
    with_device(config(), |d| {
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            use tt_kernels::attention::{online_merges, probe_online_merge_drop_last};
            // Chains of four heads, three tile rows each of two key/value heads: six chains on
            // four units, four blocks of 64 each.
            let c = case(&d, 2, 4, 96, 256, 64, 120, false, 11);
            let before = online_merges();
            check(&c, &d);
            assert!(online_merges() > before, "{}: no chain was split", c.what);
            probe_online_merge_drop_last(true);
            let parts = partials(&c, &d);
            let (want, bound) = exact(&c, &parts, None);
            let (dropped, _) = online(&c, &c.mask);
            probe_online_merge_drop_last(false);
            let (n, _) = outside(&dropped, &want, &bound);
            assert!(
                n > 0,
                "{}: a merge without its last piece gave the same rows",
                c.what
            );
        });
    });
}

/// A decode step's rows: one tile row a key/value head (its query heads the first rows, the rest
/// zero), one mask row for all, so fewer chains than units: each chain is cut over the units it
/// would leave idle, and its pieces merged. Held to the same bound. The control: a merge without the
/// last piece falls outside it where that piece holds a key the rows see, and not where it is masked
/// whole.
#[test]
fn a_steps_few_chains_are_cut_over_every_unit_within_the_bound() {
    with_device(config(), |d| {
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            use tt_kernels::attention::{online_merges, probe_online_merge_drop_last};
            for (c, last_seen) in [
                // One chain on four units, two on four.
                (case(&d, 1, 1, 32, 512, 64, 440, true, 19).cut(4), true),
                (
                    case_dim(&d, 2, 1, 32, 512, 64, 300, true, 23, 64).cut(2),
                    true,
                ),
                // A piece a block.
                (case(&d, 1, 1, 32, 256, 64, 200, true, 29).cut(4), true),
                // Keys that do not go evenly into the units.
                (case(&d, 1, 1, 32, 448, 64, 400, true, 41).cut(4), true),
                // Pieces every key of which is masked: a cache far longer than its text.
                (case(&d, 1, 1, 32, 512, 64, 20, true, 37).cut(4), false),
                // Heads of eight tiles, as Qwen3.5's.
                (
                    case_dim(&d, 1, 1, 32, 1024, 256, 900, true, 31, 256).cut(4),
                    true,
                ),
            ] {
                let before = online_merges();
                check(&c, &d);
                assert!(online_merges() > before, "{}: no chain was split", c.what);
                let parts = partials(&c, &d);
                let (want, bound) = exact(&c, &parts, None);
                probe_online_merge_drop_last(true);
                let (dropped, _) = online(&c, &c.mask);
                probe_online_merge_drop_last(false);
                let (n, _) = outside(&dropped, &want, &bound);
                assert_eq!(n > 0, last_seen, "{}: the last piece left out", c.what);
            }
        });
    });
}

/// The online steps' SFPU trim (`tt_kernels::attention::OnlineTrim`, always taken): the scale
/// folded into the queries where it is a power of two (heads of 64: `1/8`), the combine's column
/// steps in column 0 alone, the exponentials over non-positive arguments with their lower range
/// check alone, `a` and `c` made whole tiles once a head (the `O` rescale and `L`'s update hold
/// each head's tile). Each case within the op's bound of the exact combine ([`check`]), heads of
/// 64 among them (the folded scale) and the split chains. (Bit for bit the untrimmed steps: held
/// against them in all five cases, and by identical tokens in every arm of the card A/B, before the
/// untrimmed steps and their knob were deleted; `docs/learnings/performance-log.md`.)
///
/// **Negative controls** (`probe_attn_trim_wrong`): the `O` rescale, whose every column is read,
/// computed in column 0 alone, and by the first head's `c` for every head, change the bits.
#[test]
fn the_trimmed_steps_hold_the_bound_and_their_negative_controls_do_not() {
    use tt_kernels::attention::{probe_attn_trim_wrong, TrimFault};
    with_device(config(), |d| {
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            let cases = [
                case(&d, 2, 4, 64, 256, 64, 120, false, 3),
                case(&d, 2, 2, 32, 256, 64, 150, true, 7).cut(2),
                case(&d, 2, 4, 96, 256, 64, 120, false, 11),
                case_dim(&d, 2, 4, 64, 256, 64, 120, false, 13, 64),
                case_dim(&d, 2, 2, 96, 256, 64, 150, true, 17, 64),
            ];
            let bits = |c: &Case, fault| {
                probe_attn_trim_wrong(fault);
                let (out, jobs) = online(c, &c.mask);
                probe_attn_trim_wrong(None);
                assert!(jobs > 0, "{}: not one op", c.what);
                out.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            };
            for c in &cases {
                check(c, &d);
                let right = bits(c, None);
                for (fault, what) in [
                    (
                        TrimFault::RescaleInOneColumn,
                        "the O rescale in column 0 alone",
                    ),
                    (
                        TrimFault::FirstHeadsRescale,
                        "the O rescale by the first head's c for every head",
                    ),
                ] {
                    let wrong = bits(c, Some(fault));
                    let changed = wrong.iter().zip(&right).filter(|(a, b)| a != b).count();
                    println!(
                        "MEASURE {}: {what} changed {changed} of {}",
                        c.what,
                        wrong.len()
                    );
                    assert!(changed > 0, "{}: {what} left the bits", c.what);
                }
            }
        });
    });
}
