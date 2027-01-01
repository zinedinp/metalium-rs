//! A Qwen3.5 with its KV cache stored block-float (`WeightOptions::kv_block_float`,
//! `docs/plans/block-float-kv.md` K4): BFP8 or BFP4 keys and values, written as encoded rows and
//! read where they lie.
//!
//! The claims, for BFP8 and BFP4:
//! - the new cache's keys and values are stored in the format (not BF16, not F32);
//! - the traced generation is the eager fixed-shape schedule's, bit for bit: a capture writes the
//!   cache in place as an eager step writes a copy, and both attend over the same stored values;
//! - **negative control:** the logits differ from the same model's with a BF16 cache, so the
//!   format is in effect.
//!
//! The model is Qwen3.5-4B's shape at four layers (three DeltaNets and a full-attention layer)
//! with a vocabulary of 4,096, its weights drawn, under the performance contract. A model
//! workload: silicon only.

mod ladder_support;

use burn_tt::storage::{BfpFormat, StorageFormat, TensorStorageExt};
use burn_tt::{Numerics, TtBackend};
use tt_models::generate::{generate_fixed, FixedShapeDecoder, Shapes};
use tt_models::quant::WeightOptions;
use tt_models::qwen35::{Qwen35, Qwen35Config, QWEN3_5_4B};
use tt_tests::burn_device::{with_device, Config};

const CONFIG: Qwen35Config = Qwen35Config {
    vocab: 4096,
    layers: 4,
    ..QWEN3_5_4B
};

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter qwen35_block_float_kv"
)]
fn a_block_float_cache_generates_traced_as_eager() {
    let prompts = [5, 70].map(|n| ladder_support::prompt(n, CONFIG.vocab));
    let shapes = Shapes::new(128, &[8, 16, 32]).with_prefixes(&[]);
    let steps = 6;
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_device(config, |d| {
        let model = Qwen35::<TtBackend>::new(&CONFIG, &d);
        let bf16 = model
            .clone()
            .for_inference(Numerics::Performance, WeightOptions::default());
        let bf16_logits: Vec<_> = prompts
            .iter()
            .map(|p| generate_fixed(&bf16, p, steps, &shapes, &d).unwrap())
            .collect();
        for (format, storage) in [
            (BfpFormat::Bfp8, StorageFormat::Bfp8),
            (BfpFormat::Bfp4, StorageFormat::Bfp4),
        ] {
            let m = model.clone().for_inference(
                Numerics::Performance,
                WeightOptions {
                    kv_block_float: Some(format),
                    ..WeightOptions::default()
                },
            );
            assert_eq!(m.kv_block_float(), Some(format));
            let cache = m.new_cache(shapes.max_len, &d);
            let kv = cache.kv().expect("a full-attention layer").state();
            assert!(!kv.is_empty());
            for t in kv {
                assert_eq!(
                    t.storage_format(),
                    storage,
                    "{format:?}: the cache's keys and values"
                );
            }
            let g = ladder_support::traced(&m, &shapes, &d);
            for (p, bf16) in prompts.iter().zip(&bf16_logits) {
                let what = format!("{format:?}, prompt {}", p.len());
                let got = ladder_support::generate(&g, p, steps);
                let eager = generate_fixed(&m, p, steps, &shapes, &d).unwrap();
                ladder_support::assert_same(&got, &eager, &format!("{what}: traced against eager"));
                let moved = got
                    .logits
                    .iter()
                    .zip(&bf16.logits)
                    .filter(|(a, b)| ladder_support::bits(a) != ladder_support::bits(b))
                    .count();
                assert!(moved > 0, "{what}: the logits are the BF16 cache's");
                eprintln!(
                    "{what}: traced = eager; tokens {:?} (BF16 cache {:?}), {moved} of {} predictions moved",
                    got.tokens,
                    bf16.tokens,
                    got.logits.len()
                );
            }
        }
    });
}

/// The same model through the fusion backend (`burn_tt::Tt`, what `codeki-tensix` runs): traced
/// against eager, a BF16 cache and a BFP8 one, each with chunks of 16 and of 32 (whole tile
/// rows, written a tile at a time) into a cache of 128.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter qwen35_block_float_kv"
)]
fn through_fusion_a_block_float_cache_generates_traced_as_eager() {
    use tt_models::generate::TracedGenerator;
    let prompt = ladder_support::prompt(70, CONFIG.vocab);
    let shapes = Shapes::new(128, &[16, 32]).with_prefixes(&[]);
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_device(config, |d| {
        let model = Qwen35::<burn_tt::Tt>::new(&CONFIG, &d);
        for kv in [None, Some(BfpFormat::Bfp8)] {
            let m = model.clone().for_inference(
                Numerics::Performance,
                WeightOptions {
                    kv_block_float: kv,
                    ..WeightOptions::default()
                },
            );
            let g = TracedGenerator::<_, burn_tt::Tt>::new(&m, &shapes, &d).unwrap();
            let got = g.generate(&prompt, 4).unwrap();
            let eager = generate_fixed(&m, &prompt, 4, &shapes, &d).unwrap();
            assert_eq!(got.tokens, eager.tokens, "{kv:?}: tokens");
            for (a, b) in got.logits.iter().zip(&eager.logits) {
                assert_eq!(
                    ladder_support::bits(a),
                    ladder_support::bits(b),
                    "{kv:?}: logits"
                );
            }
            eprintln!("fusion, {kv:?}: traced = eager, tokens {:?}", got.tokens);
        }
    });
}

/// A chunk's own trace for the first positions of a longer block-float cache ([`Shapes::with_prefixes`]):
/// the online attention reads them where they lie, in the blocks it reads them in over the whole cache,
/// so the logits are the whole cache's, bit for bit.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter qwen35_block_float_kv"
)]
fn a_chunk_over_a_longer_caches_first_positions_is_the_one_over_all() {
    use tt_models::generate::TracedGenerator;
    const BLOCK: usize = tt_models::attention_sinks::FLASH_BLOCK;
    assert_eq!(tt_models::attention_sinks::flash_block(2 * BLOCK), BLOCK);
    let prompt = ladder_support::prompt(70, CONFIG.vocab);
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_device(config, |d| {
        let model = Qwen35::<burn_tt::Tt>::new(&CONFIG, &d).for_inference(
            Numerics::Performance,
            WeightOptions {
                kv_block_float: Some(BfpFormat::Bfp8),
                online_attention: true,
                ..WeightOptions::default()
            },
        );
        let logits = |prefixes: &[usize]| {
            let shapes = Shapes::new(2 * BLOCK, &[32])
                .with_prefixes(prefixes)
                .one_decode();
            let g = TracedGenerator::<_, burn_tt::Tt>::new(&model, &shapes, &d).unwrap();
            let chunks = (g.footprint().unwrap().iter())
                .flat_map(|set| set.traces.iter().map(|(key, _)| key.clone()))
                .filter(|key| key.contains("Chunk"))
                .count();
            assert_eq!(chunks, prefixes.len() + 1, "a trace a length");
            g.generate(&prompt, 4).unwrap()
        };
        let (whole, first) = (logits(&[]), logits(&[BLOCK]));
        assert_eq!(first.tokens, whole.tokens);
        for (a, b) in first.logits.iter().zip(&whole.logits) {
            assert_eq!(ladder_support::bits(a), ladder_support::bits(b));
        }
    });
}

/// Draws every weight now: a clone of a parameter not yet read draws its own.
struct Drawn;

impl<B: burn::tensor::backend::Backend> burn::module::ModuleVisitor<B> for Drawn {
    fn visit_float<const D: usize>(
        &mut self,
        param: &burn::module::Param<burn::tensor::Tensor<B, D>>,
    ) {
        param.val();
    }
}

/// A long cache's decode steps as the online attention (`WeightOptions::online_attention`): a
/// key/value head's query heads in one tile row, its chain cut over the units and merged. Traced as
/// eager, bit for bit; against the composed steps the same tokens and logits within the performance
/// contract's rounding, not their bits (else the online step did not run).
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter qwen35_block_float_kv"
)]
fn a_long_step_attends_online_as_composed() {
    use tt_kernels::attention::online_merges;
    use tt_models::generate::TracedGenerator;
    let prompt = ladder_support::prompt(70, CONFIG.vocab);
    let shapes = Shapes::new(32_768, &[32])
        .with_prefixes(&[])
        .with_steps(&[]);
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_device(config, |d| {
        let model = Qwen35::<burn_tt::Tt>::new(&CONFIG, &d);
        burn::module::Module::visit(&model, &mut Drawn);
        let made = |online_attention| {
            model.clone().for_inference(
                Numerics::Performance,
                WeightOptions {
                    kv_block_float: Some(BfpFormat::Bfp4),
                    online_attention,
                    ..WeightOptions::default()
                },
            )
        };
        let composed = generate_fixed(&made(false), &prompt, 4, &shapes, &d).unwrap();
        let m = made(true);
        let before = online_merges();
        let eager = generate_fixed(&m, &prompt, 4, &shapes, &d).unwrap();
        assert!(online_merges() > before, "no step's chains were split");
        let g = TracedGenerator::<_, burn_tt::Tt>::new(&m, &shapes, &d).unwrap();
        let got = g.generate(&prompt, 4).unwrap();
        assert_eq!(got.tokens, eager.tokens, "traced against eager");
        let mut moved = 0;
        for ((a, b), c) in got.logits.iter().zip(&eager.logits).zip(&composed.logits) {
            assert_eq!(ladder_support::bits(a), ladder_support::bits(b));
            let norm =
                |x: &mut dyn Iterator<Item = f32>| x.map(|x| f64::from(x).powi(2)).sum::<f64>();
            let off = norm(&mut a.iter().zip(c).map(|(a, c)| a - c)) / norm(&mut c.iter().copied());
            assert!(
                off.sqrt() < 1e-3,
                "logits off by {:.2e} of the composed",
                off.sqrt()
            );
            moved += usize::from(off > 0.0);
            eprintln!("logits off by {:.2e} of the composed", off.sqrt());
        }
        assert!(
            moved > 0,
            "the composed step's bits: the online step did not run"
        );
        assert_eq!(got.tokens, composed.tokens, "online against composed");
    });
}

/// A conversation's next prompt gone on with where the last one left the cache, and, once another was
/// read over it, from what is kept in the host's memory or on the card: the logits of the whole prompt
/// read from position 0, bit for bit, for each way the keys and values are stored.
///
/// Negative control: the same new tokens over the other conversation's cache give other logits.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter qwen35_block_float_kv"
)]
fn a_block_float_conversation_goes_on_from_what_was_kept() {
    use tt_models::generate::{Draws, Sampler, TracedGenerator};
    let shapes = Shapes::new(256, &[32]).with_prefixes(&[]);
    let first = ladder_support::prompt(140, CONFIG.vocab);
    let next = [&first[..], &ladder_support::prompt(37, 999)].concat();
    let other: Vec<i32> = first.iter().map(|t| (t + 5) % 4096).collect();
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_device(config, |d| {
        let model = Qwen35::<burn_tt::Tt>::new(&CONFIG, &d);
        for kv in [None, Some(BfpFormat::Bfp8), Some(BfpFormat::Bfp4)] {
            let m = model.clone().for_inference(
                Numerics::Performance,
                WeightOptions {
                    kv_block_float: kv,
                    ..WeightOptions::default()
                },
            );
            let g = TracedGenerator::<_, burn_tt::Tt>::new(&m, &shapes, &d).unwrap();
            // The logits of three steps after `next`, read from `at` on.
            let read = |tokens: &[i32], at: usize| -> Vec<Vec<u32>> {
                let pick = Some((&Sampler::Greedy, &mut Draws::new(0)));
                g.prefill_on(&tokens[at..], at, pick).unwrap();
                let steps = tokens.len()..tokens.len() + 3;
                steps
                    .map(|p| ladder_support::bits(&g.decode(77, p).unwrap()))
                    .collect()
            };
            let want = read(&next, 0);
            read(&first, 0);
            let at = g.resumes(first.len());
            assert_eq!(at, 128, "{kv:?}: the last whole chunk");
            assert!(read(&next, at) == want, "{kv:?}: from the cache");
            read(&other, 0);
            assert_eq!(g.resumes(0), 0, "{kv:?}: nothing in common");
            assert!(read(&next, 128) != want, "{kv:?}: over the other's cache");
            for host in [true, false] {
                let kept = match host {
                    true => g.keep_on_host(2 << 30),
                    false => {
                        g.keep_on_host(0).unwrap();
                        g.keep_sequences(1 << 30)
                    }
                };
                let what = if host { "the host" } else { "the card" };
                assert!(kept.unwrap() >= 512, "{kv:?}: room on {what}");
                read(&first, 0);
                read(&other, 0);
                let last = next.len() - 1;
                assert_eq!(g.recalls(&next, last), 128, "{kv:?}: kept on {what}");
                assert_eq!(g.recall(&next, last).unwrap(), 128);
                assert!(read(&next, 128) == want, "{kv:?}: from {what}");
            }
            eprintln!("{kv:?}: gone on with from the cache, the host and the card, bit for bit");
        }
    });
}
