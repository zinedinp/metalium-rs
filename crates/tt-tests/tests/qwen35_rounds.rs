//! Qwen3.5 decoded by rounds of guesses on one card (`tt_models::qwen35::mtp`,
//! `TracedPipeline::decode_token_with`): the model whole as a pipeline's one stage, its
//! multi-token-prediction layer beside it, the keys and values block-float, the embedding table on the
//! card and in host memory.
//!
//! The claims, for both places of the table and a short cache:
//! - every token a round chooses is the greedy choice from the logits of the same round with the tokens
//!   given and others in the refused places, so neither a guess nor what an earlier round refused is in
//!   it;
//! - a round that keeps 1 to 3 tokens leaves what a step a token does: its logits are the steps' up to
//!   what a pass of three rows rounds otherwise than one of one (reported, and bounded);
//! - the same over a cache long enough for the attention in blocks of keys;
//! - **negative control:** rounds that keep a token of another text are far from them.
//!
//! The model is `qwen35_block_float_kv`'s, its head untied. A model workload: silicon only.

mod ladder_support;

use burn_tt::storage::BfpFormat;
use burn_tt::{Numerics, Tt, TtDevice};
use tt_models::generate::{Draws, Sampler, Shapes};
use tt_models::host_embed::{write_table, HostEmbedding};
use tt_models::pipeline::TracedPipeline;
use tt_models::quant::{apply_at, Nearest, Plan, WeightOptions};
use tt_models::qwen35::mtp::{Mtp, GUESSES};
use tt_models::qwen35::{Qwen35, Qwen35Config, QWEN3_5_4B};
use tt_tests::burn_device::{with_device, Config};
use tt_tests::data::argmax;

const CONFIG: Qwen35Config = Qwen35Config {
    vocab: 4096,
    layers: 4,
    tied_head: false,
    ..QWEN3_5_4B
};

/// The tokens a round takes.
const T: usize = GUESSES + 1;

/// The model of drawn weights under the performance contract with its guesser, the embedding table on the
/// host with `host`, a few rows attending as the online attention with `online`.
fn model(host: bool, online: bool, d: &TtDevice) -> Qwen35<Tt> {
    let options = WeightOptions {
        kv_block_float: Some(BfpFormat::Bfp8),
        host_embedding: host,
        online_attention: online,
        ..WeightOptions::default()
    };
    let mut model = Qwen35::<Tt>::new(&CONFIG, d).prepared();
    if host {
        let table = model.embed_table().into_data().to_vec::<f32>().unwrap();
        let path = std::env::temp_dir().join(format!("qwen35-rounds-{}", std::process::id()));
        write_table(&path, "table", &table, CONFIG.vocab, CONFIG.hidden).unwrap();
        let table = HostEmbedding::from_shards(std::slice::from_ref(&path), &|n| n == "table");
        model = model.with_host_embedding(table.unwrap()).unwrap();
        std::fs::remove_file(path).unwrap();
    }
    let mut model = model.for_inference(Numerics::Performance, options);
    let plan = Plan::for_numerics(Numerics::Performance, options);
    let mtp = Mtp::<Tt>::new(&CONFIG, d).prepared(&CONFIG);
    model.set_guesser(apply_at(mtp, "mtp", &plan, &Nearest), GUESSES);
    model
}

/// The largest difference of two rows of logits, as a share of the second's largest value.
fn apart(a: &[f32], b: &[f32]) -> f32 {
    let most = |v: &mut dyn Iterator<Item = f32>| v.fold(0f32, |m, x| m.max(x.abs()));
    most(&mut a.iter().zip(b).map(|(a, b)| a - b)) / most(&mut b.iter().copied())
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter qwen35_rounds"
)]
fn rounds_choose_and_leave_what_steps_do() {
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_device(config, |d| {
        // The longer cache is one a step's rows attend to in blocks of its keys (`online_attention`).
        for (host, len, online) in [
            (false, 128, false),
            (true, 128, false),
            (true, 32_768, true),
        ] {
            let model = model(host, online, &d);
            let chunks: &[usize] = if online { &[32] } else { &[16, 32] };
            let shapes = Shapes::new(len, chunks).with_prefixes(&[]).one_decode();
            let what = format!("host {host}, {len} positions");
            let g = TracedPipeline::<_, Tt>::new([&model], &shapes, [d]).unwrap();
            assert_eq!(g.guesses(), GUESSES);
            for n in [5usize, 40] {
                chosen_as_when_given(&g, &ladder_support::prompt(n, CONFIG.vocab), &what);
            }
            kept_as_by_steps(&g, &what);
        }
    });
}

/// Twelve greedy tokens after `prompt` by rounds, each against the logits of its round with the tokens
/// given.
fn chosen_as_when_given(g: &TracedPipeline<'_, Qwen35<Tt>>, prompt: &[i32], what: &str) {
    let (mut draws, new) = (Draws::new(0), 12);
    let greedy = &Sampler::Greedy;
    let mut all = prompt.to_vec();
    all.push(g.prefill_token_with(prompt, greedy, &mut draws).unwrap());
    let mut rounds = Vec::new();
    while all.len() < prompt.len() + new {
        let (at, before) = (all.len() - 1, g.rounds());
        all.push(
            g.decode_token_with(all[at], at, greedy, &mut draws)
                .unwrap(),
        );
        if g.rounds().rounds > before.rounds {
            rounds.push((at, (g.rounds().tokens - before.tokens) as usize));
        }
    }
    let what = format!("{what}, prompt {}", prompt.len());
    let first = g.prefill(prompt).unwrap();
    assert_eq!(
        argmax(&first) as i32,
        all[prompt.len()],
        "{what}: the first"
    );
    for &(at, kept) in &rounds {
        let given = |i: usize| match all.get(at + i) {
            Some(&token) if i < kept => token,
            _ => (all[at] + 1234 + i as i32) % CONFIG.vocab as i32,
        };
        let tokens: Vec<i32> = (0..T).map(given).collect();
        let rows = g.round_logits(&tokens, at).unwrap();
        for (row, want) in rows[..kept].iter().zip(&all[at + 1..]) {
            assert_eq!(argmax(row) as i32, *want, "{what}: after position {at}");
        }
    }
    let chosen: usize = rounds.iter().map(|r| r.1).sum();
    println!("MEASURE {what}: {chosen} tokens in {} rounds", rounds.len());
}

/// Rounds over a given text that keep 1 to 3 of their tokens, against a step a token.
fn kept_as_by_steps(g: &TracedPipeline<'_, Qwen35<Tt>>, what: &str) {
    let text = ladder_support::prompt(64, CONFIG.vocab);
    let (from, keeps) = (20, [3usize, 1, 2, 3, 2, 1, 3]);
    g.prefill(&text[..from]).unwrap();
    let steps: Vec<_> = (from..from + 16)
        .map(|p| g.decode(text[p], p).unwrap())
        .collect();
    // `off`: how many of the tokens a round keeps are not the text's.
    let by_rounds = |off: usize| {
        g.prefill(&text[..from]).unwrap();
        let (mut p, mut worst) = (from, 0f32);
        for kept in keeps {
            let mut tokens = text[p..p + T].to_vec();
            let right = kept.saturating_sub(off);
            for t in &mut tokens[right..] {
                *t = (*t + 1) % CONFIG.vocab as i32;
            }
            let rows = g.round_logits(&tokens, p).unwrap();
            for (row, step) in rows[..right].iter().zip(&steps[p - from..]) {
                worst = worst.max(apart(row, step));
            }
            p += kept;
        }
        worst
    };
    let (right, wrong) = (by_rounds(0), by_rounds(1));
    println!("MEASURE {what}: rounds within {right:e} of the steps, with others kept {wrong:e}");
    assert!(right < 0.05 && wrong > 4.0 * right, "{right:e}, {wrong:e}");
}
