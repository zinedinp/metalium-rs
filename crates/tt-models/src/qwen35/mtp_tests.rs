use burn_flex::{Flex, FlexDevice};

use super::mtp::{Mtp, GUESSES};
use super::tests::TINY;
use super::*;
use crate::generate::{greedy, FixedShapeCache, FixedShapeDecoder};
use crate::pipeline::{Chosen, Enter, StagedDecoder};

/// The tokens a round takes.
const T: usize = GUESSES + 1;
/// The cache's positions, and the rows of a chunk.
const LEN: usize = 64;
const C: usize = 16;

/// The token at position `p` of the sequence the passes are fed.
fn fed() -> Vec<i32> {
    (0..48).map(|i| (7 + 13 * i * i + 5 * i) % 64).collect()
}

fn at(p: usize) -> Tensor<Flex, 1, Int> {
    Tensor::from_ints([p as i32], &FlexDevice)
}

fn rows_of(model: &Qwen35<Flex>, tokens: &[i32], t: usize) -> Option<Tensor<Flex, 3>> {
    let rows = crate::generate::host_rows(model, &[], tokens, t)?;
    let of = [1, t, model.host_rows()];
    Some(Tensor::<Flex, 1>::from_floats(&rows[..], &FlexDevice).reshape(of))
}

fn bits(t: Tensor<Flex, 2>) -> Vec<u32> {
    let values = t.into_data().to_vec::<f32>().unwrap();
    values.into_iter().map(f32::to_bits).collect()
}

/// A model of [`TINY`]'s shape and the same one that guesses, their table on the host with `host`.
fn models(host: bool) -> [Qwen35<Flex>; 2] {
    let cfg = Qwen35Config {
        tied_head: false,
        ..TINY
    };
    let mut plain = Qwen35::<Flex>::new(&cfg, &FlexDevice);
    // A random parameter is made when it is first read: read here, so the clone has the same.
    let mut state = plain.state(4, DType::F32, &FlexDevice);
    plain.forward(ids(&[1, 2, 3], &FlexDevice), &mut state, DType::F32);
    if host {
        let table = plain.embed_table().into_data().to_vec::<f32>().unwrap();
        let path = std::env::temp_dir().join(format!("mtp-table-{}", std::process::id()));
        crate::host_embed::write_table(&path, "table", &table, cfg.vocab, cfg.hidden).unwrap();
        let table = HostEmbedding::from_shards(std::slice::from_ref(&path), &|n| n == "table");
        plain = plain.with_host_embedding(table.unwrap()).unwrap();
        std::fs::remove_file(path).unwrap();
    }
    let mut guessing = plain.clone();
    guessing.set_guesser(Mtp::new(&cfg, &FlexDevice).prepared(&cfg), GUESSES);
    [guessing, plain]
}

/// The guesses after `n` tokens of [`fed`], made from the whole sequence at once: the layer over every
/// position's state and the token after it, then once more on its own.
fn whole(model: &Qwen35<Flex>, n: usize) -> Vec<i32> {
    let (cfg, fed) = (model.config, fed());
    let mut cache = model.new_cache(LEN, &FlexDevice);
    let mut seen = Vec::new();
    for p in 0..n {
        let token = &fed[p..=p];
        let rows = rows_of(model, token, 1);
        let (_, state) = model.step_with(ids(token, &FlexDevice), at(p), rows, LEN, &cache);
        cache.set_state(state);
        let rows = cache.guessing.as_ref().unwrap().seen.clone();
        seen.push(rows.reshape([1, T, cfg.hidden]).narrow(1, 0, 1));
    }
    let mtp = model.guesser().unwrap();
    let mut kv: [_; 2] = model
        .new_cache(LEN, &FlexDevice)
        .guessing
        .unwrap()
        .kv
        .layer(0)
        .into();
    let (mut hidden, mut next) = (Tensor::cat(seen, 1), fed[1..=n].to_vec());
    let (mut p, mut out) = (0, Vec::new());
    for _ in 0..GUESSES {
        let t = next.len();
        let (pass, _) = cache.fixed_at(
            &cfg,
            &At::Held {
                start: at(p),
                kept: None,
            },
            t,
            LEN,
            true,
        );
        let (embedded, _) = model.entered(ids(&next, &FlexDevice), None, rows_of(model, &next, t));
        let (own, new) = mtp.forward_fixed(&cfg, [hidden, embedded], kv, &pass, model.fast());
        hidden = own.narrow(1, t - 1, 1);
        let guess = greedy(model.project_out(hidden.clone().reshape([1, cfg.hidden])));
        next = vec![guess.into_scalar()];
        out.push(next[0]);
        (kv, p) = (new, p + t);
    }
    out
}

/// The guesses after `n` tokens are fed, from the last pass's rows, of which the first was at `start`, as
/// a pipeline asks for them: one a pass of the guesser. `off`: from that many rows before the last.
fn guessed(
    model: &Qwen35<Flex>,
    cache: &mut HybridCache<Flex>,
    (start, n): (usize, usize),
    off: usize,
) -> Vec<i32> {
    let fed = fed();
    let (mut start, mut last) = (start, (n - 1 - start).saturating_sub(off));
    let (mut chosen, mut out) = (fed[start + 1..=n].to_vec(), Vec::new());
    for _ in 0..GUESSES {
        chosen.resize(T, 7);
        let from = Chosen {
            tokens: ids(&chosen, &FlexDevice),
            start: at(start),
            last: at(last),
            rows: rows_of(model, &chosen, T),
        };
        let (made, state) = model.guess(from, LEN, cache);
        cache.set_state(state);
        out.push(made[0].clone().into_scalar());
        (start, last) = (start + last + 1, 0);
        chosen = vec![out[out.len() - 1]];
    }
    out
}

/// A guesser kept up by prompt chunks and rounds guesses what it does given the whole sequence at once, and
/// the model's own logits are bit for bit those of the model without it, whether the embedding table is on
/// the card or on the host. The control: a guess from the row before.
#[test]
fn a_guesser_kept_up_by_passes_guesses_as_from_the_whole_sequence() {
    for host in [false, true] {
        let [model, mut plain] = models(host);
        // Rounds without a guesser, to compare with.
        plain.held_rows = T;
        let (right, all) = agreement(&model, &plain, 0);
        assert_eq!(
            right, all,
            "host {host}: guesses as from the whole sequence"
        );
        let (wrong, _) = agreement(&model, &plain, 1);
        assert!(
            wrong < all,
            "host {host}: {wrong} of {all} right from the row before"
        );
    }
}

/// A prompt of 21 in chunks of 16, then rounds that keep 1 to 3 tokens: how many of the guesses on the way
/// are [`whole`]'s, and of how many.
fn agreement(model: &Qwen35<Flex>, plain: &Qwen35<Flex>, off: usize) -> (usize, usize) {
    let (fed, dev) = (fed(), FlexDevice);
    let mut caches = [model, plain].map(|m| m.new_cache(LEN, &dev));
    let (mut right, mut all) = (0, 0);
    let mut check = |cache: &mut HybridCache<Flex>, start: usize, n: usize| {
        let same = guessed(model, cache, (start, n), off) == whole(model, n);
        (right, all) = (right + usize::from(same), all + 1);
    };
    let mut n = 0;
    for k in [C, 5] {
        let (mut chunk, mut next) = (fed[n..n + k].to_vec(), fed[n + 1..n + k].to_vec());
        let mut ahead = chunk.clone();
        if k == C {
            next.push(fed[n + C]);
            ahead.push(fed[n + C]);
        }
        chunk.resize(C, 0);
        next.resize(C, 0);
        let enter = || Enter::Tokens(ids(&chunk, &dev));
        let rows = rows_of(model, &ahead, C + 1);
        let of = [at(n), at(k - 1)];
        let (y, state) = model.chunk_before(enter(), of, ids(&next, &dev), rows, LEN, &caches[0]);
        caches[0].set_state(state);
        let rows = rows_of(plain, &fed[n..n + k], C);
        let (z, state) = plain.chunk_from(enter(), at(n), at(k - 1), rows, LEN, &caches[1]);
        caches[1].set_state(state);
        assert!(bits(y) == bits(z), "a chunk: the guesser moved the logits");
        n += k;
    }
    check(&mut caches[0], n - 1, n);
    let mut before = 0;
    for kept in [1usize, 3, 2, 3, 1, 2] {
        let mut tokens = fed[n..n + T].to_vec();
        for t in &mut tokens[kept..] {
            *t = (*t + 1) % 64;
        }
        let mut out = Vec::new();
        for (m, cache) in [model, plain].into_iter().zip(&mut caches) {
            let (rows, of) = (rows_of(m, &tokens, T), ids(&tokens, &dev));
            let (y, state) = m.round_with(of, at(n), at(before), rows, LEN, cache);
            cache.set_state(state);
            out.push(bits(y));
        }
        assert!(out[0] == out[1], "a round: the guesser moved the logits");
        check(&mut caches[0], n, n + kept);
        (n, before) = (n + kept, kept);
    }
    (right, all)
}

/// A round's logits, whatever the round before it kept, are those of a step a token.
#[test]
fn a_round_predicts_what_its_steps_do() {
    let [model, _] = models(false);
    let (fed, dev) = (fed(), FlexDevice);
    let [mut rounds, mut steps] = [(); 2].map(|()| model.new_cache(LEN, &dev));
    let step = |cache: &mut HybridCache<Flex>, p: usize, token: i32| {
        let (y, state) = model.step(ids(&[token], &dev), at(p), LEN, cache);
        cache.set_state(state);
        y.into_data().to_vec::<f32>().unwrap()
    };
    for cache in [&mut rounds, &mut steps] {
        step(cache, 0, fed[0]);
    }
    let (mut n, mut before) = (1, 0);
    for kept in [3usize, 1, 2, 3, 2] {
        let mut tokens = fed[n..n + T].to_vec();
        for t in &mut tokens[kept..] {
            *t = (*t + 1) % 64;
        }
        let of = ids(&tokens, &dev);
        let (y, state) = model.round_with(of, at(n), at(before), None, LEN, &rounds);
        rounds.set_state(state);
        let y = y.into_data().to_vec::<f32>().unwrap();
        for (i, row) in y.chunks(64).take(kept).enumerate() {
            let want = step(&mut steps, n + i, fed[n + i]);
            let worst = row.iter().zip(&want).map(|(a, b)| (a - b).abs());
            let worst = worst.fold(0f32, f32::max);
            assert!(worst < 1e-4, "token {}: {worst}", n + i);
        }
        (n, before) = (n + kept, kept);
    }
    // Settled, the recurrent states are the steps'.
    rounds.set_state(model.settled(at(before), &rounds));
    for i in rounds.running() {
        let [a, b] = [&rounds, &steps].map(|c| c.state()[i].clone());
        let worst: f32 = (a - b).abs().max().into_scalar();
        assert!(worst < 1e-4, "state {i}: {worst}");
    }
}
