//! [`Qwen35`] over a [`HybridCache`]: the chunk and the step that traces capture.

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};

use super::hybrid_cache::{HybridCache, Kept};
use super::Qwen35;
use crate::generate::{greedy, FixedShapeCache, FixedShapeDecoder};
use crate::pipeline::{Chosen, Enter, Guessed, StagedDecoder};

/// Where a fixed-shape pass's tokens are.
#[derive(Clone)]
pub(crate) enum At<B: Backend> {
    /// One token at this position (`[1]`).
    Step(Tensor<B, 1, Int>),
    /// A chunk from `start` (`[1]`) whose prompt ends at row `last` (`[1]`); with `mask` false, its
    /// padding rows run through the recurrence as tokens (wrong by construction: the negative
    /// control of [`Padding`](super::layer::Padding)).
    Chunk {
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        mask: bool,
    },
    /// Tokens from `start` (`[1]`, not 0) that may yet be refused
    /// ([`GatedDeltaNet::forward_held`](super::GatedDeltaNet::forward_held)). After a pass of such tokens
    /// whose updates the recurrent states do not have yet, `kept` (`[1]`, 0 to all) says how many of them
    /// those take first ([`GatedDeltaNet::forward_round`](super::GatedDeltaNet::forward_round)).
    Held {
        start: Tensor<B, 1, Int>,
        kept: Option<Tensor<B, 1, Int>>,
    },
}

impl<B: Backend> Qwen35<B> {
    /// An empty [`HybridCache`] for `max_len` positions: keys and values in `dtype` (laid out as
    /// [`CacheLayout::for_heads`](crate::kv_cache::CacheLayout::for_heads) says), the convolutions' inputs in their
    /// taps' dtype, the recurrent states in F32.
    pub fn hybrid_cache(&self, max_len: usize, dtype: DType, device: &B::Device) -> HybridCache<B> {
        self.hybrid_cache_as(max_len, dtype, dtype, device)
    }

    /// [`Self::hybrid_cache`] with the keys and values in `kv` and the rotary table in the
    /// stream's `dtype` (a BF16 cache beside an F32 stream: the performance contract's).
    pub fn hybrid_cache_as(
        &self,
        max_len: usize,
        dtype: DType,
        kv: DType,
        device: &B::Device,
    ) -> HybridCache<B> {
        self.hybrid_cache_kept(max_len, dtype, (kv, false), device)
    }

    /// [`Self::hybrid_cache_as`]. With `whole` the keys and values are neither placed by heads nor
    /// sent to the card: each goes there when it is first read.
    fn hybrid_cache_kept(
        &self,
        max_len: usize,
        dtype: DType,
        (kv, whole): (DType, bool),
        device: &B::Device,
    ) -> HybridCache<B> {
        let convs = self
            .layers
            .iter()
            .filter_map(|layer| layer.linear_attn.as_ref())
            .map(|net| net.conv1d.val().dtype());
        let cache = HybridCache::new(
            &self.config,
            0..self.config.layers,
            convs,
            max_len,
            Kept {
                table: dtype,
                kv,
                whole,
                blocks: None,
            },
            device,
        );
        match self.held_rows {
            0 => cache,
            rows => cache.with_rounds(&self.config, rows, (kv, whole)),
        }
    }

    /// One fixed-shape pass over `cache`: the embedded `x` (`[1, t, hidden]`) at `at`, attending
    /// to the cache's first `len` positions. The logits `[1, vocab]` of the step's token or the
    /// chunk's row `last` (a held pass's, `[t, vocab]`, of every token), and the new state. Each row's
    /// arithmetic is [`Self::forward`]'s.
    ///
    /// `next`: the embedding of the token after each row, a chunk's for the guesser, whose keys it writes.
    fn fixed(
        &self,
        mut x: Tensor<B, 3>,
        at: At<B>,
        next: Option<Tensor<B, 3>>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let cfg = &self.config;
        let [n, t, hidden] = x.dims();
        let max_len = cache.max_len;
        assert!(
            n == 1 && hidden == cfg.hidden && t <= len && len <= max_len,
            "{t} tokens attending to {len} of {max_len} positions"
        );
        let fast = self.fast();
        let dtype = cache.rope.tables().0.dtype();
        if x.dtype() != dtype {
            x = x.cast(dtype);
        }
        let (at_all, recurrent) = cache.fixed_at(cfg, &at, t, len, true);

        let kv = cache
            .kv
            .as_ref()
            .map_or_else(Vec::new, super::super::kv_cache::FixedCache::state);
        let holds = matches!(at, At::Held { .. });
        let refused = cache.refused(cfg, &at, self.held_rows);
        let rounds = refused.as_ref().and(cache.guessing.as_ref());
        let (mut kv_new, mut rec_new) = (Vec::with_capacity(kv.len()), Vec::new());
        let mut held = Vec::new();
        let (mut kv_at, mut rec_at) = (0, 0);
        let mut stream = match self.layers.first() {
            Some(first) => first.entered(x),
            None => [x.clone(), self.norm.forward(x)],
        };
        for (i, layer) in self.layers.iter().enumerate() {
            let next = self.layers.get(i + 1);
            let next = next.map_or((&self.norm, None), super::layer::Layer::entry);
            let (a, b) = if layer.self_attn.is_some() {
                kv_at += 2;
                (kv[kv_at - 2].clone(), kv[kv_at - 1].clone())
            } else {
                rec_at += 2;
                (recurrent[rec_at - 2].clone(), recurrent[rec_at - 1].clone())
            };
            if holds && layer.linear_attn.is_some() {
                let settling = rounds.map(|r| &r.held[held.len()]).zip(refused.as_ref());
                let (after, updates, state) =
                    layer.forward_held(cfg, stream, [a, b], settling, fast, next);
                stream = after;
                held.push(updates);
                rec_new.extend(state);
                continue;
            }
            let (after, [a, b]) = layer.forward_fixed(cfg, stream, [a, b], &at_all, fast, next);
            stream = after;
            if layer.self_attn.is_some() {
                kv_new.extend([a, b]);
            } else {
                rec_new.extend([a, b]);
            }
        }
        let [_, normed] = stream;
        let rows = normed.clone().reshape([t, hidden]);
        let row = match &at {
            At::Held { .. } | At::Step(_) => rows,
            At::Chunk { last, .. } => rows.select(0, last.clone()).reshape([1, hidden]),
        };
        let mut state = kv_new;
        state.extend(rec_new);
        if let Some(g) = &cache.guessing {
            state.extend(if holds { held } else { g.held.clone() });
            state.extend(match (self.guesser(), next) {
                (Some(mtp), Some(next)) => {
                    let next = next.cast(dtype);
                    mtp.keys(cfg, [normed, next], g.kv.layer(0).into(), &at_all)
                }
                _ => g.kv.layer(0).into(),
            });
            state.push(self.seen(row.clone()));
        }
        (self.project_out(row), state)
    }

    /// The states a guess is made from, of a held pass's rows or of a pass's one, which every row then is.
    fn seen(&self, rows: Tensor<B, 2>) -> Tensor<B, 4> {
        let [t, hidden] = rows.dims();
        let rows = match t {
            1 => rows.repeat_dim(0, self.held_rows),
            _ => rows,
        };
        rows.reshape([1, 1, self.held_rows, hidden])
    }

    /// `cache`'s state past the first `kept` (`[1]`, 0 to all) tokens of its last held pass, as
    /// [`Qwen4::settle_held`](crate::qwen4::model::Qwen4::settle_held): the recurrent states take those
    /// tokens' updates and no others'.
    fn settle_held(&self, kept: Tensor<B, 1, Int>, cache: &HybridCache<B>) -> Vec<Tensor<B, 4>> {
        let cfg = &self.config;
        let rounds = cache.guessing.as_ref();
        let rounds = rounds.expect("a cache with room for held updates");
        let refused = cache.padding_after(cfg, &kept.sub_scalar(1), self.held_rows);
        let mut state = cache.state();
        let running = cache.running();
        let nets = self.layers.iter().filter_map(|l| l.linear_attn.as_ref());
        let flat = |t: &Tensor<B, 4>| {
            let [_, _, rows, w] = t.dims();
            t.clone().reshape([1, rows, w])
        };
        for ((net, held), at) in nets.zip(&rounds.held).zip(running.chunks(2)) {
            let (mut conv, mut s) = (flat(&state[at[0]]), state[at[1]].clone());
            let blocks = self.fast().blocks;
            net.settle(cfg, flat(held), &refused, &mut conv, &mut s, blocks);
            state[at[0]] = conv.unsqueeze_dim::<4>(1);
            state[at[1]] = s;
        }
        state
    }

    /// The embeddings of a pass's tokens, and of the token after each where the pass is given them: from
    /// the host's `rows` where the table is there (the token after the last is then one row more).
    pub(super) fn entered(
        &self,
        tokens: Tensor<B, 2, Int>,
        next: Option<Tensor<B, 2, Int>>,
        rows: Option<Tensor<B, 3>>,
    ) -> (Tensor<B, 3>, Option<Tensor<B, 3>>) {
        let Some(rows) = rows else {
            return (self.embed(tokens), next.map(|next| self.embed(next)));
        };
        let rows = self.in_stream(rows);
        let [_, t] = tokens.dims();
        match next {
            Some(_) => {
                let of = |from: usize| rows.clone().narrow(1, from, t);
                (of(0), Some(of(1)))
            }
            None => (rows, None),
        }
    }

    /// [`crate::generate::FixedShapeDecoder::chunk`] with the padding rows run through the
    /// recurrence as tokens when `mask` is false: wrong by construction for a padded chunk, the
    /// negative control of the padding mask ([`UnmaskedPadding`]).
    fn fixed_chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
        mask: bool,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let x = self.embed(tokens);
        self.fixed(x, At::Chunk { start, last, mask }, None, len, cache)
    }
}

impl<B: Backend> FixedShapeDecoder<B> for Qwen35<B> {
    type Cache = HybridCache<B>;

    fn numerics(&self) -> Option<burn_tt::Numerics> {
        self.numerics
    }

    /// All that is skipped as no parameter. A model of random weights keeps none.
    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        (!self.files.is_empty()).then(|| burn_tt::snapshot::Identity {
            model: format!(
                "Qwen35 {:?} {:?} {:?} {:?} {:?} {:?} {:?} {}{}",
                self.config,
                self.numerics,
                self.stream,
                self.kv,
                self.kv_store,
                self.operand,
                self.fast(),
                self.setup,
                match self.guesses() {
                    0 => String::new(),
                    n => format!(" {n} guesses"),
                }
            ),
            files: self.files.clone(),
        })
    }

    /// A cache whose keys and values are in the contract's dtype ([`Qwen35::kv_dtype`]), its
    /// rotary table in the stream's.
    fn new_cache(&self, max_len: usize, device: &B::Device) -> HybridCache<B> {
        let (dtype, kv) = (self.stream_dtype(), self.kv_dtype());
        match &self.kv_store {
            // One tensor at a time: the card never holds more than one of them unpacked.
            Some(store) => self
                .hybrid_cache_kept(max_len, dtype, (kv, true), device)
                .map_kv(|t| store.store(t)),
            None => self.hybrid_cache_as(max_len, dtype, kv, device),
        }
    }

    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.fixed_chunk(tokens, start, last, len, cache, true)
    }

    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let x = self.embed(token);
        self.fixed(x, At::Step(position), None, len, cache)
    }

    /// The embedding rows, where the table is on the host ([`Qwen35::with_host_embedding`]).
    fn host_rows(&self) -> usize {
        self.host.as_ref().map_or(0, |table| table.hidden())
    }

    fn host_input(&self, _history: &[i32], tokens: &[i32]) -> Vec<f32> {
        let ids: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        let table = self.host.as_ref().expect("a table on the host");
        table.rows(&ids)
    }

    fn chunk_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let x = rows.map_or_else(|| self.embed(tokens), |rows| self.in_stream(rows));
        let mask = true;
        self.fixed(x, At::Chunk { start, last, mask }, None, len, cache)
    }

    fn step_with(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let x = rows.map_or_else(|| self.embed(token), |rows| self.in_stream(rows));
        self.fixed(x, At::Step(position), None, len, cache)
    }

    fn held_rows(&self) -> usize {
        self.held_rows
    }

    fn round_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        kept: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let (x, _) = self.entered(tokens, None, rows);
        let kept = Some(kept);
        self.fixed(x, At::Held { start, kept }, None, len, cache)
    }

    fn settled(&self, kept: Tensor<B, 1, Int>, cache: &HybridCache<B>) -> Vec<Tensor<B, 4>> {
        self.settle_held(kept, cache)
    }
}

/// The ids a whole model's pass enters with.
fn ids_of<B: Backend>(enter: Enter<B>) -> Tensor<B, 2, Int> {
    match enter {
        Enter::Tokens(tokens) => tokens,
        Enter::Streams(_) => unreachable!("Qwen3.5 is one stage"),
    }
}

/// The whole model as a pipeline's one stage, which is what runs rounds of guesses.
impl<B: Backend> StagedDecoder<B> for Qwen35<B> {
    fn ends(&self) -> [bool; 2] {
        [true, true]
    }

    fn width(&self) -> usize {
        self.config.hidden
    }

    fn chunk_from(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.chunk_with(ids_of(enter), start, last, rows, len, cache)
    }

    fn step_from(
        &self,
        enter: Enter<B>,
        position: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.step_with(ids_of(enter), position, rows, len, cache)
    }

    fn guesses(&self) -> usize {
        Qwen35::guesses(self)
    }

    fn guesses_at_once(&self) -> usize {
        1
    }

    fn guesses_from_rows(&self) -> bool {
        self.host.is_some()
    }

    fn chunk_before(
        &self,
        enter: Enter<B>,
        [start, last]: [Tensor<B, 1, Int>; 2],
        next: Tensor<B, 2, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let (x, next) = self.entered(ids_of(enter), Some(next), rows);
        let mask = true;
        self.fixed(x, At::Chunk { start, last, mask }, next, len, cache)
    }

    fn round_from(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        kept: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.round_with(ids_of(enter), start, kept, rows, len, cache)
    }

    /// The layer over the last pass's rows once, and in every row of [`Guessing::seen`] what it left in
    /// row `last`: the next guess's.
    ///
    /// [`Guessing::seen`]: super::hybrid_cache::Guessing
    fn guess(&self, chosen: Chosen<B>, len: usize, cache: &HybridCache<B>) -> Guessed<B> {
        let Chosen {
            tokens,
            start,
            last,
            rows,
        } = chosen;
        let cfg = &self.config;
        let (mtp, g) = self
            .guesser()
            .zip(cache.guessing.as_ref())
            .expect("a guesser");
        let (next, _) = self.entered(tokens, None, rows);
        let [_, t, hidden] = next.dims();
        let seen = g.seen.clone().reshape([1, t, hidden]);
        let (at, _) = cache.fixed_at(cfg, &At::Held { start, kept: None }, t, len, true);
        let next = next.cast(seen.dtype());
        let (own, kv) =
            mtp.forward_fixed(cfg, [seen, next], g.kv.layer(0).into(), &at, self.fast());
        let own = own.reshape([t, hidden]).select(0, last);
        let guess = greedy(self.project_out(own.clone()));
        let mut state = cache.own_state();
        state.extend(g.held.iter().cloned());
        state.extend(kv);
        state.push(self.seen(own));
        (vec![guess], state)
    }
}

/// A [`Qwen35`] whose chunks run their padding rows through the DeltaNets' recurrence and
/// convolution as if they were prompt tokens: what a hybrid cache without the padding mask would
/// compute, wrong by construction for a prompt that pads a chunk. The negative control of the mask
/// (`step263_qwen35_traced`).
#[doc(hidden)]
pub struct UnmaskedPadding<'a, B: Backend>(pub &'a Qwen35<B>);

impl<B: Backend> FixedShapeDecoder<B> for UnmaskedPadding<'_, B> {
    type Cache = HybridCache<B>;

    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        None
    }

    fn new_cache(&self, max_len: usize, device: &B::Device) -> HybridCache<B> {
        self.0.new_cache(max_len, device)
    }

    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.0.fixed_chunk(tokens, start, last, len, cache, false)
    }

    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.0.step(token, position, len, cache)
    }
}
