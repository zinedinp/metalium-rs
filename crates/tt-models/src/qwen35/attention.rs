//! The full-attention mixer ([`GatedAttention`]), eager and over a fixed-shape cache.

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Bool, DType, Int, Tensor};

use super::config::Qwen35Config;
use super::layer::FixedAt;
use super::projection::concat;
use crate::chosen_keys::{ChosenKeys, BY_ROW};
use crate::kv_cache::FixedWrite;
use crate::nn::{
    linear, project_into, read_to, repeat_kv, split_columns, write_at, CenteredNorm, KeyValues,
};
use crate::rope::Rope;

/// Full attention with q/k norms, partial rotary embeddings and a sigmoid output gate.
#[derive(Module, Debug)]
pub struct GatedAttention<B: Backend> {
    /// `[hidden, heads 2 head_dim]`: each head's query, then its gate.
    q_proj: Option<Linear<B>>,
    k_proj: Option<Linear<B>>,
    v_proj: Option<Linear<B>>,
    /// `q|k|v` as one `[hidden, 2 q + 2 kv]` matrix, the three then `None`
    /// ([`Qwen35::prepared`](super::Qwen35::prepared)).
    pub(super) qkv: Option<Linear<B>>,
    o_proj: Linear<B>,
    q_norm: CenteredNorm<B>,
    k_norm: CenteredNorm<B>,
    /// The dtype its products read their activations in, rounded once where they are made;
    /// `None`: the stream's. [`Qwen35::set_operand`](super::Qwen35::set_operand). Not a parameter.
    #[module(skip)]
    pub(super) operand: Option<DType>,
}

impl<B: Backend> GatedAttention<B> {
    pub(crate) fn new(cfg: &Qwen35Config, device: &B::Device) -> Self {
        let (h, q, kv) = (
            cfg.hidden,
            cfg.heads * cfg.head_dim,
            cfg.kv_heads * cfg.head_dim,
        );
        Self {
            q_proj: Some(linear(h, 2 * q, device)),
            k_proj: Some(linear(h, kv, device)),
            v_proj: Some(linear(h, kv, device)),
            qkv: None,
            o_proj: linear(q, h, device),
            operand: None,
            q_norm: CenteredNorm::new(cfg.head_dim, cfg.eps, device),
            k_norm: CenteredNorm::new(cfg.head_dim, cfg.eps, device),
        }
    }

    /// The three input projections as one not made yet, for a weight cache to fill.
    pub(super) fn join_shell(&mut self, cfg: &Qwen35Config, device: &B::Device) {
        let (q, kv) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
        (self.q_proj, self.k_proj, self.v_proj) = (None, None, None);
        self.qkv = Some(linear(cfg.hidden, 2 * q + 2 * kv, device));
    }

    /// What everything but the products' operands is in, for an input `x`.
    fn stream(&self, x: &Tensor<B, 3>) -> DType {
        match self.operand {
            Some(_) => DType::F32,
            None => x.dtype(),
        }
    }

    /// The gated context projected, rounded for the product where it is made.
    fn project_out(&self, context: Tensor<B, 3>) -> Tensor<B, 3> {
        let stream = context.dtype();
        let context = match self.operand {
            Some(dtype) if dtype != stream => context.cast(dtype),
            _ => context,
        };
        project_into(context, &self.o_proj, stream)
    }

    /// The queries with their gates, the keys and the values of `x`.
    fn project_in(&self, cfg: &Qwen35Config, x: Tensor<B, 3>) -> [Tensor<B, 3>; 3] {
        let stream = self.stream(&x);
        match (&self.qkv, &self.q_proj, &self.k_proj, &self.v_proj) {
            (Some(w), ..) => {
                let (q, kv) = (2 * cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
                split_columns(project_into(x, w, stream), [q, kv, kv])
            }
            (None, Some(q), Some(k), Some(v)) => [
                project_into(x.clone(), q, stream),
                project_into(x.clone(), k, stream),
                project_into(x, v, stream),
            ],
            _ => unreachable!("the attention's products, fused or apart"),
        }
    }

    /// The q/k norms' `1 + weight` made once, and `q|k|v` as one product
    /// ([`Qwen35::prepared`](super::Qwen35::prepared)).
    pub(crate) fn prepare(&mut self) {
        self.q_norm.shift();
        self.k_norm.shift();
        self.fuse();
    }

    fn fuse(&mut self) {
        if let (Some(q), Some(k), Some(v)) =
            (self.q_proj.take(), self.k_proj.take(), self.v_proj.take())
        {
            self.qkv = Some(concat(&[q, k, v]));
        }
    }

    /// `x` (`[1, t, heads, head_dim]`, transposed to `[1, heads, t, head_dim]`) with its first
    /// `rotary_dim` dimensions rotated.
    fn rotate(cfg: &Qwen35Config, x: Tensor<B, 4>, rope: &Rope<B>) -> Tensor<B, 4> {
        let [n, h, t, d] = x.dims();
        if cfg.rotary_dim == d {
            return rope.apply(x);
        }
        let rotated = rope.apply(x.clone().slice([0..n, 0..h, 0..t, 0..cfg.rotary_dim]));
        let passed = x.slice([0..n, 0..h, 0..t, cfg.rotary_dim..d]);
        Tensor::cat(vec![rotated, passed], 3)
    }

    /// The mixer's output `[1, t, hidden]` for the normed `x`, the step's keys and values written
    /// into `cache` at `start..start + t`. With `unselected` (`[t, start + t]`, every key a query of
    /// a sparse attention does not attend to, those after it too: Qwen4's QSA), the rest are summed in
    /// position order as the dense attention sums them.
    pub(crate) fn forward(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        rope: &Rope<B>,
        start: usize,
        cache: &mut KeyValues<B>,
        unselected: Option<Tensor<B, 2, Bool>>,
    ) -> Tensor<B, 3> {
        let [n, t, _] = x.dims();
        let (heads, kv_heads, d) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
        let [qg, k, v] = self.project_in(cfg, x);
        let qg = qg.reshape([n, t, heads, 2 * d]);
        let q = qg.clone().slice([0..n, 0..t, 0..heads, 0..d]);
        let gate = qg
            .slice([0..n, 0..t, 0..heads, d..2 * d])
            .reshape([n, t, heads * d]);
        let k = k.reshape([n, t, kv_heads, d]);
        let v = v.reshape([n, t, kv_heads, d]);
        let q = Self::rotate(cfg, self.q_norm.forward(q).swap_dims(1, 2), rope);
        let k = Self::rotate(cfg, self.k_norm.forward(k).swap_dims(1, 2), rope);
        let v = v.swap_dims(1, 2);

        let total = start + t;
        cache.k = write_at(&cache.k, start, k);
        cache.v = write_at(&cache.v, start, v);
        let groups = heads / kv_heads;
        let keys = repeat_kv(read_to(&cache.k, total), groups);
        let values = repeat_kv(read_to(&cache.v, total), groups);
        // A prompt attends causally to itself; one new token attends to everything cached.
        let (mask, is_causal) = match unselected {
            None => (None, t > 1),
            Some(mask) => (Some(mask.reshape([1, 1, t, total])), false),
        };
        let out = attention(
            q,
            keys,
            values,
            mask,
            None,
            AttentionModuleOptions {
                scale: None,
                softcap: None,
                is_causal,
            },
        );
        let context = out.swap_dims(1, 2).reshape([n, t, heads * d]);
        self.project_out(context * sigmoid(gate))
    }

    /// The layer's new keys and values with the projections `k` and `v` (`[n, t, kv_heads d]`)
    /// written: in the cache's dtype, rounded once here, after RoPE, where the cache is narrower than
    /// the stream (a BF16 cache, `Qwen35::for_inference`).
    fn written(
        &self,
        cfg: &Qwen35Config,
        [k, v]: [Tensor<B, 3>; 2],
        [cache_k, cache_v]: [Tensor<B, 4>; 2],
        at: &FixedAt<B>,
    ) -> [Tensor<B, 4>; 2] {
        let [n, t, _] = k.dims();
        let k = k.reshape([n, t, cfg.kv_heads, cfg.head_dim]);
        let v = v.reshape([n, t, cfg.kv_heads, cfg.head_dim]);
        let kv_dtype = cache_k.dtype();
        let in_cache = |t: Tensor<B, 4>| match t.dtype() == kv_dtype {
            true => t,
            false => t.cast(kv_dtype),
        };
        let k = Self::rotate(cfg, self.k_norm.forward(k).swap_dims(1, 2), &at.rope);
        let write = at.write();
        let (k, v) = (in_cache(k), in_cache(v.swap_dims(1, 2)));
        [write.write(cache_k, k), write.write(cache_v, v)]
    }

    /// [`Self::forward_fixed`]'s keys and values without its output.
    pub(crate) fn keys_fixed(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        cached: [Tensor<B, 4>; 2],
        at: &FixedAt<B>,
    ) -> [Tensor<B, 4>; 2] {
        let [_, k, v] = self.project_in(cfg, x);
        self.written(cfg, [k, v], cached, at)
    }

    /// [`Self::forward`] over a [`FixedCache`](crate::kv_cache::FixedCache) layer (`cached`, its keys and values as it
    /// stores them): the new ones written where `at` says, each query attending to the positions
    /// `reads` says, with each group of query heads folded into the rows, as
    /// `crate::llama::Layer::forward` does. The output and the layer's new keys and values.
    pub(crate) fn forward_fixed(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        cached: [Tensor<B, 4>; 2],
        at: &FixedAt<B>,
        reads: Reads<'_, B>,
        online: usize,
    ) -> (Tensor<B, 3>, [Tensor<B, 4>; 2]) {
        let write = at.write();
        let [n, t, _] = x.dims();
        let (heads, kv_heads, d) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
        let groups = heads / kv_heads;
        let [qg, k, v] = self.project_in(cfg, x);
        let qg = qg.reshape([n, t, heads, 2 * d]);
        let q = qg.clone().slice([0..n, 0..t, 0..heads, 0..d]);
        let gate = qg
            .slice([0..n, 0..t, 0..heads, d..2 * d])
            .reshape([n, t, heads * d]);
        let q = Self::rotate(cfg, self.q_norm.forward(q).swap_dims(1, 2), &at.rope);
        let new = self.written(cfg, [k, v], cached, at);
        let [new_k, new_v] = &new;
        let q = q.reshape([n, kv_heads, groups * t, d]);
        let out_of = |out: Tensor<B, 4>, gate: Tensor<B, 3>| {
            let context = out
                .reshape([n, heads, t, d])
                .swap_dims(1, 2)
                .reshape([n, t, heads * d]);
            self.project_out(context * sigmoid(gate))
        };
        // From `online` rows ([`ONLINE_ROWS`], `usize::MAX` for never), a chunk's rows (whole tile rows a
        // head) as one op on the card, its key blocks combined as they come
        // (`burn_tt::attention_online`, the performance contract; the cache read as it lies). `None`
        // (another backend, the reference contract, a shape it refuses, by name) composes.
        let scale = (d as f64).powf(-0.5);
        let in_one =
            |q: &Tensor<B, 4>, [k, v]: [&Tensor<B, 4>; 2], mask: &Tensor<B, 4, Bool>, rows| {
                let block = crate::attention_sinks::flash_block(mask.dims()[3]);
                // VERSUCH T12
                let block = match std::env::var("T12_LB") {
                    Ok(lb) if rows > 32 => lb.parse().unwrap(),
                    _ => block,
                };
                burn_tt::attention_online(q, k, v, mask, scale, block, rows)
            };
        let whole_rows = t >= online && t % 32 == 0;
        // The cache whole, where the pass attends to its first positions only: cutting a block-float
        // cache to them would copy them out as F32.
        let first = match &reads {
            Reads::Earlier => Some(Mask::Earlier(write)),
            Reads::Prefix(mask) => Some(Mask::Of(mask.clone())),
            Reads::Chosen(..) => None,
        };
        if let (Some(mask), true) = (&first, whole_rows) {
            let whole = [new_k, new_v].map(|cache| write.whole(cache));
            if let [Some(k), Some(v)] = &whole {
                if let Some(out) = in_one(&q, [k, v], &mask.by_token(), t) {
                    return (out_of(out, gate), new);
                }
            }
        }
        let (keys, values, mask) = match &reads {
            Reads::Earlier | Reads::Prefix(_) => (
                write.attended(new_k.clone()),
                write.attended(new_v.clone()),
                first.expect("a prefix's mask"),
            ),
            // The written cache's rows: a query's own block holds its own keys.
            Reads::Chosen(chosen, ids) if t == 1 => (
                chosen.gather(write.layout(), new_k.clone(), ids),
                chosen.gather(write.layout(), new_v.clone(), ids),
                Mask::Of(chosen.skip()),
            ),
            Reads::Chosen(chosen, ids) if t <= BY_ROW => {
                let out = chosen.attend_by_row(write.layout(), q, [new_k, new_v], ids);
                return (out_of(out, gate), new);
            }
            Reads::Chosen(chosen, ids) => {
                let kv = [new_k.clone(), new_v.clone()];
                let out = burn_tt::attention_chosen(q, kv, ids, chosen.skips(), scale);
                return (out_of(out, gate), new);
            }
        };
        let len = mask.keys();
        let fast = whole_rows
            .then(|| in_one(&q, [&keys, &values], &mask.by_token(), t))
            .flatten();
        // A step of one token or a few (`online` a tile row or less): a key/value head's query heads, a
        // row a token each, are the first rows of one tile row, so its keys are read once for all of them
        // and shared over the units.
        let fast = fast.or_else(|| {
            let rows = groups * t;
            if online > 32 || rows > 32 || len < ONLINE_STEP_KEYS {
                return None;
            }
            // The rows left of the tile row.
            let filled = |rows: usize| (rows < 32).then_some(32 - rows);
            let q_rows = match filled(rows) {
                Some(rest) => {
                    let rest = Tensor::zeros([n, kv_heads, rest, d], (&q.device(), q.dtype()));
                    Tensor::cat(vec![q.clone(), rest], 2)
                }
                None => q.clone(),
            };
            // One token's mask row is every row's; of several, each head's rows are the tokens'.
            let mask = match (t, filled(rows)) {
                (1, _) => mask.by_token(),
                (t, rest) => mask.by_head([groups, t], rest.unwrap_or(0)),
            };
            in_one(&q_rows, [&keys, &values], &mask, 32).map(|out| out.narrow(2, 0, rows))
        });
        let out = fast.unwrap_or_else(|| {
            // The mask over every folded row: a query head's `t` rows each, the same for each head.
            let mask = match mask.rows() {
                // A chunk's is too large to keep for the layers after.
                rows if rows == t && groups > 1 && t > 32 => {
                    Mask::Of(mask.by_token()).by_head([groups, t], 0)
                }
                rows if rows == t && groups > 1 && t > 1 => mask.by_head([groups, t], 0),
                _ => mask.by_token(),
            };
            crate::chosen_keys::composed(q, keys, values, mask)
        });
        (out_of(out, gate), new)
    }
}

/// What of a layer's written cache a fixed-shape pass's queries attend to.
pub(crate) enum Reads<'a, B: Backend> {
    /// The positions the write reads, each query's up to its own.
    Earlier,
    /// The positions the write reads but those the mask (`[1, 1, groups t, len]`, or
    /// `[1, 1, 1, len]` for one token) sets.
    Prefix(Tensor<B, 4, Bool>),
    /// Each query's chosen blocks, by their ids ([`ChosenKeys::choose`]): a step's one query's
    /// gathered, a chunk's each read by the attention itself (`burn_tt::attention_chosen`, a cache
    /// laid by block).
    Chosen(&'a ChosenKeys<B>, Tensor<B, 2, Int>),
}

/// A pass's mask: its write's, or a layer's own.
enum Mask<'a, B: Backend> {
    /// The write's: folded as asked once, and the same for every layer.
    Earlier(&'a FixedWrite<B>),
    /// As [`Reads::Prefix`]'s.
    Of(Tensor<B, 4, Bool>),
}

impl<B: Backend> Mask<'_, B> {
    fn rows(&self) -> usize {
        match self {
            Mask::Earlier(write) => write.later_than().queries(),
            Mask::Of(mask) => mask.dims()[2],
        }
    }

    fn keys(&self) -> usize {
        match self {
            Mask::Earlier(write) => write.len(),
            Mask::Of(mask) => mask.dims()[3],
        }
    }

    /// A row a token.
    fn by_token(&self) -> Tensor<B, 4, Bool> {
        match self {
            Mask::Earlier(write) => write.later(),
            Mask::Of(mask) => mask.clone(),
        }
    }

    /// The `tokens` rows once for each of `heads`, then `rest` rows more as the first.
    fn by_head(&self, [heads, tokens]: [usize; 2], rest: usize) -> Tensor<B, 4, Bool> {
        match self {
            Mask::Earlier(write) => write.later_than().by(&token_by_row([heads, tokens], rest)),
            Mask::Of(mask) => {
                let all = mask.clone().repeat_dim(2, heads);
                match rest {
                    0 => all,
                    _ => {
                        let first = mask.clone().narrow(2, 0, 1).repeat_dim(2, rest);
                        Tensor::cat(vec![all, first], 2)
                    }
                }
            }
        }
    }
}

/// The token each row is of where `tokens` rows a head lie one after another for each of `heads`, then `rest` rows
/// more as the first.
fn token_by_row([heads, tokens]: [usize; 2], rest: usize) -> Vec<usize> {
    let rows = (0..heads * tokens).map(|row| row % tokens);
    rows.chain(std::iter::repeat_n(0, rest)).collect()
}

/// [`token_by_row`] of a round of `tokens` over `len` positions, where it is attended as one tile row a
/// key/value head ([`GatedAttention::forward_fixed`]).
pub(super) fn round_rows(cfg: &Qwen35Config, tokens: usize, len: usize) -> Option<Vec<usize>> {
    let heads = cfg.heads / cfg.kv_heads;
    let rows = heads * tokens;
    (tokens > 1 && rows <= 32 && len >= ONLINE_STEP_KEYS)
        .then(|| token_by_row([heads, tokens], 32 - rows))
}

/// The fewest chunk rows a head [`GatedAttention::forward_fixed`] runs as the online attention
/// (`burn_tt::attention_online`): its chains, a key/value head's tile row of positions for two query
/// heads each, are `kv t / 32 groups / 2`, at Qwen4's heads `t / 4`: 128 at 512 rows, about the
/// grid's units. Fewer leave units idle while each chain walks every block (the screen measured
/// 1,024 rows, 256 chains: 16.66 ms against composed 19.72, `1797882482`); a shorter chunk composes.
pub(crate) const ONLINE_ROWS: usize = 512;

/// The fewest keys a decode step or a round of guesses attends to as the online attention, where a model
/// runs it for every chunk (`WeightOptions::online_attention`). A 27B's step, composed against online: 80.8 and
/// 87.2 ms at 8,192 keys, 91.9 and 92.2 at 32,768, 108 and 98.5 at 65,536, 215 and 112 at 131,072.
/// From 32,768 its traces are the smaller ones too.
pub(crate) const ONLINE_STEP_KEYS: usize = 32_768;
