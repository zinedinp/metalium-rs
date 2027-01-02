//! [`HybridCache`]: the fixed-shape state of a model whose layers are attention and DeltaNets.

use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Int, Tensor};

use super::config::Qwen35Config;
use super::delta_net::GatedDeltaNet;
use super::fixed::At;
use super::layer::{FixedAt, Padding, Refused};
use crate::generate::FixedShapeCache;
use crate::kv_cache::{Behind, CacheLayout, FixedCache};
use crate::rope::Rope;

/// Qwen3.5's state for fixed-shape steps ([`crate::generate::FixedShapeDecoder`]): a
/// [`FixedCache`] of the full-attention layers' keys and values, each DeltaNet's convolution
/// inputs (`[1, 1, conv_kernel - 1, conv_dim]`) and recurrent state (`[1, v_heads, k_dim, v_dim]`,
/// F32), and the rotary table the steps select their rows from.
///
/// Unlike keys and values, a recurrent state cannot be overwritten later, so a chunk's padding rows
/// must leave it as the prompt's last token did: their decay is 1 and their write strength 0, and
/// the carried convolution inputs are the ones that end at the prompt's last token ([`Padding`]).
/// A chunk from position 0 starts from zeros whatever the state held, as a prompt does.
#[derive(Clone, Debug)]
pub struct HybridCache<B: Backend> {
    /// The full-attention layers' keys and values, in layer order (`None` without any).
    pub(super) kv: Option<FixedCache<B>>,
    /// `[conv0, s0, conv1, s1, ...]`, in the DeltaNets' layer order.
    recurrent: Vec<Tensor<B, 4>>,
    pub(super) rope: Rope<B>,
    /// `0..max_len`: a chunk's rows, compared with its last.
    positions: Tensor<B, 1, Int>,
    /// [`GatedDeltaNet::qk_scale`]: a round's.
    qk_scale: Tensor<B, 1>,
    pub(super) max_len: usize,
    /// With a guesser ([`Qwen35::set_guesser`](super::Qwen35::set_guesser)).
    pub(super) guessing: Option<Guessing<B>>,
}

/// What rounds of guesses keep between passes.
#[derive(Clone, Debug)]
pub(super) struct Guessing<B: Backend> {
    /// The last held pass's updates, which the recurrent states do not have yet: a DeltaNet's each,
    /// `[1, 1, held_rows, GatedDeltaNet::held_width]`, F32.
    pub(super) held: Vec<Tensor<B, 4>>,
    /// The guesser's own keys and values, a row a position.
    pub(super) kv: FixedCache<B>,
    /// The normed states a guess is made from (`[1, 1, held_rows, hidden]`, F32): the rows of a held
    /// pass, or in each row a chunk's last token's, a step's one or the guesser's own last.
    pub(super) seen: Tensor<B, 4>,
    /// What a held pass's mask is made of, where it reads one tile row a head.
    behind: Option<Behind<B>>,
}

impl<B: Backend> Guessing<B> {
    fn state(&self) -> Vec<Tensor<B, 4>> {
        let mut state = self.held.clone();
        state.extend(self.kv.state());
        state.push(self.seen.clone());
        state
    }

    fn set_state(&mut self, mut state: Vec<Tensor<B, 4>>) {
        let seen = state.pop().expect("the states a guess is made from");
        let kv = state.split_off(self.held.len());
        for (new, old) in state.iter().zip(&self.held).chain([(&seen, &self.seen)]) {
            assert_eq!(new.dims(), old.dims(), "a round's state's shape");
        }
        self.kv.set_state(kv);
        (self.held, self.seen) = (state, seen);
    }
}

/// How a [`HybridCache`] keeps what it is made with.
pub(crate) struct Kept {
    /// The rotary table's dtype.
    pub(crate) table: DType,
    /// The keys' and values' dtype.
    pub(crate) kv: DType,
    /// The keys and values whole on every card of a tensor-parallel device
    /// ([`FixedCache::zeros_whole_in`]: a model whose attention such a device runs replicated), else
    /// placed by heads ([`FixedCache::zeros_in`]).
    pub(crate) whole: bool,
    /// The positions of the blocks attention past some length chooses its keys by, if it does: the
    /// cache is laid by them where it can be ([`CacheLayout::for_chosen_blocks`]), else as
    /// [`CacheLayout::for_heads`] says.
    pub(crate) blocks: Option<usize>,
}

impl<B: Backend> HybridCache<B> {
    /// The keys and values through `f` (a cache stored in another format: the same shapes).
    pub(super) fn map_kv(mut self, f: impl Fn(Tensor<B, 4>) -> Tensor<B, 4>) -> Self {
        self.kv = self.kv.map(|kv| kv.map_state(&f));
        self.guessing = self.guessing.map(|g| Guessing {
            kv: g.kv.map_state(&f),
            ..g
        });
        self
    }

    /// An empty cache for `max_len` positions of a model shaped as `cfg`, its DeltaNets'
    /// convolution inputs in `convs`' dtypes (one a DeltaNet, in layer order), the recurrent states
    /// in F32. `layers` are the layers the cache serves, all of the model's or a pipeline stage's.
    pub(crate) fn new(
        cfg: &Qwen35Config,
        layers: std::ops::Range<usize>,
        convs: impl Iterator<Item = DType>,
        max_len: usize,
        kept: Kept,
        device: &B::Device,
    ) -> Self {
        let Kept {
            table,
            kv,
            whole,
            blocks,
        } = kept;
        let full = layers.filter(|&i| cfg.is_full(i)).count();
        assert!(max_len >= cfg.conv_kernel, "a cache of {max_len} positions");
        let layout = match blocks {
            Some(block) => CacheLayout::for_chosen_blocks(cfg.kv_heads, cfg.head_dim, block),
            None => CacheLayout::for_heads(cfg.kv_heads, cfg.head_dim),
        };
        let kv = (full > 0).then(|| match whole {
            true => FixedCache::zeros_whole_in(full, layout, max_len, kv, device),
            false => FixedCache::zeros_in(full, layout, max_len, kv, device),
        });
        let recurrent = convs
            .flat_map(|conv| {
                [
                    Tensor::zeros([1, 1, cfg.conv_kernel - 1, cfg.conv_dim()], (device, conv)),
                    Tensor::zeros(
                        [1, cfg.linear_v_heads, cfg.linear_k_dim, cfg.linear_v_dim],
                        (device, DType::F32),
                    ),
                ]
            })
            .collect();
        HybridCache {
            kv,
            recurrent,
            rope: cfg.rope(0, max_len, table, device),
            positions: Tensor::arange(0..max_len as i64, device),
            qk_scale: GatedDeltaNet::<B>::qk_scale(cfg, device),
            max_len,
            guessing: None,
        }
    }

    /// The cache with room for rounds of `rows` tokens of a model shaped as `cfg` and the keys and values
    /// of its guesser, in `kv`, as [`Self::new`] laid its own.
    pub(super) fn with_rounds(
        mut self,
        cfg: &Qwen35Config,
        rows: usize,
        (kv, whole): (DType, bool),
    ) -> Self {
        let device = self.positions.device();
        let layout = CacheLayout::for_heads(cfg.kv_heads, cfg.head_dim);
        let zeros = |w: usize| Tensor::zeros([1, 1, rows, w], (&device, DType::F32));
        let held = |_| zeros(GatedDeltaNet::<B>::held_width(cfg));
        self.guessing = Some(Guessing {
            held: (0..self.recurrent.len() / 2).map(held).collect(),
            kv: match whole {
                true => FixedCache::zeros_whole_in(1, layout, self.max_len, kv, &device),
                false => FixedCache::zeros_in(1, layout, self.max_len, kv, &device),
            },
            seen: zeros(cfg.hidden),
            behind: super::attention::round_rows(cfg, rows, self.max_len)
                .map(|rows| Behind::new(rows, self.max_len, &device)),
        });
        self
    }

    /// The model's own state, a guesser's apart.
    pub(super) fn own_state(&self) -> Vec<Tensor<B, 4>> {
        let mut state = self
            .kv
            .as_ref()
            .map_or_else(Vec::new, super::super::kv_cache::FixedCache::state);
        state.extend(self.recurrent.iter().cloned());
        state
    }

    /// What every layer of a fixed-shape pass of `t` rows at `at`, attending to the first `len`
    /// positions, shares ([`FixedAt`]): where an attention layer writes and what it attends to,
    /// the rotary rows, and a chunk's padding. And the DeltaNets' states it starts from: zeros for
    /// a chunk from position 0, whatever the cache held. Without `masked` the write has no mask over
    /// the cache ([`FixedCache::step_write_rows`]): its layers choose what they read.
    pub(crate) fn fixed_at(
        &self,
        cfg: &Qwen35Config,
        at: &At<B>,
        t: usize,
        len: usize,
        masked: bool,
    ) -> (FixedAt<B>, Vec<Tensor<B, 4>>) {
        let rows = || self.positions.clone().narrow(0, 0, t);
        // Each token's position, where its keys and values go, and what each query attends to.
        // The mask is a row a position, `[1, 1, t, len]`: what the online attention reads, and what
        // QSA's skip is or-ed into; the composition repeats it over the groups itself
        // (`GatedAttention::forward_fixed`).
        let (own, attend) = match at {
            At::Step(position) => (
                position.clone(),
                self.kv.as_ref().map(|kv| match masked {
                    true => kv.step_write_within(position.clone(), len),
                    false => kv.step_write_rows(position.clone(), len),
                }),
            ),
            At::Chunk { start, .. } | At::Held { start, .. } => match &self.kv {
                Some(kv) => {
                    let (write, own) = match masked {
                        true => kv.chunk_write_within(start.clone(), t, len),
                        false => kv.chunk_write_rows(start.clone(), t, len),
                    };
                    let behind = self.guessing.as_ref().and_then(|g| g.behind.as_ref());
                    let write = match (at, behind) {
                        (At::Held { .. }, Some(behind)) => write.with_behind(start.clone(), behind),
                        _ => write,
                    };
                    (own, Some(write))
                }
                None => (start.clone().expand([t]) + rows(), None),
            },
        };
        // A padding row's rotary row is clamped into the table (its keys land past the prompt and
        // are overwritten before anything reads them).
        let rope = self.rope.at(own.clamp_max(self.max_len as i64 - 1));

        let mut recurrent = self.recurrent.clone();
        let padding = match at {
            At::Step(_) | At::Held { .. } => None,
            At::Chunk { start, last, mask } => {
                // A prompt's first chunk starts from zeros, whatever the state held.
                let fresh = start.clone().equal_elem(0).reshape([1, 1, 1, 1]);
                // Repeated over a state once a shape, not once a state: a 27B's 96 states have two. The
                // `or` makes the repeated flag a tensor of its own; a view of it would be made again by
                // every fill that reads it.
                let mut masks: Vec<Tensor<B, 4, Bool>> = Vec::new();
                for s in &mut recurrent {
                    let shape = s.dims();
                    let made = masks.iter().find(|m| m.dims() == shape).cloned();
                    let mask = made.unwrap_or_else(|| {
                        let repeated = fresh.clone().expand(shape);
                        masks.push(repeated.clone().bool_or(repeated));
                        masks[masks.len() - 1].clone()
                    });
                    *s = s.clone().mask_fill(mask, 0.0);
                }
                mask.then(|| self.padding_after(cfg, last, t))
            }
        };
        let at_all = FixedAt {
            attend,
            rope,
            padding,
        };

        (at_all, recurrent)
    }

    /// The rows of `t` after row `last` (`[1]`; -1: all of them) as padding.
    pub(crate) fn padding_after(
        &self,
        cfg: &Qwen35Config,
        last: &Tensor<B, 1, Int>,
        t: usize,
    ) -> Padding<B> {
        let rows = self.positions.clone().narrow(0, 0, t);
        Padding {
            rows: rows
                .greater(last.clone().expand([t]))
                .reshape([1, t, 1])
                .expand([1, t, cfg.linear_v_heads]),
            conv_rows: crate::short_conv::carry(&self.positions, last, cfg.conv_kernel - 1),
        }
    }

    /// Of the held pass of `t` tokens before one at `at`, those that were not kept; `None` with nothing of it
    /// pending.
    pub(crate) fn refused(&self, cfg: &Qwen35Config, at: &At<B>, t: usize) -> Option<Refused<B>> {
        let At::Held {
            kept: Some(kept), ..
        } = at
        else {
            return None;
        };
        let last = kept.clone().sub_scalar(1);
        let rows = Tensor::<B, 1, Int>::arange(0..32, &last.device());
        Some(Refused {
            rows: self.positions.clone().narrow(0, 0, t),
            conv_rows: crate::short_conv::carry(&self.positions, &last, cfg.conv_kernel - 1),
            tile: rows
                .reshape([32, 1])
                .expand([32, 32])
                .greater(last.clone().reshape([1, 1]).expand([32, 32])),
            last,
            qk_scale: self.qk_scale.clone(),
        })
    }

    /// The rotary table every position's rows are selected from.
    pub(crate) fn rope(&self) -> &Rope<B> {
        &self.rope
    }

    /// `0..max_len`, as indices.
    pub(crate) fn positions(&self) -> &Tensor<B, 1, Int> {
        &self.positions
    }

    pub fn kv(&self) -> Option<&FixedCache<B>> {
        self.kv.as_ref()
    }

    fn kv_tensors(&self) -> usize {
        self.kv.as_ref().map_or(0, |kv| 2 * kv.layers())
    }
}

impl<B: Backend> FixedShapeCache<B> for HybridCache<B> {
    fn max_len(&self) -> usize {
        self.max_len
    }

    /// The keys and values, `[k0, v0, ...]` of the attention layers, then
    /// [`HybridCache::recurrent`], then what rounds of guesses keep.
    fn state(&self) -> Vec<Tensor<B, 4>> {
        let mut state = self.own_state();
        state.extend(self.guessing.iter().flat_map(Guessing::state));
        state
    }

    fn set_state(&mut self, mut state: Vec<Tensor<B, 4>>) {
        if let Some(g) = &mut self.guessing {
            g.set_state(state.split_off(
                self.kv.as_ref().map_or(0, |kv| 2 * kv.layers()) + self.recurrent.len(),
            ));
        }
        let recurrent = state.split_off(self.kv_tensors());
        assert_eq!(
            recurrent.len(),
            self.recurrent.len(),
            "a state tensor a layer side"
        );
        for (new, old) in recurrent.iter().zip(&self.recurrent) {
            assert_eq!(new.dims(), old.dims(), "the recurrent state's shape");
        }
        self.recurrent = recurrent;
        if let Some(kv) = &mut self.kv {
            kv.set_state(state);
        }
    }

    /// The DeltaNets'.
    fn running(&self) -> Vec<usize> {
        let at = self.kv_tensors();
        (at..at + self.recurrent.len()).collect()
    }

    /// A round's updates and the states a guess is made from.
    fn passing(&self) -> Vec<usize> {
        let Some(g) = &self.guessing else {
            return Vec::new();
        };
        let held = self.kv_tensors() + self.recurrent.len();
        let seen = held + g.held.len() + 2 * g.kv.layers();
        (held..held + g.held.len()).chain([seen]).collect()
    }
}
