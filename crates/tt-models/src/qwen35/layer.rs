//! One decoder layer ([`Layer`]) with its feed-forward, and what a fixed-shape pass shares among the layers.

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::activation::silu;
use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Int, Tensor};

use super::attention::{GatedAttention, Reads};
use super::config::Qwen35Config;
use super::delta_net::GatedDeltaNet;
use super::projection::concat;
use super::LayerState;
use crate::kv_cache::FixedWrite;
use crate::nn::{linear, project_into, CenteredNorm, JoinableMlp};
use crate::rope::Rope;

/// One decoder layer: exactly one of `linear_attn` and `self_attn` is present
/// ([`Qwen35Config::is_full`]).
#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    pub(super) input_layernorm: CenteredNorm<B>,
    pub(super) linear_attn: Option<GatedDeltaNet<B>>,
    pub(super) self_attn: Option<GatedAttention<B>>,
    pub(super) post_attention_layernorm: CenteredNorm<B>,
    pub(super) mlp: JoinableMlp<B>,
    /// The dtype its products read their activations in, rounded once where they are made;
    /// `None`: the stream's. [`Qwen35::set_operand`](super::Qwen35::set_operand). Not a parameter.
    #[module(skip)]
    pub(super) operand: Option<DType>,
}

/// `mlp`'s `gate|up` as one product.
pub(super) fn join<B: Backend>(mlp: &mut JoinableMlp<B>) {
    if let (Some(gate), Some(up)) = (mlp.gate_proj.take(), mlp.up_proj.take()) {
        mlp.gate_up = Some(concat(&[gate, up]));
    }
}

impl<B: Backend> Layer<B> {
    /// The feed-forward of `x`, its output in `stream`, whatever `x` is in: its products read
    /// [`Self::operand`](Layer)'s dtype, `silu(gate) up` rounded once where it is made.
    fn feed_forward(&self, x: Tensor<B, 3>, stream: DType) -> Tensor<B, 3> {
        let product = |x, w: &Linear<B>| project_into(x, w, stream);
        let [gate, up] = self.mlp.gate_and_up(x, product);
        let hidden = match self.operand {
            Some(dtype) if dtype != stream => burn_tt::silu_mul_as(&gate, &up, dtype)
                .unwrap_or_else(|| (silu(gate) * up).cast(dtype)),
            _ => silu(gate) * up,
        };
        product(hidden, &self.mlp.down_proj)
    }

    /// [`Qwen35::prepared`] for this layer alone: the same arithmetic, one layer at a time.
    ///
    /// [`Qwen35::prepared`]: super::Qwen35::prepared
    pub(super) fn prepare(&mut self, cfg: &Qwen35Config) {
        self.input_layernorm.shift();
        self.post_attention_layernorm.shift();
        if let Some(attn) = &mut self.self_attn {
            attn.prepare();
        }
        if let Some(net) = &mut self.linear_attn {
            net.prepare(cfg);
        }
        join(&mut self.mlp);
    }

    /// A prepared layer whose matrices are not made yet (each its initialiser's, on first use): what
    /// a weight cache fills by name.
    pub(super) fn prepared_shell(cfg: &Qwen35Config, index: usize, device: &B::Device) -> Self {
        let mut layer = Self::new(cfg, index, device);
        if let Some(attn) = &mut layer.self_attn {
            attn.join_shell(cfg, device);
        }
        if let Some(net) = &mut layer.linear_attn {
            net.join_shell(cfg, device);
        }
        layer.mlp.gate_proj = None;
        layer.mlp.up_proj = None;
        layer.mlp.gate_up = Some(linear(cfg.hidden, 2 * cfg.ff, device));
        layer.prepare(cfg);
        layer
    }

    pub(super) fn new(cfg: &Qwen35Config, index: usize, device: &B::Device) -> Self {
        let full = cfg.is_full(index);
        Self {
            input_layernorm: CenteredNorm::new(cfg.hidden, cfg.eps, device),
            linear_attn: (!full).then(|| GatedDeltaNet::new(cfg, device)),
            self_attn: full.then(|| GatedAttention::new(cfg, device)),
            post_attention_layernorm: CenteredNorm::new(cfg.hidden, cfg.eps, device),
            mlp: JoinableMlp::new(cfg.hidden, cfg.ff, device),
            operand: None,
        }
    }

    /// Every product's activations read in `operand` ([`Qwen35::set_operand`](super::Qwen35::set_operand)).
    pub(super) fn set_operand(&mut self, operand: Option<DType>) {
        self.operand = operand;
        if let Some(net) = &mut self.linear_attn {
            net.operand = operand;
        }
        if let Some(attn) = &mut self.self_attn {
            attn.operand = operand;
        }
    }

    pub(super) fn forward(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        rope: &Rope<B>,
        start: usize,
        state: &mut LayerState<B>,
    ) -> Tensor<B, 3> {
        let h = self.input_layernorm.forward_as(x.clone(), self.operand);
        let mixed = match (state, &self.linear_attn, &self.self_attn) {
            (LayerState::Recurrent { conv, s }, Some(net), None) => {
                net.forward(cfg, h, conv, s, None, false)
            }
            (LayerState::Attention(kv), None, Some(attn)) => {
                attn.forward(cfg, h, rope, start, kv, None)
            }
            _ => unreachable!("a layer's state is of its mixer's kind"),
        };
        let (x, ff) = self.mixed(x, mixed);
        x + ff
    }

    /// What [`Self::forward_fixed`] and [`Self::forward_held`] end a layer with for the one after it: its norm,
    /// and the dtype its products read.
    pub(super) fn entry(&self) -> Next<'_, B> {
        (&self.input_layernorm, self.operand)
    }

    /// The stream `x` and it normed for this layer.
    pub(super) fn entered(&self, x: Tensor<B, 3>) -> Entered<B> {
        let h = self.input_layernorm.forward_as(x.clone(), self.operand);
        [x, h]
    }

    /// [`Self::forward`] over a [`HybridCache`](super::HybridCache): the layer's state tensors in (`state`, its two:
    /// keys and values, or convolution inputs `[1, 1, conv_kernel - 1, conv_dim]` and recurrent
    /// state), the output and the new state out.
    pub(super) fn forward_fixed(
        &self,
        cfg: &Qwen35Config,
        [x, h]: Entered<B>,
        state: [Tensor<B, 4>; 2],
        at: &FixedAt<B>,
        fast: Fast,
        next: Next<'_, B>,
    ) -> (Entered<B>, [Tensor<B, 4>; 2]) {
        let [a, b] = state;
        let (mixed, state) = match (&self.linear_attn, &self.self_attn) {
            (Some(net), None) => {
                let [_, _, past, c] = a.dims();
                let mut conv = a.reshape([1, past, c]);
                let mut s = b;
                let y = net.forward(cfg, h, &mut conv, &mut s, at.padding.as_ref(), fast.blocks);
                (y, [conv.reshape([1, 1, past, c]), s])
            }
            (None, Some(attn)) => {
                attn.forward_fixed(cfg, h, [a, b], at, Reads::Earlier, fast.online)
            }
            _ => unreachable!("a layer has one mixer"),
        };
        let (x, ff) = self.mixed(x, mixed);
        (next.0.after_sum(x, ff, next.1), state)
    }

    /// [`Self::forward_fixed`] of tokens that may yet be refused, for a DeltaNet's layer: the output, and
    /// what the tokens would do to its `state`, which stays ([`GatedDeltaNet::forward_held`]) but takes
    /// what the round before, `settling`, kept.
    pub(super) fn forward_held(
        &self,
        cfg: &Qwen35Config,
        [x, h]: Entered<B>,
        [conv, mut s]: [Tensor<B, 4>; 2],
        settling: Option<Settling<'_, B>>,
        fast: Fast,
        next: Next<'_, B>,
    ) -> (Entered<B>, Tensor<B, 4>, [Tensor<B, 4>; 2]) {
        let net = self.linear_attn.as_ref().expect("a DeltaNet");
        let [_, _, past, c] = conv.dims();
        let mut conv = conv.reshape([1, past, c]);
        let (mixed, held) = match settling {
            Some((held, refused)) => {
                let [_, _, t, w] = held.dims();
                let held = held.clone().reshape([1, t, w]);
                net.forward_round(cfg, h, &mut conv, &mut s, (held, refused), fast.blocks)
            }
            None => net.forward_held(cfg, h, &conv, &s, fast.blocks),
        };
        let state = [conv.reshape([1, 1, past, c]), s];
        let (x, ff) = self.mixed(x, mixed);
        let after = next.0.after_sum(x, ff, next.1);
        (after, held.unsqueeze_dim::<4>(1), state)
    }

    /// The layer's two last terms, the stream after it their sum: `x` and its mixer's output `mixed`, and the
    /// feed-forward of them.
    fn mixed(&self, x: Tensor<B, 3>, mixed: Tensor<B, 3>) -> (Tensor<B, 3>, Tensor<B, 3>) {
        let stream = x.dtype();
        let norm = &self.post_attention_layernorm;
        let [x, h] = norm.after_sum(x, mixed, self.operand);
        (x, self.feed_forward(h, stream))
    }
}

/// The stream before a layer, and it normed for the layer.
pub(super) type Entered<B> = [Tensor<B, 3>; 2];

/// The norm the stream after a layer goes through next, and the dtype it is rounded to ([`CenteredNorm::after_sum`]).
pub(super) type Next<'a, B> = (&'a CenteredNorm<B>, Option<DType>);

/// Which of a chunk's forms that round in another order than the token-by-token pass may run (the
/// performance contract's).
#[derive(Clone, Copy, Debug)]
pub(super) struct Fast {
    /// The delta rule chunkwise ([`GatedDeltaNet::forward`]'s `blocks`).
    pub(super) blocks: bool,
    /// The fewest rows attended as the online attention ([`GatedAttention::forward_fixed`]).
    pub(super) online: usize,
}

/// What a DeltaNet's pass leaves in its state ([`GatedDeltaNet::pass`]).
#[derive(Clone, Copy)]
pub(super) enum Rows<'a, B: Backend> {
    /// Tokens that may yet be refused, after those of a round before (`[1, t, held_width]`) whose kept
    /// ones the state takes first.
    Round(&'a Tensor<B, 3>, &'a Refused<B>),
    /// Every row a token.
    Tokens,
    /// Padding after the tokens.
    Padded(&'a Padding<B>),
    /// Tokens that may yet be refused: the state stays, the updates are returned.
    Held,
}

/// A round's tokens that were not kept, for the DeltaNets that settle it ([`GatedDeltaNet::forward_round`]).
pub(crate) struct Refused<B: Backend> {
    /// The round's rows (`[t]`), and the last one kept (`[1]`, -1 for none).
    pub(super) rows: Tensor<B, 1, Int>,
    pub(super) last: Tensor<B, 1, Int>,
    /// As [`Padding`]'s.
    pub(super) conv_rows: crate::short_conv::Carry<B>,
    /// `[32, 32]`: set in the rows past the last kept.
    pub(super) tile: Tensor<B, 2, Bool>,
    /// [`GatedDeltaNet::qk_scale`], every DeltaNet's.
    pub(super) qk_scale: Tensor<B, 1>,
}

impl<B: Backend> Refused<B> {
    /// They as padding after the kept ones.
    pub(super) fn padding(&self, cfg: &Qwen35Config) -> Padding<B> {
        let [t] = self.rows.dims();
        let past = self.rows.clone().greater(self.last.clone().expand([t]));
        Padding {
            rows: past.reshape([1, t, 1]).expand([1, t, cfg.linear_v_heads]),
            conv_rows: self.conv_rows.clone(),
        }
    }
}

/// A round before, for a DeltaNet to settle: its tokens' updates (`[1, 1, t, held_width]`), and which of
/// them were refused.
pub(super) type Settling<'a, B> = (&'a Tensor<B, 4>, &'a Refused<B>);

/// A padded chunk's rows past the prompt, for a DeltaNet ([`GatedDeltaNet::forward`]).
#[derive(Clone, Debug)]
pub(crate) struct Padding<B: Backend> {
    /// `[1, c, v_heads]`: set on the rows past the prompt's last.
    pub(super) rows: Tensor<B, 3, Bool>,
    /// The `conv_kernel - 1` rows of `[carried inputs, chunk]` that end at the prompt's last token,
    /// and their reads, made once a chunk for every DeltaNet layer.
    pub(super) conv_rows: crate::short_conv::Carry<B>,
}

/// What every layer of a fixed-shape step shares: where an attention layer writes and what it
/// attends to, the rotary rows of the step's positions, and a chunk's padding.
pub(crate) struct FixedAt<B: Backend> {
    /// Where the keys and values go, and that write's mask, a row a position (`[1, 1, t, len]`),
    /// but where the pass asked for none (`None` for a model without attention layers).
    pub(crate) attend: Option<FixedWrite<B>>,
    pub(crate) rope: Rope<B>,
    pub(crate) padding: Option<Padding<B>>,
}

impl<B: Backend> FixedAt<B> {
    /// Where an attention layer's keys and values go.
    pub(crate) fn write(&self) -> &FixedWrite<B> {
        let write = self.attend.as_ref();
        write.expect("a write for an attention layer")
    }
}
