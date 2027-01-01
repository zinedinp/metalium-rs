//! One decoder layer ([`Layer`]) with its [`Mlp`], and what a fixed-shape pass shares among the layers.

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::activation::silu;
use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Tensor};

use super::attention::{GatedAttention, Reads};
use super::config::Qwen35Config;
use super::delta_net::GatedDeltaNet;
use super::projection::{concat, split_columns};
use super::LayerState;
use crate::kv_cache::FixedWrite;
use crate::nn::{linear, project_into, CenteredNorm};
use crate::rope::Rope;

#[derive(Module, Debug)]
pub struct Mlp<B: Backend> {
    gate_proj: Option<Linear<B>>,
    up_proj: Option<Linear<B>>,
    down_proj: Linear<B>,
    /// `gate|up` as one `[hidden, 2 ff]` matrix, the two then `None` ([`Qwen35::prepared`]).
    pub(super) gate_up: Option<Linear<B>>,
    /// The dtype its products read their activations in, rounded once where they are made;
    /// `None`: the stream's. [`Qwen35::set_operand`](super::Qwen35::set_operand). Not a parameter.
    #[module(skip)]
    pub(super) operand: Option<DType>,
}

/// One decoder layer: exactly one of `linear_attn` and `self_attn` is present
/// ([`Qwen35Config::is_full`]).
#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    pub(super) input_layernorm: CenteredNorm<B>,
    pub(super) linear_attn: Option<GatedDeltaNet<B>>,
    pub(super) self_attn: Option<GatedAttention<B>>,
    pub(super) post_attention_layernorm: CenteredNorm<B>,
    pub(super) mlp: Mlp<B>,
    /// The dtype its products read their activations in, rounded once where they are made;
    /// `None`: the stream's. [`Qwen35::set_operand`](super::Qwen35::set_operand). Not a parameter.
    #[module(skip)]
    pub(super) operand: Option<DType>,
}

impl<B: Backend> Mlp<B> {
    /// A SwiGLU MLP of inner width `ff`.
    pub(crate) fn new(hidden: usize, ff: usize, device: &B::Device) -> Self {
        Self {
            gate_proj: Some(linear(hidden, ff, device)),
            up_proj: Some(linear(hidden, ff, device)),
            down_proj: linear(ff, hidden, device),
            gate_up: None,
            operand: None,
        }
    }

    /// The output in `stream`, whatever `x` is in.
    pub(crate) fn forward(&self, x: Tensor<B, 3>, stream: DType) -> Tensor<B, 3> {
        let (gate, up) = match (&self.gate_up, &self.gate_proj, &self.up_proj) {
            (Some(gate_up), _, _) => {
                let y = project_into(x, gate_up, stream);
                let ff = y.dims()[2] / 2;
                let [gate, up] = split_columns(y, [0, ff]);
                (gate, up)
            }
            (None, Some(gate), Some(up)) => (
                project_into(x.clone(), gate, stream),
                project_into(x, up, stream),
            ),
            _ => unreachable!("the MLP's products, fused or apart"),
        };
        let hidden = match self.operand {
            // Rounded once where it is made (`burn_tt::silu_mul_as`).
            Some(dtype) if dtype != stream => burn_tt::silu_mul_as(&gate, &up, dtype)
                .unwrap_or_else(|| (silu(gate) * up).cast(dtype)),
            _ => silu(gate) * up,
        };
        project_into(hidden, &self.down_proj, stream)
    }

    /// `gate|up` as one product.
    pub(crate) fn fuse(&mut self) {
        if let (Some(gate), Some(up)) = (self.gate_proj.take(), self.up_proj.take()) {
            self.gate_up = Some(concat(&[gate, up]));
        }
    }
}

impl<B: Backend> Layer<B> {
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
        self.mlp.fuse();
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
            mlp: Mlp::new(cfg.hidden, cfg.ff, device),
            operand: None,
        }
    }

    /// Every product's activations read in `operand` ([`Qwen35::set_operand`](super::Qwen35::set_operand)).
    pub(super) fn set_operand(&mut self, operand: Option<DType>) {
        self.operand = operand;
        self.mlp.operand = operand;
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
        let x = x + mixed;
        let h = self
            .post_attention_layernorm
            .forward_as(x.clone(), self.operand);
        let stream = x.dtype();
        x + self.mlp.forward(h, stream)
    }

    /// [`Self::forward`] over a [`HybridCache`]: the layer's state tensors in (`state`, its two:
    /// keys and values, or convolution inputs `[1, 1, conv_kernel - 1, conv_dim]` and recurrent
    /// state), the output and the new state out.
    pub(super) fn forward_fixed(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        state: [Tensor<B, 4>; 2],
        at: &FixedAt<B>,
        fast: Fast,
    ) -> (Tensor<B, 3>, [Tensor<B, 4>; 2]) {
        let h = self.input_layernorm.forward_as(x.clone(), self.operand);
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
                let reads = Reads::Prefix(at.write().later());
                attn.forward_fixed(cfg, h, [a, b], at, reads, fast.online)
            }
            _ => unreachable!("a layer has one mixer"),
        };
        let x = x + mixed;
        let h = self
            .post_attention_layernorm
            .forward_as(x.clone(), self.operand);
        let stream = x.dtype();
        (x + self.mlp.forward(h, stream), state)
    }
}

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
    /// Every row a token.
    Tokens,
    /// Padding after the tokens.
    Padded(&'a Padding<B>),
    /// Tokens that may yet be refused: the state stays, the updates are returned.
    Held,
}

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
