//! The Qwen3.5 text model: a decoder whose layers alternate two token mixers. Most layers are a
//! **Gated DeltaNet** (linear attention): a short causal convolution, then a recurrent state per
//! head, `[k_dim, v_dim]`, decayed and corrected by the delta rule at every token, so a layer
//! carries a fixed-size state rather than a cache that grows with the sequence. Every
//! [`Qwen35Config::full_every`]th layer is full softmax attention with q/k RMSNorm, rotary
//! embeddings on part of each head, and a sigmoid **output gate** that the query projection
//! computes beside the queries. The MLP is SwiGLU. `Qwen/Qwen3.5-4B` ([`QWEN3_5_4B`]) is the
//! checkpoint the gates load; the code is the architecture's, which the MOSS-Image text encoder
//! shares at another width.
//!
//! The reference is HuggingFace `transformers`' `modeling_qwen3_5.py` (5.19.0), and these are its
//! details the configuration does not state:
//!
//! * The layer norms are zero-centred: the scale is `1 + weight`, applied in F32
//!   ([`CenteredNorm`]). The DeltaNet's output norm is not: its scale is `weight`, and its result
//!   is gated by `silu(z)` ([`GatedNorm`]).
//! * `q_proj` emits `2 head_dim` per head, the query then the gate, interleaved by head.
//! * The rotary embedding is multimodal (mRoPE), but for text the three position streams are equal,
//!   so it is the ordinary rotate-half embedding over the first `rotary_dim` of each head's
//!   dimensions with frequencies `theta^(-2i / rotary_dim)`, the rest passing through.
//! * The DeltaNet's queries and keys are L2-normalised in F32 (`x rsqrt(sum x^2 + 1e-6)`), the
//!   queries then scaled by `k_dim^-0.5`. The decay is `g = -exp(A_log) softplus(a + dt_bias)`
//!   (log space) and the write strength `beta = sigmoid(b)`. Per token, per head:
//!   `S <- exp(g) S`, `S <- S + k (beta (v - k^T S))^T`, `o = q^T S`. The state is F32
//!   (`mamba_ssm_dtype`).
//! * The key heads are repeated (`repeat_interleave`) to the value heads' count.
//!
//! The recurrence is computed a token at a time, for a prompt as for a decode step. The reference
//! computes a prompt in chunks of 64 (the WY form, `torch_chunk_gated_delta_rule`), which is the
//! same function summed in another order.
//!
//! Text only: the checkpoint's vision tower (`model.visual.*`) is left in the file, by name
//! ([`Qwen35::pretrained`]), and its multi-token-prediction head (`mtp.*`) is loaded apart ([`mtp`]).

mod attention;
mod config;
mod delta_net;
mod delta_rule;
mod fixed;
mod hybrid_cache;
mod kv_store;
mod layer;
mod loader;
pub mod mtp;
mod norm;
mod projection;
mod streamed;

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor, TensorData};

use crate::generate::{eager, EagerDecoder, Generation};
use crate::host_embed::HostEmbedding;
use crate::llama::Precision;
use crate::load::LoadError;
use crate::nn::{linear, CenteredNorm, KeyValues};

pub use attention::GatedAttention;
pub(crate) use attention::{Reads, ONLINE_ROWS};
pub use config::{GateActivation, Qwen35Config, MOSS_TEXT_ENCODER, QWEN3_5_4B};
pub use delta_net::GatedDeltaNet;
pub use delta_rule::{
    delta_blocks_composed, delta_blocks_wide, delta_rule_blocks, delta_rule_chunkwise,
    delta_rule_chunkwise_with, delta_rule_composed, delta_wy_wide, unit_lower_inverse, DeltaBlocks,
    DeltaTokens, DELTA_BLOCK_ROWS, GROUPED_NORM_ROWS, POWER_BLOCK,
};
pub(crate) use fixed::At;
pub use fixed::UnmaskedPadding;
pub use hybrid_cache::HybridCache;
pub(crate) use hybrid_cache::Kept;
use layer::Fast;
pub use layer::Layer;
pub(crate) use layer::{FixedAt, Refused};
pub use norm::GatedNorm;
pub use streamed::{guesser_cache, is_embed_table};

/// What one layer keeps between steps.
#[derive(Clone, Debug)]
pub enum LayerState<B: Backend> {
    /// Full attention: keys and values, `[1, kv_heads, max_len, head_dim]`, filled front to back.
    Attention(KeyValues<B>),
    /// A DeltaNet: the convolution's last `conv_kernel - 1` inputs, `[1, conv_kernel - 1,
    /// conv_dim]` (zeros before the first token), and the recurrent state, `[1, v_heads, k_dim,
    /// v_dim]`, F32.
    Recurrent { conv: Tensor<B, 3>, s: Tensor<B, 4> },
}

/// The state of every layer after the positions a model has seen.
pub struct State<B: Backend> {
    layers: Vec<LayerState<B>>,
    len: usize,
    max_len: usize,
}

impl<B: Backend> State<B> {
    /// Positions already seen.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn layers(&self) -> &[LayerState<B>] {
        &self.layers
    }
}

/// The Qwen3.5 text model.
#[derive(Module, Debug)]
pub struct Qwen35<B: Backend> {
    /// The embedding table, `None` when it is kept on the host (`host`).
    embed_tokens: Option<Embedding<B>>,
    layers: Vec<Layer<B>>,
    norm: CenteredNorm<B>,
    /// The output projection, absent when it is the embedding table ([`Qwen35Config::tied_head`]).
    lm_head: Option<Linear<B>>,
    /// Not a parameter: the module derive skips it.
    config: Qwen35Config,
    /// The numeric contract the model was made for ([`Qwen35::for_inference`]), or `None`. Not a
    /// parameter.
    numerics: Option<burn_tt::Numerics>,
    /// The residual stream's dtype where it is not the embedding table's ([`Qwen35::for_inference`]
    /// keeps the stream F32 and stores the table BF16): the looked-up rows are widened to it
    /// (exactly), and the cache is made in it. `None`: the table's. Not a parameter.
    stream: Option<DType>,
    /// The full-attention layers' KV cache dtype where it is not the stream's: BF16 under the
    /// performance contract ([`Qwen35::for_inference`], as `Llama`'s). Not a parameter.
    kv: Option<DType>,
    /// What it was loaded from ([`burn_tt::snapshot::files`]); empty where that is not known, and it keeps no
    /// trace snapshot then.
    #[module(skip)]
    files: String,
    /// What else than the configuration and the files the weights follow from (their plan, where the
    /// embedding table is): part of [`FixedShapeDecoder::snapshot_identity`].
    #[module(skip)]
    setup: String,
    /// The embedding table in host memory ([`crate::quant::WeightOptions::host_embedding`]):
    /// `embed_tokens` is then `None`. Not a parameter.
    host: Option<std::sync::Arc<HostEmbedding>>,
    /// The KV cache stored block-float ([`crate::quant::WeightOptions::kv_block_float`]): what
    /// [`FixedShapeDecoder::new_cache`] does to a new cache's keys and values. Not a parameter.
    kv_store: Option<kv_store::KvStore>,
    /// The dtype every product reads its activations in ([`Self::set_operand`]). Not a parameter.
    #[module(skip)]
    operand: Option<DType>,
    /// The fewest chunk rows attended as the online attention. Not a parameter.
    online_rows: Option<usize>,
    /// The tokens a round of guesses takes ([`Qwen35::set_guesser`]); 0: there are none.
    #[module(skip)]
    held_rows: usize,
    /// What guesses the tokens after one: an [`Mtp`](mtp::Mtp) of this backend, its type erased because
    /// the derive skips no field that names `B`.
    #[module(skip)]
    guesser: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
}

impl<B: Backend> Qwen35<B> {
    /// The architecture `config` describes, with its initialiser's weights.
    pub fn new(config: &Qwen35Config, device: &B::Device) -> Self {
        let mut model = Self::without_layers(config, device);
        model.layers = (0..config.layers)
            .map(|i| Layer::new(config, i, device))
            .collect();
        model
    }

    /// [`Self::new`] with the layers left out, for a loader that makes them one at a time.
    fn without_layers(config: &Qwen35Config, device: &B::Device) -> Self {
        config.check();
        Self {
            embed_tokens: Some(EmbeddingConfig::new(config.vocab, config.hidden).init(device)),
            layers: Vec::new(),
            norm: CenteredNorm::new(config.hidden, config.eps, device),
            lm_head: (!config.tied_head).then(|| linear(config.hidden, config.vocab, device)),
            config: *config,
            numerics: None,
            files: String::new(),
            setup: String::new(),
            host: None,
            kv_store: None,
            operand: None,
            online_rows: None,
            held_rows: 0,
            guesser: None,
            stream: None,
            kv: None,
        }
    }

    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    /// The model with its embedding table in host memory: `table` (the device table's values)
    /// replaces it, and GDDR keeps nothing of it. Refused for a tied head, whose
    /// product reads the table on the card.
    pub fn with_host_embedding(mut self, table: HostEmbedding) -> Result<Self, LoadError> {
        let cfg = &self.config;
        if cfg.tied_head {
            return Err(LoadError::Mismatch(vec![
                "host embedding: the head is the table, so the table stays on the card".into(),
            ]));
        }
        if (table.vocab(), table.hidden()) != (cfg.vocab, cfg.hidden) {
            return Err(LoadError::Mismatch(vec![format!(
                "host embedding: a table of {}x{} for a model of {}x{}",
                table.vocab(),
                table.hidden(),
                cfg.vocab,
                cfg.hidden
            )]));
        }
        self.embed_tokens = None;
        self.host = Some(std::sync::Arc::new(table));
        Ok(self)
    }

    /// The embedding table on the host read into its memory in the background ([`HostEmbedding::preload`]).
    pub fn preload_host_embedding(&self) {
        if let Some(table) = &self.host {
            drop(table.preload());
        }
    }

    /// The embedding table, `[vocab, hidden]` (also the output head when it is tied).
    /// Panics for a model whose table is on the host ([`Self::with_host_embedding`]).
    pub fn embed_table(&self) -> Tensor<B, 2> {
        self.device_table().weight.val()
    }

    fn device_table(&self) -> &Embedding<B> {
        self.embed_tokens
            .as_ref()
            .expect("the embedding table is on the host")
    }

    /// The device the parameters are on.
    pub fn device(&self) -> B::Device {
        self.norm.device()
    }

    /// The embedding rows of `tokens` `[1, t]`, as `[1, t, hidden]`, in the stream's dtype: a BF16
    /// table's rows widened (exactly) to an F32 stream ([`Qwen35::for_inference`]).
    /// With the table on the host the ids are read back first (eager use only: a traced step
    /// takes the rows as its input, [`FixedShapeDecoder::host_rows`]).
    pub fn embed(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let rows = match &self.host {
            None => self.device_table().forward(tokens),
            Some(table) => {
                let device = tokens.device();
                let ids: Vec<u32> = tokens
                    .into_data()
                    .convert::<i64>()
                    .iter::<i64>()
                    .map(|t| t as u32)
                    .collect();
                let t = ids.len();
                Tensor::from_data(
                    TensorData::new(table.rows(&ids), [1, t, table.hidden()]),
                    &device,
                )
            }
        };
        self.in_stream(rows)
    }

    /// `rows` in the stream's dtype (an exact widening from a BF16 table's).
    fn in_stream(&self, rows: Tensor<B, 3>) -> Tensor<B, 3> {
        match self.stream {
            Some(stream) if rows.dtype() != stream => rows.cast(stream),
            _ => rows,
        }
    }

    /// The forms a chunk may run ([`Fast`]): under the performance contract the chunkwise delta rule
    /// and the online attention. The reference contract keeps the token-by-token recurrence, bit for
    /// bit, so a prompt fed at once and in chunks agree exactly there.
    fn fast(&self) -> Fast {
        let on = self.numerics == Some(burn_tt::Numerics::Performance);
        Fast {
            blocks: on,
            online: match on {
                true => self.online_rows.unwrap_or(attention::ONLINE_ROWS),
                false => usize::MAX,
            },
        }
    }

    /// The residual stream's dtype: the embedding table's, unless [`Qwen35::for_inference`] stored
    /// the table in another.
    fn stream_dtype(&self) -> DType {
        self.stream.unwrap_or_else(|| match &self.embed_tokens {
            Some(table) => table.weight.val().dtype(),
            // The host table's rows are F32.
            None => DType::F32,
        })
    }

    /// The full-attention layers' KV cache dtype: [`Qwen35::for_inference`]'s choice, else the
    /// stream's.
    pub fn kv_dtype(&self) -> DType {
        self.kv.unwrap_or_else(|| self.stream_dtype())
    }

    /// An empty state for `max_len` positions of one sequence: keys and values in `dtype`, the
    /// convolutions' inputs in their taps' dtype, the recurrent states in F32.
    pub fn state(&self, max_len: usize, dtype: DType, device: &B::Device) -> State<B> {
        let cfg = &self.config;
        let layers = self
            .layers
            .iter()
            .map(|layer| match &layer.linear_attn {
                Some(net) => LayerState::Recurrent {
                    conv: Tensor::zeros(
                        [1, cfg.conv_kernel - 1, cfg.conv_dim()],
                        (device, net.conv1d.val().dtype()),
                    ),
                    s: Tensor::zeros(
                        [1, cfg.linear_v_heads, cfg.linear_k_dim, cfg.linear_v_dim],
                        (device, DType::F32),
                    ),
                },
                None => {
                    let shape = [1, cfg.kv_heads, max_len, cfg.head_dim];
                    LayerState::Attention(KeyValues::zeros(shape, dtype, device))
                }
            })
            .collect();
        State {
            layers,
            len: 0,
            max_len,
        }
    }

    /// The final hidden states `[1, t, hidden]` (after the last norm) of `x` (`[1, t, hidden]`,
    /// embedded), whose positions follow `state`'s, which they are appended to.
    pub fn hidden(&self, mut x: Tensor<B, 3>, state: &mut State<B>, dtype: DType) -> Tensor<B, 3> {
        let [n, t, _] = x.dims();
        assert_eq!(n, 1, "one sequence at a time");
        let start = state.len;
        assert!(start + t <= state.max_len, "the state is full");
        if x.dtype() != dtype {
            x = x.cast(dtype);
        }
        let cfg = &self.config;
        let rope = cfg.rope(start, t, dtype, &x.device());
        for (layer, s) in self.layers.iter().zip(state.layers.iter_mut()) {
            x = layer.forward(cfg, x, &rope, start, s);
        }
        state.len += t;
        self.norm.forward(x)
    }

    /// The logits `[1, vocab]` after the last of `tokens` (`[1, t]`), which are appended to
    /// `state`.
    pub fn forward(
        &self,
        tokens: Tensor<B, 2, Int>,
        state: &mut State<B>,
        dtype: DType,
    ) -> Tensor<B, 2> {
        let [_, t] = tokens.dims();
        let hidden = self.config.hidden;
        let x = self.hidden(self.embed(tokens), state, dtype);
        let last = x.slice([0..1, t - 1..t, 0..hidden]).reshape([1, hidden]);
        self.project_out(last)
    }

    /// The logits `[1, vocab]` of a normed hidden row `[1, hidden]`, in the head's dtype: a tied
    /// head is `last @ table^T`, the table read where it lies (transposed by the product's
    /// unpacker, F32 or BF16 alike), so its row is a plain one, which a trace can return
    /// (`step272_transposed_bf16_b`).
    fn project_out(&self, last: Tensor<B, 2>) -> Tensor<B, 2> {
        let to = |x: Tensor<B, 2>, dtype: DType| if x.dtype() == dtype { x } else { x.cast(dtype) };
        match &self.lm_head {
            Some(head) => {
                let weight = head.weight.val();
                to(last, weight.dtype()).matmul(weight)
            }
            None => {
                // A BF16 table under an F32 stream ([`Qwen35::for_inference`]: the table stored
                // once, for its lookup and this head) is multiplied as its values are, with an F32
                // result, one product reading it where it lies (`burn_tt::matmul_wide`).
                let table = self.embed_table();
                if last.dtype() == DType::F32 && table.dtype() == DType::BF16 {
                    let t = table.transpose();
                    return burn_tt::matmul_wide(&last, &t)
                        .unwrap_or_else(|| last.matmul(t.cast(DType::F32)));
                }
                to(last, table.dtype()).matmul(table.transpose())
            }
        }
    }
}

impl<B: Backend> EagerDecoder<B> for Qwen35<B> {
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let dtype = precision.dtype();
        let len = prompt.len() + steps;
        let mut state = self.state(len, dtype, device);
        eager(prompt, steps, None, device, |ids| {
            self.forward(ids, &mut state, dtype)
        })
    }

    fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let dtype = precision.dtype();
        let len = prompt.len() + continuation.len() + 1;
        let mut state = self.state(len, dtype, device);
        eager(prompt, 0, Some(continuation), device, |ids| {
            self.forward(ids, &mut state, dtype)
        })
    }
}

#[cfg(test)]
fn ids<B: Backend>(tokens: &[i32], device: &B::Device) -> Tensor<B, 2, Int> {
    Tensor::from_data(
        burn::tensor::TensorData::new(tokens.to_vec(), [1, tokens.len()]),
        device,
    )
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod chunkwise_tests;

#[cfg(test)]
mod mtp_tests;
