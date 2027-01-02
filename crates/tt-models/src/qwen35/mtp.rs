//! Qwen3.5's multi-token-prediction layer (`mtp.*` in the checkpoint): a guess at the token after the
//! next one, from what the model computed for the last.
//!
//! At position `p` it takes the model's hidden state there, after the last norm, and the token at
//! `p + 1`, each normed; side by side, the token first, one projection makes the layer's input. The
//! layer is a full attention one of the model's own kind over its own keys of every earlier position.
//! Its norm and the model's head give the token at `p + 2`. For the token after that the layer runs
//! again at `p + 1`, on its own normed state and its guess; the model's own state later replaces that
//! key.
//!
//! The layer runs once a guess ([`Qwen35::guessed`]), so where the embedding table is on the host
//! ([`Qwen35::with_host_embedding`]) the guess before is looked up between two of them.

use std::path::PathBuf;
use std::sync::Arc;

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::backend::Backend;
use burn::tensor::Tensor;

use super::config::Qwen35Config;
use super::layer::{Fast, FixedAt, Layer};
use super::Qwen35;
use crate::load::{load_safetensors_shards, Layout, LoadError, Loaded, ShardNames};
use crate::nn::{linear, project_into, CenteredNorm, ToF32};

/// The tokens guessed a round. A step of a 27B of this shape takes 90 ms on one card (32,768 positions) and a
/// guess 7, so more of them pay than for Qwen4. Greedy, tokens a second for code and for prose: 11.1 without,
/// 20.5 and 17.4 by two guesses, 27.1 and 19.8 by three, 31.1 and 20.8 by four. With five, a key/value head's
/// query rows would be a second tile row.
pub const GUESSES: usize = 4;

/// The multi-token-prediction layer; the token table and the head are the model's.
#[derive(Module, Debug)]
pub struct Mtp<B: Backend> {
    pre_fc_norm_embedding: CenteredNorm<B>,
    pre_fc_norm_hidden: CenteredNorm<B>,
    /// `[2 hidden, hidden]`: the token's embedding, then the hidden state.
    fc: Linear<B>,
    /// `mtp.layers.0`.
    pub(super) layer: Layer<B>,
    norm: CenteredNorm<B>,
}

impl<B: Backend> Mtp<B> {
    /// The layer of a model shaped as `cfg`, with its initialiser's weights.
    pub fn new(cfg: &Qwen35Config, device: &B::Device) -> Self {
        Self::around(cfg, Layer::new(cfg, attention_layer(cfg), device), device)
    }

    fn around(cfg: &Qwen35Config, layer: Layer<B>, device: &B::Device) -> Self {
        let norm = || CenteredNorm::new(cfg.hidden, cfg.eps, device);
        Self {
            pre_fc_norm_embedding: norm(),
            pre_fc_norm_hidden: norm(),
            fc: linear(2 * cfg.hidden, cfg.hidden, device),
            layer,
            norm: norm(),
        }
    }

    /// [`Layer::prepared_shell`] of every part: what a weight cache fills by name.
    pub(super) fn prepared_shell(cfg: &Qwen35Config, device: &B::Device) -> Self {
        let layer = Layer::prepared_shell(cfg, attention_layer(cfg), device);
        let mut mtp = Self::around(cfg, layer, device);
        mtp.shift();
        mtp
    }

    /// [`Qwen35::prepared`] for this layer: the same arithmetic.
    pub fn prepared(mut self, cfg: &Qwen35Config) -> Self {
        self.layer.prepare(cfg);
        self.shift();
        self
    }

    fn shift(&mut self) {
        self.pre_fc_norm_embedding.shift();
        self.pre_fc_norm_hidden.shift();
        self.norm.shift();
    }

    /// The layer of the checkpoint in `paths`, prepared, in F32.
    pub(super) fn from_shards(
        cfg: &Qwen35Config,
        paths: &[PathBuf],
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let mut mtp = Self::new(cfg, device);
        let paths = ShardNames::read(paths)?.holding(|name| name.starts_with("mtp."));
        if paths.is_empty() {
            return Err(LoadError::Store("the checkpoint has no `mtp.*`".into()));
        }
        let loaded = load_safetensors_shards(
            &mut mtp,
            &paths,
            &Layout {
                remaps: &[(r"^mtp\.layers\.0\.", "mtp.layer."), (r"^mtp\.", "")],
                pytorch: true,
                ignore: &|name| {
                    !["pre_fc_norm_", "fc.", "layer.", "norm."]
                        .iter()
                        .any(|own| name.starts_with(own))
                },
            },
        )?;
        Ok((mtp.map(&mut ToF32).prepared(cfg), loaded))
    }

    /// What the layer takes for each row of `hidden` (`[1, t, hidden]`, the model's last normed states
    /// or its own) and `next`, the embedding of the token after it.
    fn entered(&self, hidden: Tensor<B, 3>, next: Tensor<B, 3>) -> Tensor<B, 3> {
        let (stream, operand) = (hidden.dtype(), self.layer.operand);
        let next = self.pre_fc_norm_embedding.forward_as(next, operand);
        let hidden = self.pre_fc_norm_hidden.forward_as(hidden, operand);
        project_into(Tensor::cat(vec![next, hidden], 2), &self.fc, stream)
    }

    /// The layer's keys and values (`cached`, its own) with those of [`Self::entered`]'s rows written
    /// where `at` says: what a chunk leaves for the guesses after it.
    pub(super) fn keys(
        &self,
        cfg: &Qwen35Config,
        [hidden, next]: [Tensor<B, 3>; 2],
        cached: [Tensor<B, 4>; 2],
        at: &FixedAt<B>,
    ) -> [Tensor<B, 4>; 2] {
        let x = self.entered(hidden, next);
        let x = self.layer.input_layernorm.forward_as(x, self.layer.operand);
        let attn = self.layer.self_attn.as_ref().expect("an attention layer");
        attn.keys_fixed(cfg, x, cached, at)
    }

    /// The layer over [`Self::entered`]'s rows: its normed states `[1, t, hidden]`, and its keys and
    /// values.
    pub(super) fn forward_fixed(
        &self,
        cfg: &Qwen35Config,
        [hidden, next]: [Tensor<B, 3>; 2],
        cached: [Tensor<B, 4>; 2],
        at: &FixedAt<B>,
        fast: Fast,
    ) -> (Tensor<B, 3>, [Tensor<B, 4>; 2]) {
        let x = self.layer.entered(self.entered(hidden, next));
        let next = (&self.norm, None);
        let ([_, normed], kv) = (self.layer).forward_fixed(cfg, x, cached, at, fast, next);
        (normed, kv)
    }
}

/// An attention layer's index, which is all a layer's shape follows from.
fn attention_layer(cfg: &Qwen35Config) -> usize {
    cfg.full_every - 1
}

impl<B: Backend> Qwen35<B> {
    /// Have `mtp` guess for this model, `guesses` tokens a round: its caches then hold a round's
    /// updates and the layer's own keys, and every chunk writes those.
    pub fn set_guesser(&mut self, mut mtp: Mtp<B>, guesses: usize) {
        assert!(guesses > 0, "a guesser of no guesses");
        mtp.layer.set_operand(self.operand);
        self.held_rows = guesses + 1;
        self.guesser = Some(Arc::new(mtp));
    }

    pub(super) fn guesser(&self) -> Option<&Mtp<B>> {
        let guesser = self.guesser.as_ref()?;
        let guesser = guesser.downcast_ref();
        Some(guesser.expect("`set_guesser` takes this backend's alone"))
    }

    /// The guesses a round of [`Self::set_guesser`]; 0 without one.
    pub fn guesses(&self) -> usize {
        self.held_rows.saturating_sub(1)
    }
}
