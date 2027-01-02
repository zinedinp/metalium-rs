//! RMS norms: the normalisation itself ([`rms`]), with a scale held as it is or none ([`Norm`]), and
//! with one held about zero ([`CenteredNorm`]). Models round, cast and scale in different orders, and
//! ask the card for its own norm or not, which is what their results are; a norm of another order is
//! its model's own.

use burn::module::{Module, Param};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor};

/// `x rsqrt(mean(x^2) + eps)` over the last dimension, in F32.
pub(crate) fn rms<B: Backend, const D: usize>(x: Tensor<B, D>, eps: f64) -> Tensor<B, D> {
    let x = x.cast(DType::F32);
    let mean_square = (x.clone() * x.clone()).mean_dim(D - 1);
    x * mean_square.add_scalar(eps).sqrt().recip()
}

/// An RMSNorm scaling by `weight` (none when absent), in F32, returned in `x`'s dtype.
#[derive(Module, Debug)]
pub struct Norm<B: Backend> {
    weight: Option<Param<Tensor<B, 1>>>,
    eps: f64,
}

impl<B: Backend> Norm<B> {
    pub(crate) fn new(width: usize, eps: f64, device: &B::Device) -> Self {
        Self {
            weight: Some(Param::from_tensor(Tensor::ones([width], device))),
            eps,
        }
    }

    pub(crate) fn unscaled(eps: f64) -> Self {
        Self { weight: None, eps }
    }

    #[cfg(test)]
    pub(crate) fn weight(&self) -> Option<Tensor<B, 1>> {
        self.weight.as_ref().map(Param::val)
    }

    pub(crate) fn forward<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D> {
        let dtype = x.dtype();
        let normed = rms(x, self.eps);
        match &self.weight {
            Some(w) => normed * w.val().cast(DType::F32).unsqueeze::<D>(),
            None => normed,
        }
        .cast(dtype)
    }
}

/// A zero-centred RMSNorm: `rms(x) (1 + weight)` in F32, returned in `x`'s dtype. On the card
/// one op (`burn_tt::rms_norm`, `x / sqrt(mean(x x) + eps) (1 + weight)`) where it takes the row.
#[derive(Module, Debug)]
pub struct CenteredNorm<B: Backend> {
    weight: Param<Tensor<B, 1>>,
    eps: f64,
    /// `weight` already holds `1 + weight` in F32 ([`Self::shift`]).
    shifted: bool,
}

impl<B: Backend> CenteredNorm<B> {
    pub(crate) fn new(width: usize, eps: f64, device: &B::Device) -> Self {
        Self {
            weight: Param::from_tensor(Tensor::zeros([width], device)),
            eps,
            shifted: false,
        }
    }

    pub(crate) fn device(&self) -> B::Device {
        self.weight.val().device()
    }

    #[cfg(test)]
    pub(crate) fn weight(&self) -> Tensor<B, 1> {
        assert!(!self.shifted, "the weight as loaded");
        self.weight.val()
    }

    /// `1 + weight`, in F32.
    fn scale(&self) -> Tensor<B, 1> {
        let w = self.weight.val().cast(DType::F32);
        if self.shifted {
            w
        } else {
            w.add_scalar(1.0)
        }
    }

    /// Make `1 + weight` once, by the F32 addition each step would otherwise make.
    pub(crate) fn shift(&mut self) {
        if !self.shifted {
            self.weight = Param::from_tensor(self.scale());
            self.shifted = true;
        }
    }

    pub fn forward<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D> {
        let dtype = x.dtype();
        let scale = self.scale();
        // Heads `[n, t, heads, d]` that are tile-aligned blocks of one buffer (a chunk's q and k
        // heads of the joined projection): normed where they lie, no copy of the view first
        // (`burn_tt::rms_norm_heads`); a decode step's heads are not such blocks.
        if D == 4 {
            let x4 = Tensor::<B, 4>::from_primitive(x.clone().into_primitive());
            if let Some(y) = burn_tt::rms_norm_heads(&x4, &scale, self.eps) {
                return Tensor::<B, D>::from_primitive(y.into_primitive());
            }
        }
        if let Some(y) = burn_tt::rms_norm(&x, &scale, self.eps) {
            return y;
        }
        (rms(x, self.eps) * scale.unsqueeze::<D>()).cast(dtype)
    }

    /// The stream `x` with `term` added, and that normed as [`Self::forward_as`] norms it: on the card one op under
    /// the performance contract (`burn_tt::sum_norm`).
    pub(crate) fn after_sum(
        &self,
        x: Tensor<B, 3>,
        term: Tensor<B, 3>,
        operand: Option<DType>,
    ) -> [Tensor<B, 3>; 2] {
        let out = operand.unwrap_or_else(|| x.dtype());
        if let Some(made) = burn_tt::sum_norm([&x, &term], (&self.scale(), self.eps), out) {
            return made;
        }
        let x = x + term;
        let normed = self.forward_as(x.clone(), operand);
        [x, normed]
    }

    /// [`Self::forward`], rounded once to `operand` where it is given (the dtype the products after it
    /// read their activations in): bit for bit the norm cast, on the card one op (`burn_tt::rms_norm_as`).
    pub(crate) fn forward_as<const D: usize>(
        &self,
        x: Tensor<B, D>,
        operand: Option<DType>,
    ) -> Tensor<B, D> {
        match operand {
            Some(dtype) if dtype != x.dtype() => {
                burn_tt::rms_norm_as(&x, &self.scale(), self.eps, dtype)
                    .unwrap_or_else(|| self.forward(x).cast(dtype))
            }
            _ => self.forward(x),
        }
    }
}
