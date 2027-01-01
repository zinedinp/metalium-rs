//! Projections, and their product with a stream of another dtype.

use burn::nn::{Linear, LinearConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor};

/// A projection of `inp` columns to `out` with no bias, with its initialiser's weights.
pub(crate) fn linear<B: Backend>(inp: usize, out: usize, device: &B::Device) -> Linear<B> {
    LinearConfig::new(inp, out).with_bias(false).init(device)
}

/// [`linear`] with a bias.
pub(crate) fn linear_with_bias<B: Backend>(
    inp: usize,
    out: usize,
    device: &B::Device,
) -> Linear<B> {
    LinearConfig::new(inp, out).init(device)
}

/// `x @ W` for a projection, computed in the weight's own dtype: the activation is cast in and the
/// result cast back to the residual stream's dtype, so matrices held in different formats (F32,
/// BF16, F16, block floating point) share one stream.
pub(crate) fn project<B: Backend>(x: Tensor<B, 3>, linear: &Linear<B>) -> Tensor<B, 3> {
    let stream = x.dtype();
    let weight = linear.weight.val().dtype();
    if weight == stream {
        linear.forward(x)
    } else {
        linear.forward(x.cast(weight)).cast(stream)
    }
}

/// [`project`] with its result in `stream` where `x` is in another dtype (a BF16 operand of an F32
/// stream, `Llama::operand`): `x`'s values multiplied in the weight's dtype and the result cast
/// to `stream`, bit for bit; on the card one product reading `x` as it lies
/// (`burn_tt::matmul_as`).
pub(crate) fn project_into<B: Backend>(
    x: Tensor<B, 3>,
    linear: &Linear<B>,
    stream: DType,
) -> Tensor<B, 3> {
    if x.dtype() == stream {
        return project(x, linear);
    }
    let weight = linear.weight.val();
    let y = burn_tt::matmul_as(&x, &weight, stream).unwrap_or_else(|| {
        let dtype = weight.dtype();
        Tensor::matmul(x.cast(dtype), weight.unsqueeze()).cast(stream)
    });
    match &linear.bias {
        Some(b) => y + b.val().cast(stream).unsqueeze(),
        None => y,
    }
}

/// `y`'s last dimension cut into parts of `widths` columns, left to right: a joined product's results.
pub(crate) fn split_columns<B: Backend, const N: usize>(
    y: Tensor<B, 3>,
    widths: [usize; N],
) -> [Tensor<B, 3>; N] {
    let mut at = 0;
    widths.map(|w| {
        at += w;
        y.clone().narrow(2, at - w, w)
    })
}
