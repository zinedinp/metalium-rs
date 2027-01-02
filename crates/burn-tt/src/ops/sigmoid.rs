//! `burn_tt::sigmoid` and `log_sigmoid`: `TtBackend`'s own on `Tt` wherever the stream puts them.
//!
//! burn-fusion 0.21 does not forward `ActivationOps::sigmoid` to the backend: on `Tt` it reaches
//! the stream as Burn's composition (`exp(-log(exp(-x) + 1))` between two casts), which the
//! chain fusers ([`crate::fusion::chain::SILU_MUL`], the element-wise graph fuser) run as the
//! native sigmoid only where the composition opens a block they take. A block opened by an op no
//! fuser takes (a product) closes all of them at once, yet keeps taking the ops that read what it
//! made while another block is still open in the same stream: the composition after such a
//! product then runs as its eight ops, with other bits than the native sigmoid's (Qwen4's hyper
//! injection weights, `sigmoid(inject(xn) / s) * 2`, read after the streams' mean has opened a
//! graph). This one op is the native sigmoid on `Tt`
//! wherever the stream puts it: a custom op, run on `TtBackend` when the stream reaches it.

use burn_backend::ops::ActivationOps;
use burn_tensor::Tensor;

use super::card_op::{card_op_always, float, on_card};
use crate::tensor::TtTensor;
use crate::TtBackend;

/// `sigmoid(x)` as `TtBackend` runs it, also on `Tt` (one custom op the fusers do not see, so it
/// never joins a chain: call it where the composition would not open a block of its own, and
/// Burn's `sigmoid` where a fuser joins it to its neighbours). Burn's `sigmoid` on any other
/// backend, and for a quantised `x`.
pub fn sigmoid<B: burn_backend::Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    let of_the_card = |x| <TtBackend as ActivationOps<TtBackend>>::sigmoid(x);
    as_the_card("burn-tt:sigmoid", x, of_the_card, |x| {
        burn_tensor::activation::sigmoid(x)
    })
}

/// `ln(sigmoid(x))` as [`sigmoid`]: `TtBackend`'s one op also on `Tt`, where Burn's arrives composed.
pub fn log_sigmoid<B: burn_backend::Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    let of_the_card = |x| <TtBackend as ActivationOps<TtBackend>>::log_sigmoid(x);
    as_the_card("burn-tt:log_sigmoid", x, of_the_card, |x| {
        burn_tensor::activation::log_sigmoid(x)
    })
}

/// `card(x)` as one op on a card's backend, `elsewhere(x)` on another and for a quantised `x`.
fn as_the_card<B: burn_backend::Backend, const D: usize>(
    name: &'static str,
    x: Tensor<B, D>,
    card: impl Fn(TtTensor) -> TtTensor + Send + Sync + 'static,
    elsewhere: impl FnOnce(Tensor<B, D>) -> Tensor<B, D>,
) -> Tensor<B, D> {
    if !on_card::<B>() || matches!(x.dtype(), burn_backend::DType::QFloat(_)) {
        return elsewhere(x);
    }
    let (dims, dtype) = (x.dims(), x.dtype());
    let made = card_op_always(
        name,
        [float(x).expect("not quantized: asked above")],
        [(&dims, dtype)],
        move |[x]| [card(x)],
    );
    let [y] = made.expect("on a card's backend: asked above");
    y.float()
}
