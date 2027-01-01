//! Projections joined into one matrix.

use burn::module::Param;
use burn::nn::Linear;
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor, TensorData};

/// The projections `parts` (no bias) as one, their weights side by side along the outputs.
pub(super) fn concat<B: Backend>(parts: &[Linear<B>]) -> Linear<B> {
    assert!(
        parts.iter().all(|p| p.bias.is_none()),
        "projections without a bias"
    );
    // On the host's data, one matrix at a time: a freshly loaded weight is still host data on the
    // card's backend, and a device `cat` would upload each part first.
    let first = parts[0].weight.val();
    let (device, dtype, rows) = (first.device(), first.dtype(), first.dims()[0]);
    let datas: Vec<(Vec<f32>, usize)> = parts
        .iter()
        .map(|p| {
            let w = p.weight.val();
            let [r, cols] = w.dims();
            assert_eq!(r, rows, "projections of one input width");
            let v = w.into_data().convert::<f32>().into_vec::<f32>();
            (v.expect("a float weight"), cols)
        })
        .collect();
    let width: usize = datas.iter().map(|(_, c)| c).sum();
    // Row by row in parallel: each output row is the parts' rows side by side. A 27B layer's
    // `gate|up` is 5,120 rows of 2 x 17,408 floats; one thread took seconds for it.
    use rayon::prelude::*;
    let mut out = vec![0f32; rows * width];
    out.par_chunks_mut(width).enumerate().for_each(|(r, row)| {
        let mut at = 0;
        for (v, cols) in &datas {
            row[at..at + cols].copy_from_slice(&v[r * cols..(r + 1) * cols]);
            at += cols;
        }
    });
    drop(datas);
    let whole = Tensor::<B, 2>::from_data(TensorData::new(out, [rows, width]), &device);
    Linear {
        weight: Param::from_tensor(if dtype == DType::F32 {
            whole
        } else {
            whole.cast(dtype)
        }),
        bias: None,
    }
}
