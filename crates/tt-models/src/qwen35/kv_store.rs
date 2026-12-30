//! A KV cache kept block-float ([`KvStore`]).

use burn::tensor::backend::Backend;
use burn::tensor::Tensor;

/// How a new KV cache's keys and values are stored when the model keeps them block-float: the
/// backend's storage conversion, made where the backend is known to have one
/// (`burn_tt::storage::StorageBackend`) and kept without the backend in its type, so the model's
/// module derive passes over it.
#[derive(Clone)]
pub(super) struct KvStore {
    pub(super) format: burn_tt::storage::BfpFormat,
    store: std::sync::Arc<StoreFn>,
}

/// A tensor in, the same tensor stored in the format out, the backend erased.
type StoreFn = dyn Fn(Box<dyn std::any::Any>) -> Box<dyn std::any::Any> + Send + Sync;

impl std::fmt::Debug for KvStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KvStore({:?})", self.format)
    }
}

impl KvStore {
    pub(super) fn of<B: burn_tt::storage::StorageBackend>(
        format: burn_tt::storage::BfpFormat,
    ) -> Self {
        use burn_tt::storage::{StorageFormat, TensorStorageExt};
        let storage = match format {
            burn_tt::storage::BfpFormat::Bfp8 => StorageFormat::Bfp8,
            burn_tt::storage::BfpFormat::Bfp4 => StorageFormat::Bfp4,
            burn_tt::storage::BfpFormat::Bfp2 => StorageFormat::Bfp2,
        };
        Self {
            format,
            store: std::sync::Arc::new(move |t: Box<dyn std::any::Any>| {
                let t = *t
                    .downcast::<Tensor<B, 4>>()
                    .expect("a cache tensor of the model's backend");
                // Interleaved, as the row scatter that writes it takes it.
                Box::new(t.with_row_storage(storage)) as Box<dyn std::any::Any>
            }),
        }
    }

    pub(super) fn store<B: Backend>(&self, t: Tensor<B, 4>) -> Tensor<B, 4> {
        *(self.store)(Box::new(t))
            .downcast::<Tensor<B, 4>>()
            .expect("a cache tensor of the model's backend")
    }
}
