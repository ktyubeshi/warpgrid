# Wave 75 — Validate DFlash2 assistant metadata on Metal

The Metal loader now checks the assistant configuration and
safetensors catalog before allocating GPU resources. Loading a target
without an assistant skips this check. A rejected assistant does not
silently turn a speculative benchmark into an ordinary one.

## Diagnosing a load failure

First check that the local target and assistant come from the intended
model release. Keep the config and shards from the same snapshot.
The diagnostic names the field or tensor and, where available, the
expected and actual size or row width. Editing the config to bypass
a mismatch can leave the data in the wrong layout.

- The assistant has its own attention and MLP dimensions. Its hidden
  width and selected layer IDs must be compatible with the target.
- A convolution group must divide the hidden width. For width 6,656,
  reducing the group size from 16 to 8 doubles the required projection
  rows. The original projection cannot safely back the new layout.
- The loader checks the selector, both codebooks, shared projection,
  per-layer norms, convolution and attention and MLP tensors. It checks
  each quantized matrix using the same representation selected at load
  time. It accepts supported byte containers and padded forms where
  the kernels can read them.

This check uses metadata only. It cannot tell whether the values in
flat storage have the expected order or whether a different set of
tap indices with the same length matches training. Keep the original
revision information for both snapshots.

## Checks

~~~sh
make tests/test_mg_df2_shape
./tests/test_mg_df2_shape
~~~

The CPU fixture builds synthetic INT4, NVFP4 and mixed catalogs. It
tests missing, short and incorrectly typed tensors, invalid dimensions,
tap counts and row strides. The Apple Silicon test suite also exercises
the load path with small synthetic models. On an M3 Ultra, both local
30B assistant catalogs passed. With the same fixed input, matched
INT4 and NVFP4 pairs retained the control IDs, termination conditions
and per-round widths. A 10-token INT4 GPU tree run remained active.
The NVFP4 request kept its original chain fallback.
