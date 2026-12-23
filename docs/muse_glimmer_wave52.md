# Wave 52 — Read full-attention keys and values in place

Set `WARPGRID_MG_DIRECT_KV=1` before starting the Muse Glimmer Metal
server to test this path. Unset it and restart to restore the original
DevQ64 kernel. This option is off by default.

The loader checks for a single slot, the M3 Ultra profile and device,
Metal 4, INT4 weights, automatic GQA and split selection, a chunk size
of 2,048, and the expected 52-layer layout. It checks the capacities
of the 13 non-sliding layers and the pipeline's thread limits. A
requested run prints `[mg-startup] direct_kv=1 requested=1` if the
pipeline is available. A zero effective value keeps the existing code.
Check the actual `[mg-direct-kv]` calls in a separate dispatch trace.

Only calls that already select unsplit DevQ64 without a fallback can
switch. The layer must have full attention and the entire batch of
17–2,048 rows must fit without wrap. Each tile respects the logical
end of the current input. A prompt shortened after a previous request
can leave valid-looking data past that end. No sliding-window, split
reduction or K7 verification call is eligible.

## Checks

After building with the Metal 4 command-line tools, run

~~~sh
make -j 8 tests/test_metal_kernels
./tests/test_metal_kernels muse_glimmer_metal_gqa_direct_kv
MTL_DEBUG_LAYER=1 ./tests/test_metal_kernels muse_glimmer_metal_gqa_direct_kv
MTL_SHADER_VALIDATION=1 ./tests/test_metal_kernels muse_glimmer_metal_gqa_direct_kv
~~~

The test compares BF16 outputs to the existing pipeline, including
short tails, stale rows and long synthetic histories. It does not
require loading a 128K prompt. For an end-to-end check use a single
running server and the [incremental session workload](muse_glimmer_session.md)
with the same settings on both sides, changing only this variable.
Check greedy IDs and the first FP32 vocabulary vector per request in
the parity probe before measuring with the ordinary server.

## Local measurements

On an 80-core M3 Ultra with 512 GB of unified memory, a synthetic
single-layer test with 57 input rows ending at position 133,405 took
28.510 ms with DevQ64 and 23.278 ms with the direct kernel (medians
of ten paired GPU runs). This only measures the eligible layer.

With the INT4 target and assistant, four diagnostic runs covered
44 prefill calls, 66,192 rows and 237 direct dispatches. All
10,635,455,488 BF16 values checked across intermediates, retained
cache and assistant taps matched. The calls producing output also
matched on all first-token logits and the next eight-row verification.

In a separate 43-request session, the diagnostic path recorded 589
direct calls. Both runs computed 24,192 input rows. The ordinary
server used a 32,768 context limit and K7, growing the same session
from 3,072 to 16,384 tokens and then editing up to 18,717. Cumulative
HTTP time was 87.875 s with DevQ64 and 87.384 s with direct access.
Median time to first visible content across 31 edits was 845 ms and
833 ms. One independent process pair is insufficient to establish a
speedup. No M5 measurements were made.
