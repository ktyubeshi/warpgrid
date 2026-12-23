# Wave 73 — Load the Muse DFlash-2 assistant on Metal 3.1

The combined source can now compile (Wave 61), but loading the assistant
still required a tiled BF16 projection that only exists in Metal 4. This
caused a missing-kernel error before the first draft. Keep the tiled
pipeline mandatory on the existing Metal 4 path. With the embedded Metal
3.1 source, leave that pipeline empty so the existing BF16 GEMV dispatch
processes all rows on the grid's Y axis.

## Check on a Mac

Start with a fresh build directory so a previous Metal library or cached
object cannot mask a missing kernel. Leave the profile overrides unset.
Use the matching target and assistant for each run.

~~~sh
make -j 6 HAS_METAL_CLI=0 HAS_METAL4=0 tests/test_metal_kernels warpgrid
./tests/test_metal_kernels muse_glimmer_df2_bf16_fallback
./warpgrid --model "$MODEL" --bench --max-slots 1 --max-chunk 2048 \
  --max-seq-len 4096 --bench-tokens 32 --bench-warmup 0 --bench-repeats 1 \
  --prompt-file "$PROMPT" --dflash2 "$DRAFT" --draft-k 7 \
  --bench-jsonl raw-k7.jsonl --bench-dump-tokens-dir raw-k7-tokens
~~~

Verify that the model reports a runtime-compiled library, that the startup
record names metal3.1 and that actual speculative rounds run. Repeat with
fresh output paths and omit the draft arguments for a greedy control.
The focused kernel test checks all BF16 results and an output guard for
M = 1, 2, 8, 16 and 33 with N = 65, K = 256 and the same output binding
as the assistant.

On M3 Ultra a 610-token synthetic copy case completed 32 tokens with
both INT4 and NVFP4 target/assistant pairs. K7 reached eight verification
rows for both (nine INT4 rounds, eight NVFP4 rounds). The 32 NVFP4 IDs
matched the corresponding plain run. INT4 first differed at generated
token 29 (one-based). This is a startup and kernel-coverage fix. It does
not establish general greedy equivalence, speed gains or a reason to
select speculative decoding by default.
