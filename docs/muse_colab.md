# Muse INT4 on Colab

Run from this checkout with the Google Colab CLI. The workspace wrapper is
`/workspace/colab`. Use a single-use runtime so the CLI releases the GPU after
the script exits. Check `colab sessions` after any interrupted run.

```bash
/workspace/colab run -s muse-probe --gpu T4 --timeout 600 tools/mg_colab.py
/workspace/colab run -s muse-sweep --gpu L4 --timeout 600 tools/mg_colab.py \
  --sweep --verify-k 7 --prompt 'The capital of France is' --prompt '1 + 2 =' \
  | tee sweep.log
```

The script uses Python 3.11+, PyTorch, requests, safetensors and Hugging Face
tokenizers (tested locally with 0.22.2). It pins the Meta INT4 target and
assistant revisions and checks the SHA-256 of each download. The three text
shards, assistant and tokenizer require about 16.1 GB. Vision is skipped.
Set MUSE_CACHE to reuse verified files on a persistent machine. Avoid private
prompts since the logs include raw input.

## What the probe measures

* One raw BOS-prefixed prompt per --prompt, up to 512 tokens including BOS.
  The 52-layer target supplies a greedy anchor and five residual taps.
  The reference recomputes the prefix for each of 1–15 gold tokens.
* The five-layer assistant sees the anchor plus 15 masks. Each sweep changes
  one residual multiplier at a time to 0.96 or 1.04. Each prompt reuses its
  gold continuation and projected taps across all candidates. For a specific
  vector use --gains with ten comma-separated values instead of --sweep.
* JSON lines report the initial matching prefix against gold, first-token
  log probability and full-block top-1 predictions. Compare only the verified
  prefix. The max logit change tests sensitivity, not speed. Runtime includes
  downloads and setup. CUDA caches dequantized draft matrices and the output
  head when memory permits. With at least 70 GiB free it also caches target
  layer matrices. T4 uses FP32 projections with BF16-rounded operands.
* This is a short PyTorch reference using unpacked fractional Q4 weights and
  full-vocabulary logits. It omits the native candidate selector, chat template,
  persistent KV, sampling and tree verification. It cannot establish native
  numerical parity, end-to-end acceptance or tokens per second.

## Metal handoff

Each row includes WARPGRID_MG_DF2_GAINS in alternating attention/MLP order
for layers 0–4. Keep the unit vector as a control. Screen on training prompts
only, then run the chosen vectors with the Metal server using that environment
variable. Use tools/mg_df2_replay.py for independent multi-step E4 comparisons
and fixed held-out prompts from bench/mg_df2_domains.json. Final ranking
requires acceptance per step **and** throughput on the deployment Mac.
Never pool Colab timings with Metal results.

The optional notebook sweep embeds only the training split. capture_seconds
covers the target passes through context projection, and trial_seconds covers
one warm draft call through top-1 retrieval, including synchronization.
Both are diagnostic wall times, not decode throughput. A GPU with at least
70 GiB free should avoid most repeated host transfers. Check actual peak
memory and cost per evaluated prompt before scaling up.
