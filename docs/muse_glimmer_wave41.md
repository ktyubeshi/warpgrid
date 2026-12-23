# Wave 41 — Reuse the last full panel before a small INT4 correction

The [Wave 39](muse_glimmer_wave39.md) opt-in originally kept at least
128 rows to reprocess when the last call of a long prompt was only
partially full. If the tail itself is 17 through 127 rows, it can use
the same projection kernel as that final panel in a cold prefill.
This change applies to the existing partial mode only. It adds no flags.

For example, after a 3,072-token prompt, a 57-token append ends at
3,129. The original last call would start at 2,048 and process 1,081
rows. Wave 39 kept 2,944 rows and calculated 185. Wave 41 keeps 3,072
and calculates just 57. Both cases preserve the final 64-row kernel
with 57 live queries. If the same prompt grew by 16 tokens the planner
would still leave 144 to process.

## Checks

- The planner, model scope and independent Python check use a 17-row
  floor for an eligible partial final call. The target and assistant
  can use small verification kernels through 16 rows. A 1–16 row tail
  therefore needs another full panel. The cold call must still have
  513–2,047 rows and start at or after 2,048. A complete destination
  uses the Wave 37 rule. NVFP4 keeps its own 512-row minimum.
- With no complete panels left to dispatch, 17–32 rows select the
  32-row projection, 33–64 the 64-row projection and 65–127 the
  128-row projection. Each has just one group along the row axis.
  Skipping multiples of 128 keeps DevQ64 query groups aligned.
- The CPU tests cover the transition at 16/17 and every tail length.
  The mock encoder observes the projection grid with small-row
  competitors present, both final readouts and deferred draft commits.
  The HTTP checker verifies both dispatch markers, cache hits, IDs,
  logits, response channels and stop reasons.

Reproduce the [short code workload](muse_glimmer_wave39.md) first.
Use [the continued session](muse_glimmer_session.md) to repeat the
same kind of edits after a conversation has grown. To return to Wave
38 behavior, unset `WARPGRID_MG_PARTIAL_TILED_PREFILL`. A control at
the previous 128-row minimum uses the saved Wave 39 build.

## Device checks before integration

On the M3 Ultra, nine independent model cases covered 17, 32, 33,
57, 64, 65 and 127 rows. The 33 and 57-row shapes were repeated
at starts of 10,240 and 8,192 respectively. A real preceding K=7
round wrote both accepted and speculative state before resumption.
On every case the retained prefix, resulting target and assistant
KV, layer taps, all 202,048 first logits and next generation round
matched fresh execution. This included five GPU greedy and four
logit readouts. These counters include checks of overlapping regions.
Across the nine cases the probe checked 1,170,872,832 BF16 words
and 1,818,432 FP32 logits.
