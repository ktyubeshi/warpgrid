# Experimental final-chunk branch reuse

`WARPGRID_MG_BRANCH_TILES=1` asks the Muse Glimmer Metal server to retain complete 128-row panels when a completed prompt is shortened within its last partial chunk. The default is off. The worker reports `[mg-startup] branch_tiles=1 requested=1` when enabled. A zero effective value leaves the other requested routes in place.

## Reproduce the guarded case

Use a matched Metal parity server and Python sources, with M and A pointing to the INT4 model and its INT4 DFlash2 assistant. The two runs must use the same context limit. The mixed test's usual 8,192-token limit clips the target ring. The example requests 16,384 to exercise the full 10,240-row target and assistant rings.

```sh
mixed_probe() {
  python3 tools/mg_wave17_mixed.py --model "$M" --dflash2 "$A" \
    --max-seq-len 16384 --draft-k 7 --inplace-reuse exact+tiled \
    --short-tiles --append-tiles --partial-tiles --resident-control "$@"
}
mixed_probe --out control.jsonl
mixed_probe --branch-tiles --out branch.jsonl
python3 tools/mg_wave17_mixed.py --compare control.jsonl branch.jsonl --out comparison.jsonl
```

The probe retains actual visible responses in memory. It checks target and assistant dispatches, prompt and generated token hashes, surface text and reasoning hashes, stop conditions, cache intervals and first logits. A separate empty server checks the shortened prompt when the branch option is set. Both modes also check the last turn on an empty server. The result files hold counts, checks, timing and digests. The diagnostic clocks include instrumentation. Use an ordinary server for timing.

In the original mixed trace step 9 changes 3,370 tokens to 3,188 with a shared prefix of 3,132. The projected hit is 3,072. Require one 116-row call with logical cold width 1,140, the branch marker and the two matching short-final markers. The next append must still preserve the earlier physical high-water mark. A fallback is safe but cannot establish a successful branch test. Check `reuse_ok`, `branch_fresh`, the summary of the paired comparison and the independent answer checks.

## Eligibility and limits

The supported configuration is M3 Ultra, one slot, exact+tiled in-place caching, snapshots off, 2,048-token chunks, greedy text without grammar, fixed K7 chained DFlash2 and standard prefill command boundaries. Enable short, append and partial prefill. Keep prepacking and resident weights off. These constraints preserve the tested INT4 adaptive projections and the full 8,192-token rewind allowance. Plain, alternative verification routes, sampled or constrained requests, probe cuts and incomplete prompts lack the same proof of prompt completion or assistant state.

Let B be the published last nonfinal endpoint, P the previous prompt end, N the new prompt end and L the key match capped at N−1. Both final calls must begin at the same positive multiple of 2,048, with 513 ≤ N−B < P−B < 2,048. Keep the greatest multiple of 128 no later than both L and N−17. Require an interior hit and a 17–384 row suffix. Validate both original unsplit DevQ64 plans on every layer. Check target writes including rejected drafts and the whole assistant window before truncating. A failed test preserves ordinary aligned or cold recomputation. The existing short-final scope controls the retained projection, attention and deferred DFlash2 commit. No shader changes are involved.

The initial opt-in excludes these combinations until their histories are checked against independent cold runs with retained KV, assistant taps, all first logits and generated IDs.

* Fine append can leave an eight-row boundary inside a retained panel. Check a sequence of fine appends followed by a branch through that panel.
* Direct 32/64 append uses different projection and attention splits. Check transitions into adaptive partial calls before shortening and after subsequent growth.
* First append uses legacy first-chunk attention. Check promotion through the 2,048 boundary and the provenance of the later retained panels.
* Fine edit starts from a full final chunk. Check full-to-nonfinal promotion, subsequent partial growth, a branch and a repeat, including dirty verification rows.

For each combination repeat the proof with wrapped rings, terminal and cancelled requests, insufficient retention, and a following edit. A branch must never enter generated rows or turn a rejected combination into a different policy.
