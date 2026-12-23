# Wave 28 — Skip prefill on a repeated greedy prompt

Set `WARPGRID_MG_PREFIX_SNAPS=off` and
`WARPGRID_MG_INPLACE_REUSE=exact` on the Metal Muse Glimmer server.
The slot already owns the prompt keys and the corresponding KV entries.
The regular build stores just a prompt length and the first greedy token
ID per eligible slot. It executes the remaining decode anew, subject to
the current budget and stop rules. It does not keep a response cache.

## Correctness contract

* Record a valid first token only at the end of a fully prefetched text
  prompt. Match all prompt cache keys, including the length of the
  recorded prompt. Extra decoded keys in the same slot are not a match
  for a longer prompt.
* Use temperature zero without grammar constraints, images or n-gram
  speculation. Evaluate both SWA and DF2 retention at the requested
  endpoint. Flush any pending DF2 commit before returning the first ID.
  Retain the old physical high-water mark across a rewind.
* A miss, an edit, or an ineligible request uses the full-chunk policy
  from [Wave 26](muse_glimmer_wave26.md). Eviction, a failed write and
  cancellation discard reusable state. Recheck cancellation after
  forward completion, including the one-token budget case.
* Only the diagnostic build copies the first logits. An exact hit
  replays the saved vector for comparison to a separate cold process.
  The first-logit comparison validates the saved value, not a second
  computation at the hit. The newly decoded suffix checks continued KV
  usability. Test multiple replies so a stale speculative tail can be
  detected.

```sh
make -j8 tests/test_host tools/mg_server_probe
tests/test_host --filter muse_glimmer_metal_greedy_replay_worker
out=$(mktemp -d)
python3 -B tools/mg_wave17_cache.py --binary tools/mg_server_probe \
  --model "$MODEL" --dflash2 "$DRAFT" --draft-k 15 --inplace-reuse exact \
  --cases repeat --repeat-count 2 --repeat-length 610 \
  --strict-logits --numeric-logits --out "$out/repeated.jsonl"
```

On each eligible repeat, the recorded hit should cover the whole prompt,
with zero recomputed rows and an empty prefill trace. Repeat with no
assistant, at a chunk boundary, and after the physical ring wraps. Use
`WARPGRID_MG_INPLACE_REUSE=aligned` to disable exact replay explicitly.
This experiment is independent of snapshot packing and tile reuse.
