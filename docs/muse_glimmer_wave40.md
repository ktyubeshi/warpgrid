# Wave 40 — NVFP4 reuse inside a complete prefill call

A local NVFP4 M3 Ultra profile can run its ordinary large BF16 projection
and unsplit attention kernels for a suffix of a 2,048-row call. Use this
experiment only with the NVFP4 target and its matching NVFP4 assistant.
It is off by default.

## Boundaries

With one slot and no snapshots, consider a command with a 4,096-token
prompt and an edit near the end. The ordinary aligned boundary is 2,048.
Both histories end with a 2,048-row call. The experiment can keep another
1,536 rows and recompute just 512. An earlier edit with only 128 matching
rows of that call leaves 1,920 rows to recompute.

- Reuse advances by whole 128-row panels. The complete call must be final
  in both prompts or KV-only in both. An incomplete final call, changed
  call kind, pure append or generated continuation cannot advance this
  boundary. Exact replay remains independent.
- The target and the assistant must retain the entire required KV
  interval. The same high-water and optional rollback checks that
  protect the aligned path also apply to the interior boundary.
- Before exposing this capability, check the actual Metal 4 M3 Ultra
  profile, NVFP4 v3 pipelines, scale and data buffer bounds, all target
  layers, the loaded assistant, context buffers and unsplit attention
  plans. Require chained verification at K=7 and a 2,048-token window.
  The INT4 short and partial dispatch overrides cannot run on this path.
  Every retained NVFP4 panel and every recomputed suffix uses ordinary
  model dispatch.

## Local checks

```sh
make -j8 tools/mg_server_probe tests/test_mg_metal_commands
tests/test_mg_metal_commands
python3 -B -m unittest bench.tests.test_mg_wave17_long
out=$(mktemp -d)
python3 -B tools/mg_wave17_long.py --model "$MODEL" --dflash2 "$DRAFT" \
  --draft-k 7 --length 4096 --max-seq-len 32768 --inplace-reuse exact+tiled \
  --nvfp4-tiles --out "$out/forward.jsonl"
python3 -B tools/mg_wave17_long.py --model "$MODEL" --dflash2 "$DRAFT" \
  --draft-k 7 --length 4096 --max-seq-len 32768 --inplace-reuse exact+tiled \
  --nvfp4-tiles --edited-first --out "$out/reversed.jsonl"
```

Use separate forward and reversed processes. Each warm edit must match
the corresponding cold request in the other process, including the
first full score vector, generated IDs, response digests and stop reason.
Check `nvfp4_tiled_prefill=1 requested=1` and the actual cache boundary.
For a regular local server set `WARPGRID_MG_OPT_PROFILE=m3_ultra`,
`WARPGRID_MG_PREFIX_SNAPS=off`, `WARPGRID_MG_INPLACE_REUSE=exact+tiled`
and `WARPGRID_MG_NVFP4_TILED_PREFILL=1`. Unsetting the last option
restores the previous NVFP4 policy.

The first device checks on the M3 Ultra covered 512-row suffixes of
the first, second and a later full call, including GPU greedy and
last-logit readouts. The target and draft caches, taps, initial logits,
token and subsequent DF2 K=7 round matched the cold executions. A
separate one-row extension matched in isolation. The planner still
rejects this promotion because it changes the previous final call into
a KV-only call.

## Server and model checks on M3 Ultra

In addition to the initial probes, an isolated model test ran every
eligible resume size from 512 to 1,920 in steps of 128. Each size was
tested both on the final call and on an interior KV-only call followed
by a 128-row tail. A previous K=7 round had already written eight rows
into the target cache. All 24 cases agreed with fresh execution on the
retained KV, resulting cache, feature taps, first logits, generated ID
and next draft and verification round. The checks covered 7,915,438,080
BF16 words, including overlaps, and 4,849,152 FP32 logits. A CPU build
overlapped part of this numerical test.

The server probe at `21b10e8` used the same NVFP4
target and matching assistant in four separate processes. Two inputs
differed at token 4,046. Each process started with one input, repeated it
and switched to the other. The tiled runs also repeated that edit. This
gave 14 correct three-value responses. Reversing input order verified
the warm responses against cold controls on IDs, first scores, both
response channels and stop. Each request generated 91 tokens.

| Reuse policy | Edited hit | Prefill rows | Cold to text (s) | Repeat to text (s) | Edit to text (s) | Edit to finish (s) |
|---|---:|---:|---:|---:|---:|---:|
| exact | 2,048 | 2,048 | 9.543 | 0.866 | 5.206 | 5.253 |
| exact+tiled, NVFP4 on | 3,584 | 512 | 9.521 | 0.865 | 2.192 | 2.239 |

Each entry is the median over the two directions. The tiled version
ran first. Both used 1,006 MiB of KV in a 32,768-token context at K=7.
These diagnostics do not establish a default or p95. The build passed
430 Python, 441 host and 103 Metal tests plus the mock command suite.
Four GGUF subchecks lacked fixtures. Four targeted Metal kernels passed
separate debug-layer and shader validation runs.
