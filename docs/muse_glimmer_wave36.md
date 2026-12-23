# Wave 36 — Reuse an exact prompt and a later edited suffix

`WARPGRID_MG_INPLACE_REUSE=exact+tiled` combines the opt-in
[exact first-token replay](muse_glimmer_wave28.md) and
[128-row prefill reuse](muse_glimmer_wave27.md). Set
`WARPGRID_MG_PREFIX_SNAPS=off` for in-place operation. Each feature
retains its original eligibility checks and falls back independently.
An unsupported tile route can still replay a greedy request. Check the
single startup line for the effective mode. Unset the reuse option to
restore ordinary full-chunk alignment.

An exact replay keeps both the previous prompt length and the end of
the last **non-final** prefill chunk. This matters on a chunk boundary.
If a subsequent request extends a 4,096-row prompt, the final 2,048-row
call may have different semantics from an intermediate call. An edit
invalidates the saved first token before forwarding. A compatible
resumed final tile can seed a new replay only after the entire original
call is covered. Retention is checked on each request, including replays.
The ordinary binary retains no extra logits or generated text.

## Verification

The scripted host worker runs with exact replay, both features and a
model without tile support. With both features it observes 4,096 on
a repeat, 2,048 on an extension and 3,584 on a same-size late edit.
It also tests a new replay after the edit, sampling and failed DF2
flushes. To test real INT4 weights, use a fresh private output directory
and run the two orders in separate server processes.

```sh
make -j8 tests/test_host tools/mg_server_probe
tests/test_host --filter muse_glimmer_metal_greedy_replay_worker
python3 -B -m unittest bench.tests.test_mg_wave17_cache bench.tests.test_mg_wave17_long
python3 -B tools/mg_wave17_long.py --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
  --length 131072 --max-seq-len 135168 --tokens 128 --seed 1729 \
  --inplace-reuse exact+tiled --out "$out/forward.jsonl"
python3 -B tools/mg_wave17_long.py --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
  --length 131072 --max-seq-len 135168 --tokens 128 --seed 1729 \
  --inplace-reuse exact+tiled --edited-first --out "$out/reverse.jsonl"
```

The driver checks the requested route and each observed partition.
It adds a fourth request to replay the edited prompt. Compare each
edited result to the other process's fresh output, including the
prompt, first logits, all generated IDs, content and stop reason.
For these inputs the planned suffix contains 512 rows. The CPU
planner alone cannot certify the Metal execution.
