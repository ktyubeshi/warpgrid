# Wave 45 — Extend a conversation below 2,048 tokens

Set `WARPGRID_MG_FIRST_APPEND=32` or `128` in the
[single-slot INT4 setup](muse_glimmer_m3_ultra.md). Both use complete
32-query groups in the original legacy prefill attention. The wider
setting also retains the original 128-row projection panel boundaries.
The default is off.

The previous prompt needs at least 385 tokens. The new prompt must extend
the full prompt by 33–128 tokens and stay below 2,048. Only a completed
turn can supply a prefix. Round the original length down to the selected
grid and compute the suffix with the original cold projection plan.

When the first prompt grows across the 2,048 boundary the attention
path changes. The two paths apply scaling and BF16 rounding at different
points in the calculation. The server processes the first chunk again,
even when all earlier tokens match. A 2,033 to 2,090 extension processes
2,048 and then 42 rows. Subsequent extensions can reuse the full chunk.

## Checks

Use dynamic weights with prepack and resident BF16 off, the original
2,048-token chunk and command boundaries, and plain generation or fixed
K=7 INT4 DFlash2. Unset the new variable(s) and restart to disable the
change. For an HTTP check with a new output file, set `MODEL` and
`DRAFT` to the two local snapshots, then run

```sh
make -j8 tools/mg_server_probe
python3 tools/mg_wave17_edits.py \
  --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
  --max-seq-len 32768 --max-chunk 2048 --tokens 128 \
  --lines 21 --steps 25 --seed 1760 --inplace-reuse exact+tiled \
  --short-tiles --append-tiles --partial-tiles --first-append 32 \
  --out wave45.jsonl
```

For a control omit `--first-append 32` and use a separate file. Compare each
request's prompt, ID, first-logit and response digests. The final
request also gets a fresh server. Use ordinary builds for timing.

A private Metal 4 probe on the 80-core M3 Ultra checked 81 synthetic
extensions against fresh computation, including 67 with the assistant
and 14 target-only. In 6 cases the preceding request had itself
resumed. All matched on retained cache state, final scores, the first
token and the subsequent generation check. The probe examined
7,414,617,088 BF16 entries and 16,365,888 FP32 scores in total.
Each case checked all 202,048 scores of the first generated token.
These counts describe the numerical tests, not independent timing pairs.

Two additional sessions used 21 helpers with 25 turns and 95 helpers
with 16 turns. Both alignments and the control agreed with 41 individual
fresh runs on all 1,847 generated IDs, 8,283,968 first-token scores and
both response channels. Four cancelled generations on the combined
first, direct and fine paths recovered with empty slot state and matched
eight fresh follow-ups. Those checks used a candidate diagnostic build.

## Changes of request shape

A second scripted test starts at 1,908 tokens and goes through a
repeat, a branch change, short appends and the first full chunk.
The two runs matched for all 12 requests on input, generated IDs
(1,008 in total), both response channels, first-token logits and stops.
They also matched an independent fresh server on the last request.
Both runs answered all 12 coding tickets exactly. The following counts
come from diagnostic traces. The two configurations differ in multiple
options, so use this check to verify how the paths work together.

| Turn | Prompt length | Rows with exact replay | Rows with the append options |
|---|---:|---:|---:|
| 2 | 1,981 | 1,981 | 93 |
| 3 | 2,022 | 2,022 | 70 |
| 4 | 2,113 | 2,113 | 2,113 |
| 5 (repeat) | 2,113 | 0 | 0 |
| 7 | 2,276 | 228 | 100 |
| 10 | 2,239 | 191 | 95 |
| 12 | 2,412 | 364 | 108 |
| All 12 turns | | 9,702 | 5,382 |

Turn 4 deliberately reprocesses the input at the attention boundary.
Reproduce this diagnostic in a directory with no earlier output files.

```sh
run_mixed_edit_probe() {
  python3 -B tools/mg_wave17_mixed.py --model "$MODEL" --dflash2 "$DRAFT" \
    --draft-k 7 --fixture-size 48 "$@"
}
run_mixed_edit_probe --inplace-reuse exact --out mixed-control.jsonl
run_mixed_edit_probe --inplace-reuse exact+tiled --short-tiles --append-tiles \
  --partial-tiles --first-append 32 --direct32-append --direct64-append \
  --fine-append --out mixed-append.jsonl
python3 -B tools/mg_wave17_mixed.py --compare mixed-control.jsonl mixed-append.jsonl \
  --out mixed-checks.jsonl
```
