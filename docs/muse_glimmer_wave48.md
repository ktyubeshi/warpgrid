# Wave 48 — Change the last few tokens of a complete chunk

A small correction at the very end of a full 2,048-token chunk can
keep more of the preceding work. Add `WARPGRID_MG_FINE_EDIT=1` to the
[single-slot INT4 settings](muse_glimmer_m3_ultra.md). Verify
`fine_edit=1 requested=1` at startup. Unset it and restart to return to
the previous behavior.

A prompt must match the previous **length**, reach at least 4,096
tokens and end at a multiple of 2,048. The first mismatch must occur
within its last 64 tokens. The worker checks for a completed greedy
prompt, the recorded boundary of its final call, the actual mismatch
and sufficient target and DFlash2 history. It rounds the matched
prefix down to a multiple of eight, leaving at least 33 rows. That
produces 40, 48, 56 or 64 physical rows. The original attention and
projection choices still see 2,048 logical rows.

The option requires the INT4 M3 Ultra profile, the three tiled prefill
options, exact replay, chained K=7 verification, dynamic weights and the
standard command boundaries. The worker rechecks eligibility at the
point where the model encodes the call. An exact repeat, a different
prompt length, an earlier change or a missing cache uses its existing
path. This option can be tested independently of the short append
options.

## Check a growing 16K conversation

Use the matching INT4 assistant and a new private output path. This test
starts with a short input, appends messages, rewinds a branch and changes
one token in the final chunk. It also verifies the final request on a
fresh server.

```sh
make -j8 tools/mg_server_probe
python3 -B tools/mg_wave17_session.py --model "$MODEL" --dflash2 "$DRAFT" \
  --length 16384 --max-seq-len 32768 --draft-k 7 --max-chunk 2048 \
  --inplace-reuse exact+tiled --short-tiles --append-tiles --partial-tiles \
  --fine-edit --out wave48-session.jsonl
```

Repeat without `--fine-edit` in a separate file. Check the matching
input, generated ID, visible and reasoning text, finish reason and
first-score digests on **every** turn. For the eligible edit the trace
must show a fine edit, the matching short tile and the correct number
of new rows. The immediate repeat should retain the complete prompt.
Use a normal server without trace readbacks to measure response time.

## M3 Ultra checks

An instrumented comparison with independent recomputation covered
24 edits at 4,096, 10,240 and 16,384 tokens. It included single-token
changes, dense suffix replacements, the sliding-window buffer wrap,
21 exact repeats and 6 follow-up appends of 57 tokens. All four
physical row counts were exercised.

All 6,061,440 first-token FP32 scores and 5,249,076,224 checked
BF16 values matched. The chained verification and subsequent cache
checks passed. These counts include repeated observations. This
diagnostic does not measure production latency or establish equality
for other profiles, sampling modes or devices.
