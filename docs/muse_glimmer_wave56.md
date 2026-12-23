# Wave 56 — Check every edit against an independent reference

There are three ways to check the synthetic editing workload. Use the
normal server to measure latency separately. Each probe below captures
diagnostics unavailable on a normal server.

| Options | Comparison | New processes after the warm session |
|---|---|---:|
| No new option | Last edit against a fresh replay | 1 |
| `--fresh-each` | Every actual request against its own fresh replay | One per edit |
| `--reference FILE` | Every request against an earlier recorded session | 0 |

## Check every turn of a short session

Set `MODEL` and `DRAFT` to the INT4 target and assistant snapshots and
`OUT` to a new private directory. Build from one source revision. Run on
an idle machine with a single GPU job.

~~~sh
make -j 8 tools/mg_server_probe
mkdir "$OUT"
for mode in base fine
do
  set --
  if [ "$mode" = fine ]
  then
    set -- --fine-append
  fi
  python3 -B tools/mg_wave17_edits.py \
    --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
    --max-seq-len 32768 --max-chunk 2048 --tokens 128 \
    --lines 192 --steps 32 --seed 1760 --inplace-reuse exact+tiled \
    --short-tiles --append-tiles --partial-tiles --resident-control \
    --fresh-each "$@" --out "$OUT/$mode.jsonl" || exit 1
done
~~~

The warm session feeds actual visible answers back into the next turn.
After it exits, each new process receives one of those original requests
with the same pre-template messages. A difference at turn 3 must not
change the input at turn 4. Compare the two runs' request and token
hashes before attributing differences to the fine append setting.

The check covers the first next-token FP32 scores across the entire
vocabulary, the argmax, the generated ID digest, the visible and
reasoning channels, output length, stop reason and the expected
one-line C++ edit. Later steps of decode have no full logit vectors
in these reports. The probe does not check the contents of each KV
cache. A completed report needs a successful exit and a final summary
with all requested turns checked. Process start times and diagnostics
make this run unsuitable for an ordinary latency comparison.

## Repeat an incremental conversation

Use a trusted reference from the same workload, including the complete
history sequence and final independent check. The reference is checked
before running the comparison. If the probe binary has changed, supply
`--reference-sha256` with the digest retained when that reference was
recorded. It binds the comparison to the selected file. It cannot
prove the origin of the reference or attest the model weights.

~~~sh
python3 -B tools/mg_wave17_edits.py \
  --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
  --max-seq-len 32768 --max-chunk 2048 --tokens 128 \
  --lines 32 --steps 32 --seed 1760 --grow-to 16384 \
  --inplace-reuse exact+tiled --short-tiles --append-tiles --partial-tiles \
  --reference "$ARCHIVE" --reference-sha256 "$PIN" --out "$OUT/replay.jsonl"
~~~

Use the [long session procedure](muse_glimmer_session.md) to choose
the history and context capacity. The comparison checks digests for
each request and marks `new_cold_run=false`. A hash comparison cannot
give a numerical error on mismatching vectors. Neither archived
comparisons nor per-turn fresh replays can substitute for the original
reference format. Store the reports locally.
