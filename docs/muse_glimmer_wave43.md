# Wave 43 — Reuse up to an eight-token boundary after the first chunk

A conversation often grows by about 57 tokens per one-line edit. Rounding
the shared prefix down to 128 rows can reread more history than the new
request adds. Set `WARPGRID_MG_FINE_APPEND=1` in the
[single-slot INT4 setup](muse_glimmer_m3_ultra.md). Check for
`fine_append=1 requested=1` at startup. This option defaults off.

The previous and current prompts must end in the same partial chunk
after at least one full 2,048-token chunk. The previous final call must
have at least 385 rows. The old prompt must match in full, excluding any
generated continuation. Round its end down to a multiple of eight. Use
that position only if the resulting suffix is 33–128 rows. The alignment
preserves complete four-query GQA groups. The server keeps the attention
and projection plan of the original call and also checks what the slot
actually retains. Every rejection goes through the existing reuse rules.

For example, a prompt growing from 3,089 to 3,146 can keep 3,088 tokens
and compute 58. The 128-row grid keeps 3,072 and computes 74.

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
  --lines 192 --steps 32 --seed 1760 --inplace-reuse exact+tiled \
  --short-tiles --append-tiles --partial-tiles --fine-append \
  --out wave43.jsonl
```

For a control omit `--fine-append` and use a separate file. Compare each
request's prompt, ID, first-logit and response digests. The final
request also gets a fresh server. Use ordinary builds for timing.

A private Metal 4 probe on the 80-core M3 Ultra checked 52 synthetic
extensions against fresh computation, including 46 with the assistant
and 6 target-only. In 3 cases the preceding request had itself
resumed. All matched on retained cache state, final scores, the first
token and the subsequent generation check. The probe examined
5,658,156,544 BF16 entries and 10,506,496 FP32 scores in total.
Each case checked all 202,048 scores of the first generated token.
These counts describe the numerical tests, not independent timing pairs.
