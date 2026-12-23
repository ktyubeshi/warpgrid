# Wave 44 — Append within a short final INT4 projection

After the first 2,048 tokens, some prompts end with a short call using
direct packed INT4 projections. Two independent options let strict
appends reuse earlier rows of that call. Both default off. Add them to
the [single-slot INT4 settings](muse_glimmer_m3_ultra.md). The counts
below are relative to the last aligned chunk boundary.

| Variable set to 1 | Both original lengths | Reuse grid | New physical rows | Attention splits |
|---|---:|---:|---:|---:|
| `WARPGRID_MG_DIRECT32_APPEND` | 129–256 | 32 | 65–128 | 4 |
| `WARPGRID_MG_DIRECT64_APPEND` | 257–384 | 64 | 33–128 | 1 |

The server requires a complete match of the old prompt and at least
eight added tokens. The 32-row option can retain one less panel to keep
the down projection and assistant FC above the split-K threshold. It
checks the reduction path and available scratch. The 64-row option
requires unsplit attention. Neither option crosses projection bands.
A 171 to 228 extension computes 68 rows, and 304 to 361 computes 105.
Use each option independently of [fine append](muse_glimmer_wave43.md).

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
  --short-tiles --append-tiles --partial-tiles --direct32-append --direct64-append \
  --out wave44.jsonl
```

For a control omit `--direct32-append --direct64-append` and use a separate file. Compare each
request's prompt, ID, first-logit and response digests. The final
request also gets a fresh server. Use ordinary builds for timing.

A private Metal 4 probe on the 80-core M3 Ultra checked 48 synthetic
extensions against fresh computation, including 46 with the assistant
and 2 target-only. In 2 cases the preceding request had itself
resumed. All matched on retained cache state, final scores, the first
token and the subsequent generation check. The probe examined
1,231,514,112 BF16 entries and 9,698,304 FP32 scores in total.
Each case checked all 202,048 scores of the first generated token.
These counts describe the numerical tests, not independent timing pairs.
