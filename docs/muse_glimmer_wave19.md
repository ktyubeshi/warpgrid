# Wave 19 — Reuse prompt tokens during three-row verification

The Metal server and the CLI generation benchmark with JSONL output now
accept an opt-in `narrow` route. It works with one greedy request and the
M3 Ultra INT4 profile. It keeps the existing target verification and
uses a prompt continuation in place of two assistant predictions when
the match reaches 16 tokens. The target still verifies both tokens and
can reject either. The remaining output budget must allow three tokens,
including the correction or bonus. The cursor is tentative until commit.

```sh
WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_ATTN_SPLIT_KV=decode \
WARPGRID_MG_W8_ROUTE=narrow ./warpgrid --model "$MODEL" \
  --dflash2 "$DRAFT" --draft-k 2 --max-slots 1 --max-seq-len 65536 \
  --max-chunk 2048 --host 127.0.0.1 --port 18761
```

Use the stock chained DF2 path, no prepacking or resident expansion,
the standard single-token attention path and Multi-M through at least
three rows. The older lookup route must be off. Invalid settings disable
the history route. The effective width is always three in this mode.
The ordinary non-JSONL CLI benchmark does not use W8. To return to
aligned k=2, set `WARPGRID_MG_W8_ROUTE=off`. The application defaults
remain unchanged.

## Measurements

M3 Ultra, 80 GPU cores, 512 GB, Metal 4.0, INT4 pair. The CLI used
six balanced process orders per case, one warm-up and one measured
request per process. Each request produced 128 tokens. Decode timing
covers the 127 tokens after prefill. The measured intervals exclude
model loading. All 54 trials agreed with the corresponding plain
generation in full prompt IDs, generated IDs and stop reason.

| Input | Input tokens | Plain tok/s | Aligned k=2 tok/s | Narrow tok/s | Aligned total ms | Narrow total ms | Narrow rounds per trial |
|---|---:|---:|---:|---:|---:|---:|---:|
| Copy | 610 | 39.84 | 73.05 | 77.85 | 3340 | 3224 | 23 |
| Edit | 789 | 39.22 | 70.78 | 75.09 | 3719 | 3591 | 22 |
| JSON | 659 | 39.78 | 77.95 | 84.63 | 3267 | 3141 | 28 |

Narrow removed 438 assistant calls across 18 requests. Both proposed
tokens were accepted each time. Median decode time fell 5.7–7.9% from
aligned k=2, and median total time fell 3.5–3.8%. A separate 256-token
screen on a C++ type edit and a JavaScript route change triggered one
prompt round and zero respectively. The C++ proposal was rejected.
Keep the option workload-specific.

The diagnostic server ran 11 requests per mode. All nine greedy
responses per mode agreed in channel hashes, consumed token digests,
counts and stop reasons. The replay covered streaming, non-streaming,
natural EOS, an intervening sampled request, cancellation and recovery.
The repeat restored 576 prompt tokens. The sampled and cancelled
requests were checked for control flow only.

## Reproduction

See the [parity screen](muse_glimmer_parity_screen.md) for command-line
and server checks. The repeated table uses the following invocation.

```sh
out=$(mktemp -d)
python3 tools/mg_parity_screen.py --binary ./warpgrid --model "$MODEL" \
  --assistant "$DRAFT" --out "$out/core" --cases copy edit json \
  --variants k2_decode k2_narrow --require k2_narrow:w8_suffix_rounds \
  --tokens 128 --pairs 6 --repeat 1 --warmup 1
```

For longer input, use `--cases 2k 8k`. For the two distinct edits use
`--cases edit_cpp edit_js --tokens 256` without the positive dispatch
requirement. The server prints the per-request DF2 and suffix round
and acceptance counts to stderr for the opt-in route.
