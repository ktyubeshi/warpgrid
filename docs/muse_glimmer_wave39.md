# Wave 39 — Keep the original final panel on small C++ edits

A follow-up can add only 57 tokens to a prompt whose final 2,048-token
chunk is still growing. The [append rule](muse_glimmer_wave38.md) will
retain most of that chunk but it normally recomputes at least 385 rows
to keep the same large projection. With an explicit opt-in, this change
can also preserve the last, partly filled projection panel.

## Where it applies

Start with the one-slot M3 Ultra INT4 configuration from
[Wave 37](muse_glimmer_wave37.md). The options are off by default.

```sh
export WARPGRID_MG_OPT_PROFILE=m3_ultra
export WARPGRID_MG_PREFIX_SNAPS=off
export WARPGRID_MG_INPLACE_REUSE=exact+tiled
export WARPGRID_MG_SHORT_TILED_PREFILL=1
export WARPGRID_MG_APPEND_TILED_PREFILL=1
export WARPGRID_MG_PARTIAL_TILED_PREFILL=1
./warpgrid --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
  --max-slots 1 --max-chunk 2048 --max-seq-len 32768 --host 127.0.0.1 --port 8080
```

Check the startup selections for all requested modes. The partial option
requires the short option. A same-length final edit can use this path
without the append option. A growing conversation also needs the append
option. Unset the partial option to restore Wave 38.

## Why the tail matters

Consider a 3,072-token prompt and a new one of 3,224 tokens. The cold
second call starts at 2,048 and processes 1,176 rows. Skipping 1,024
unchanged rows leaves one 128-row panel and the same final 24 rows.
The target still uses the cold projection plan for 1,176 rows and the
cold unsplit attention plan starting at 2,048. It reads and writes only
the actual 152 rows starting at 3,072. The matching draft context commit
keeps that same plan even if it runs after the forward scope has exited.

- Only completed calls are eligible. A growing turn requires an exact
  match through the previous prompt and at least 512 rows in its last
  call. No generated or discarded row can increase the certified prefix.
  The usual target and draft KV retention limits still apply.
- The new final call must start on a 2,048 boundary at or after position
  2,048 and contain 513 to 2,047 rows. The skip is a positive multiple
  of 128. Wave 39 used this override for suffixes of 128 to 384 rows.
  [Wave 41](muse_glimmer_wave41.md) extends it down to 17 rows.
  Larger suffixes already use the ordinary large prefill kernels.
  A complete 2,048-row call continues to use the Wave 37 rule.
- Every complete panel keeps its original 128-row kernel. The 1–32,
  33–64 and 65–127 row tails still use the 32, 64 and 128-row kernels
  respectively. The offset also preserves groups of four attention
  queries. The model checks the required pipelines and thread limits.
- The scope accepts only slot zero with a final readout. A KV-only call,
  changed start, wrong length or reused scope is an error. Marker checks
  cover both the target and the draft commit. They are diagnostic only.

## Reproduce the checks

```sh
make -j8 tests/test_host tests/test_mg_metal_commands tools/mg_server_probe
tests/test_host --filter muse_glimmer_tiled_prefill
tests/test_mg_metal_commands
python3 -B -m unittest bench.tests.test_mg_wave17_long bench.tests.test_mg_wave17_session
python3 -B tools/mg_wave17_session.py --model "$MODEL" --dflash2 "$DRAFT" \
  --length 16384 --max-seq-len 32768 --short-tiles --append-tiles --partial-tiles \
  --out "$out/growing.jsonl"
```

Use an empty output directory. The growing session exercises interactions
with other cache paths. The small-edit workload is needed to guarantee
partial final calls. Confirm actual short-final dispatch, verify the
visible history and check the final prompt in a fresh process.

## Device evidence before server integration

On the M3 Ultra, a standalone model probe compared a fresh prefill
with a resumed final call at 21 shapes. It generated an old answer
first and checked another DF2 K=7 round after the resume. The cases
included original call lengths 513 and 2,047, suffixes of 128–384
rows and tail sizes 1, 32, 33, 64, 65 and 127 following one and two
full panels. Two cases started at offsets 8,192 and 10,240 to exercise
sliding KV storage. Both last-logit readout and GPU greedy readout
were covered.

All 21 matched on the checked target and assistant KV, feature taps,
all 202,048 initial logits per case and the subsequent draft and
verification results. This covers 2,624,935,936 BF16 comparisons,
including repeat checks of the retained region. These are correctness
tests on the model. Server selection and end-to-end speed require
separate checks.

### A short edit on every turn

```sh
python3 -B tools/mg_wave17_edits.py --model "$MODEL" --dflash2 "$DRAFT" \
  --draft-k 7 --lines 192 --steps 32 --max-seq-len 32768 --tokens 128 \
  --short-tiles --append-tiles --partial-tiles --out "$out/edits.jsonl"
```

Use `--plan` with a separate output path to check capacity with
canonical replies and no Metal inference. The measured run asks for one
updated C++ function per turn and passes the actual visible reply to the
next request. The checker accepts whitespace variations separately from
exact formatting and requires one line, the expected signature, operand
and operator, and a normal stop. It never executes the reply. A separate
process recomputes the final prompt. The first load, later turns and
fresh reference have different histories and should be reported separately.

### Device results with the server

The Wave 39 build at `f9c6fba` passed 428 Python tests, 441 host checks,
the mock Metal command test and 103 Metal tests. Four host checks for
third-party GGUF files skipped their internal assertions because the
fixtures were absent. Four targeted kernels also passed with each of
Metal debug and shader validation enabled.

The workload above grew from 3,089 to 4,856 tokens. All 32 responses in
each build contained the requested function. Prompt digests, generated
IDs, first logits, both response channels and stops matched across
builds. Each final request also matched its own fresh process.

| Probe | Total prefill rows | Repeated rows | Median to text after turn 1 (s) | Sum of 32 HTTP times (s) |
|---|---:|---:|---:|---:|
| Wave 36 | 37,008 | 32,152 | 3.265 | 99.72 |
| Wave 38 | 15,376 | 10,520 | 1.558 | 54.46 |
| Wave 39 | 10,000 | 5,144 | 1.055 | 43.12 |

These are individual diagnostic sessions. The measurements cover a
specific editing pattern, with no independent process pairs for timing.
See [continued edits](muse_glimmer_session.md) for the 16K case.
