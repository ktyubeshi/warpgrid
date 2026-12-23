# Wave 31 — INT4 verification at up to three rows

The diagnostic compares every FP32 logit written by an actual greedy
call with single-row execution. It runs the target model in a single
slot. It does not load the assistant or use the server cache. The
reference writes rejected rows before overwriting them. A second
control, selected with `--committed`, never writes the rejected rows.
This separates call geometry from the effect of overwrites.

```sh
make -j8 tools/mg_wave17_o
tools/mg_wave17_o --self-test
export WARPGRID_MG_OPT_PROFILE=m3_ultra
export WARPGRID_MG_ATTN_SPLIT_KV=decode
export WARPGRID_MG_INT4_THREE_ROW=linear
export WARPGRID_MG_INT4_THREE_ROW_HEADS=both
export WARPGRID_MG_W8_ROUTE=off
tools/mg_wave17_o --three-span "$MODEL" 1,125,253,1021,1022,2046,2048,2049,4093,4094 --committed > "$out/short.csv"
tools/mg_wave17_o --three-span "$MODEL" 8190,10238,12286,16382,23550,32766 --committed > "$out/long.csv"
tools/mg_wave17_o --three-rounds "$MODEL" --committed < "$out/story2.history" > "$out/story2.csv"
```

Use a clean environment, the stock INT4 layout, single-row GQA off
and the default Multi-M threshold of three. The history input uses the
same private WG17H1 format as `--history`. Only histories with verification
widths up to three are accepted. Synthetic positions refer to the first
verification row after an actual prefill in chunks of at most 2,048 rows.
Each position covers 15 verification rows and 11 committed rows in six calls.
The CSV contains counts, error metrics, margins, routes and positions.
No text, raw token IDs or logits are emitted.

An exit code of 2 means a bitwise difference or an argmax change.
The run also checks the logit allocation guard, finiteness, agreement
with the selected greedy token and repeatability of the initial token.
Inspect the per-call counters. A three-row optimized call on this target
should show 52 QKVG, 52 O, 52 Down and one LM projection. Do not sum
these per-row copies of call counters.

In the private Story K=2 history the aligned configuration reproduced
the scalar logits across 180 verification rows and 110 committed control
rows, including the prior divergence. The negative control with the
default split selection had different results on 29 of the 30 verification
rows in the short sample. All 22 committed control rows matched. These are teacher-forced comparisons. End-to-end
generation, timing and long-prefix server behavior are separate tests.

## Short boundaries

On the M3 Ultra, the ten positions from 1 through 4,094 in the first
span command matched bitwise for all 150 verification rows and all
110 committed rows. There were 52,532,480 comparisons of FP32 logits,
no attention-route changes and no argmax changes. The smallest observed
top-two gap was 0.000324249. These results use the 128-thread projection.
