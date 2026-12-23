# Eight-row INT4 verification on M3 Ultra

Set `WARPGRID_MG_EIGHT_ROW=1` before starting WarpGrid to try a set of
specialized Metal kernels for Muse Glimmer. This setting is independent
of [GPU Tree walk and prompt reuse](muse_glimmer_wave99.md). It also
works with the ordinary greedy DFlash-2 chain. Unset the variable and
restart to restore the original pipelines. The default is off.

The supported configuration uses one slot on an Apple M3 Ultra, a
precompiled Metal 4 library, the M3 Ultra profile, dense INT4 weights
for both models, and K7. Leave the SG8, split, fusion and normalization
controls at their defaults, with prepacking and resident BF16 disabled.
An eligible target has 52 layers, hidden size 6,656, intermediate size
19,968 and vocabulary size 202,048. The loader checks the individual
target and assistant shapes and buffers. The seven optional pipelines
are published together after checking SIMD width and thread limits.

The startup line `[mg-eight-row] requested=1 enabled=1 reason=ok` means
the pipelines were installed. An unsupported route, weight layout,
assistant or pipeline limit leaves the original path available. Check
the logged reason when `enabled=0`. An unset flag produces no startup
line. Loading the pipelines does not guarantee that a particular
request reaches an eight-row round.

## Which operations change

Only a full, hook-free greedy verification of eight rows can use the
specialized target kernels. A K7 chain uses the anchor and seven
proposals. A tree with seven nodes uses the anchor and those seven
nodes, even when some proposals are siblings. The number of accepted
tokens can be smaller.

The kernels specialize the target QKVG and output projections, Down,
and the paired Gate and Up projection. The assistant can reuse Gate
and Up for a full eight-row draft. The fixed split reductions and the
following normalization preserve the original split counts. The final
Down retains its ordinary epilogue. Prefill, scalar decode, shorter
verification rounds, attention and the language model heads keep their
original paths. For the comparison use N7 and leave the attention
policy fixed.

## Compare identical work

Use local snapshot directories for `MODEL` and `DRAFT`. Use a fresh
output directory outside the checkout. Run one measurement at a time.
The diagnostics and timed runs below use the same binary and inputs.
Each draft route has an independent control with the flag off.

~~~sh
umask 077
make -j8 warpgrid
OUT=$(mktemp -d)
run_eight_row_comparison() {
    python3 -B tools/mg_tree_bench.py --binary ./warpgrid \
        --model "$MODEL" --assistant "$DRAFT" --check-prompts \
        --variants plain chain7 tree7-gpu tree7-single \
        --cases edit ja --tokens 128 --seed 1760 --max-seq-len 65536 \
        --eight-row --pair-eight-row "$@"
}
run_eight_row_comparison --trace --warmup 0 --repeat 1 --pairs 1 \
    --out "$OUT/trace"
run_eight_row_comparison --warmup 1 --repeat 2 --pairs 10 \
    --out "$OUT/timed"
~~~

The driver requires at least one eight-row round for each paired
trial. It compares token IDs, stop reasons, round shapes, committed
paths and wait counts. With all three options (`--trace`, `--eight-row` and
`--pair-eight-row`), it also checks the ordered host dispatch markers
for the five-layer assistant and 52-layer target. There are 419 markers
for each full round. Five assistant gates precede the target layers,
which produce eight markers each except the last with six. The driver
checks the entire process log and records the count in
`processes.jsonl`. Use one repeat for attribution to a single trial.
Each diagnostic control must emit zero specialized markers. The
ordinary timing runs must be free of dispatch traces.

Keep diagnostic timings out of speed comparisons. Inspect
`candidate_consistent`, `plain_exact` and `issues` in `summary.json`.
Check every difference before interpreting a speed ratio. A match
against a route's own control cannot establish equivalence across
different attention shapes.

Use `vs_eight_row_off` for the same-route comparison. The two speed
ratios cover request time and decode time including any tail flush.
A ratio above one means faster execution. The driver uses medians
within each process and gives equal weight to the selected cases.
The CLI measurement excludes model loading and HTTP transport. Check
first visible content separately on a warm streaming server.
