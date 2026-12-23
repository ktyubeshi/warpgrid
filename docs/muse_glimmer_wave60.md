# Wave 60 — Verify a branching DFlash2 draft on M3 Ultra

This is an **opt-in experiment** for one greedy text request. Leave the
tree settings unset to run the normal chain. Both CPU and GPU trees
can change greedy output. See the [8K example](#a-reproducible-difference-at-8192-tokens). A tree can commit more tokens
from one verification when a lower-ranked proposal is correct. A branch
also consumes a row that the chain could have used for another depth.
Measure the entire request, including short final rounds and cache writes.

Wave 44 on this branch already denotes [direct INT4 appends](muse_glimmer_wave44.md).
This experiment builds on the [Wave 14 observations](muse_glimmer_wave14.md)
and the [synthetic planner checks](muse_glimmer_tree_plan.md). The tree
code is independent of the other model backends.

## Controls

Set the following variables before loading the model. Restart the
process after changing them.

| `WARPGRID_MG_TREE_MODE` | Behavior |
|---|---|
| unset or off | Existing execution. No tree scratch or tree pipeline creation. |
| shadow | Collect the original proposal evidence in a diagnostic JSONL run. Verification stays on the chain. |
| split | Keep the seven actual chain inputs and use separate commands for scores, verification and gather. |
| cpu | Score on Metal, wait for the scores, plan on the CPU, then submit verification. |
| gpu | Score, plan and verify within one command buffer. Gather in a second command by default. |

The optional [GPU walk](muse_glimmer_wave99.md) can select and gather
the accepted rows in the verification command. The [absolute-position
attention experiment](muse_glimmer_wave78.md) is a separate option
for eight-row verification.

Set `WARPGRID_MG_TREE_NODES` to 7 or leave it unset. The draft depth
is seven. Seven proposal nodes and one anchor make eight physical
rows. At most eight logical inputs enter the cache per verification.
An accepted edge and the final prediction are counted separately.
A non-first selector rank need not mean a different parent. Inspect the
walk for an actual non-contiguous commit.

The live route requires the M3 Ultra INT4 profile and device, precompiled
Metal 4, a matching INT4 assistant, 2,048-token chunks, one slot, fixed K7,
dynamic weights, default verification projections and no snapshots.
Disable lookups, W8, n-grams, prepacking, profiling, resident BF16
and explicit layer grouping. A requested profile may be disabled
at startup. Check the effective mode and reason in the startup record.
Do not combine the live route with the Wave 14 shadow.

A compatible process can still use ordinary verification for a particular
round. Examples include sampling, active grammar, logits-dependent budget
handling, short tails and insufficient context. Detailed width traces
record the reason where the speculative route is considered. The
tree-specific counters distinguish CPU, GPU and split verification.
A startup message alone is insufficient to establish that any branch ran.

## State and failure handling

The assistant returns seven Top16 rows. Score all possible predecessor
choices, then build a bounded tree. Each node has a parent, depth and
ancestor mask. A separate packed path maps a logical depth to a physical
row. Rotation and the sliding-window lower bound use the logical position.
Every node attends to the pre-existing prefix, its ancestors and itself.
Keys and values for private candidates stay out of the normal rings.
The verifier uses the original number of physical rows for projection and
attention selection, even when the chosen path is shorter.

Start at the anchor and follow a child only when it matches the target
prediction. Gather the accepted **inputs** from every layer's private
K/V and the five assistant tap buffers. The last prediction becomes
the next anchor. In the default GPU route, the gather also updates
assistant history. The optional GPU walk can carry the projection over
to the start of the next command. Check completion of the target writes
and validate the path before publishing the result. The server records
only committed positions in the reuse watermark. On cancellation,
invalid plan, command failure or inconsistent commit, discard the slot
state. Do not retry a partially submitted round on top of it.

## Reproduce

Set MODEL and DRAFT to the local INT4 target and assistant snapshots.
Set OUT to a fresh private directory. Do not commit real prompts,
candidate IDs, response text or token dumps. Keep other GPU work idle.
These commands build the ordinary server and its independent probe.

~~~sh
umask 077
make -j 8 warpgrid tools/mg_server_probe
make test
mkdir -p "$OUT"
python3 -B tools/mg_tree_bench.py --binary ./warpgrid \
    --model "$MODEL" --assistant "$DRAFT" --suite smoke --tokens 128 \
    --seed 1760 --pairs 1 --warmup 0 --check-prompts --trace \
    --out "$OUT/trace"
~~~

A trace checks every executed tree against the Python planner and walker.
`WARPGRID_MG_TREE_TRACE=1` is for a diagnostic JSONL run only. Do not use
that run for speed claims. The split control includes tree attention,
gather and immediate commit. All three contribute to its overhead.
The GPU route's verify wait includes draft and search.

~~~sh
python3 -B tools/mg_tree_bench.py --binary ./warpgrid \
    --model "$MODEL" --assistant "$DRAFT" --suite smoke --tokens 128 \
    --seed 1760 --pairs 10 --warmup 1 --out "$OUT/timing"

python3 -B tools/mg_tree_bench.py --binary ./warpgrid \
    --model "$MODEL" --assistant "$DRAFT" --suite code-holdout --tokens 512 \
    --variants plain chain7 tree7-gpu --seed 1760 --pairs 10 --warmup 1 \
    --out "$OUT/code"
~~~

For exact-length inputs, use --cases prefix-8k or --cases prefix-32k.
The runner compiles a tokenizer helper, then verifies each measured
prompt's ID digest and actual token count. For version controls, use
--baseline-binary with a pre-tree executable and --variants plain chain7
--default-off --warmup 0 --check-prompts. Time to the first engine prediction
excludes model load. Record the filesystem cache temperature.

## Reuse and cancellation

Build the ordinary and diagnostic servers from the same sources. The
first pass tests CPU and GPU modes against K7 with fine append disabled
and enabled. It composes edits, repeats, revisions and returns. It also
checks unsupported requests and requests following a disconnect.
The second pass replays the fixed workload with ordinary HTTP streaming.

~~~sh
rev=$(git rev-parse HEAD)
python3 -B tools/mg_tree_http.py --binary ./tools/mg_server_probe --probe \
    --model "$MODEL" --assistant "$DRAFT" --revision "$rev" \
    --steps 3 --lines 192 --tokens 128 --seed 1760 --out "$OUT/probe"
python3 -B tools/mg_tree_http.py --binary ./warpgrid --reference "$OUT/probe" \
    --model "$MODEL" --assistant "$DRAFT" --revision "$rev" \
    --steps 3 --lines 192 --tokens 128 --seed 1760 --pairs 10 --out "$OUT/http"
~~~

The application has separate notions of the first generated token,
the first visible content and HTTP completion. Streaming intervals
are not individual decode times. Keep each whole session together
when resampling process pairs. A higher paired speed ratio is faster.
For the HTTP p95 ratio, a value above one means a slower tail.

## Initial checks on M3 Ultra

The five development prompts use seed 1760 and 128 generated tokens
each. Both planners produced exactly the K7 token IDs for all five
prompts, including the short final rounds. The 158 full tree checks
included 106 with branches and 26 with a non-contiguous commit. These
counts are for **each** planner. Total speculative rounds, including
fallback, were 181 on K7 and 166 on either tree. The copy case needed
an extra round. This is a correctness run with readback enabled.

Compare K7 with ordinary single-row greedy decoding separately.
On the Japanese prompt the first difference occurs at output index
34, on the story at 22 (zero-based, including the prefill prediction).
At those two positions we replayed the selected path in an ordinary
eight-row call from the same state. All 202,048 scores on the selected
row agreed with the corresponding tree result. The Japanese winner
could change with width alone. On the story the prior speculative
history was sufficient to change it. These checks do not establish
single-row equivalence on other prompts.

## A reproducible difference at 8,192 tokens

**Keep the tree disabled when exact agreement with K7 is required.**
The same width does not guarantee the same output. For a small
reproducer, run the following command with the same build as above.
The expected exit status on our M3 Ultra was 2. Keep the output
directory for inspection.

~~~sh
python3 -B tools/mg_tree_bench.py --binary ./warpgrid \
    --model "$MODEL" --assistant "$DRAFT" --cases prefix-8k \
    --variants plain chain7 chain7-split tree7-cpu tree7-gpu \
    --tokens 128 --max-seq-len 65536 --seed 1760 --pairs 1 --warmup 0 \
    --check-prompts --trace --out "$OUT/prefix-8k"
~~~

Plain, chained K7 and the split control agreed. Both tree planners
first differed from K7 at zero-based generation index 21 (input
position 8,212). They agreed with each other. An additional eight
shorter tests, covering code, tool calls, Japanese and stories, gave
the same 1,024 tokens as K7 per planner. On the 32,768-token copy
case the GPU tree, K7 and plain agreed for all 128 tokens. These
cases do not imply a safe cutoff.

A separate instrumented replay explains the failure. The first two
K7 and tree rounds committed seven and eight inputs. The next round,
at 8,207, committed one with K7 and four with the tree. At 8,208 the
target KV history was still identical. In the first sliding attention
layer, 53 of 4,096 values differed. At 8,212 both methods attended
to the same 2,048 causal keys. The two-query groups used for the
partial sums started reading at 6,165 and 6,164 respectively. The
first attention layer now differed at 108 values. Of the 202,048
final scores, 202,044 differed, with maximum absolute difference
0.112698, relative L2 error 0.002170 and a different winner.

Replaying the chosen inputs through **ordinary** eight-row verification
with the tree round boundaries reproduced the target and assistant KV
and all final scores on both rows. Keeping the tree history and moving
the current query to row zero recovered the K7 winner. On the later
row some earlier target KV values already differed. A comparison of
winners alone would miss that difference.

## What the diagnostic server checked

Each of K7, CPU tree and GPU tree ran with Fine Append disabled and
enabled. For 42 completed requests we compared a warm response with a
new process fed the same request. Generated IDs, the first full FP32
score vector, response channels and stop conditions matched. The six
post-disconnect requests reused zero tokens. Another 18 requests
tested the ineligible paths. The server check compares each route
to its own cold execution. Only the first full vector is saved.

## Interpretation and rollback

Use exact paired token sequences and equal stop reasons for speed
comparisons. Check plain separately from chained K7 and report
the first differing position without assuming that a known difference
explains another one. The default smoke suite is for development.
Keep the code holdout separate. A positive test needs reproducible
improvement without unresolved changes in output or state.

To restore the existing chain, unset `WARPGRID_MG_TREE_MODE`,
`WARPGRID_MG_TREE_NODES`, `WARPGRID_MG_TREE_TRACE` and `WARPGRID_MG_W14_TREE`,
then restart with a fresh slot. The prefix-reuse controls are independent.

## Wider tree experiment

For a separate experiment use `WARPGRID_MG_TREE_NODES=15` with the
CPU or GPU planner. This keeps the seven draft levels and expands
target verification to 16 physical rows. Split mode requires seven
nodes. The logical path still fits in eight inputs. Private tree
scratch on the tested configuration rose from 433,208 to 859,288 bytes.
These byte counts exclude ordinary model and KV storage.

~~~sh
python3 -B tools/mg_tree_bench.py --binary ./warpgrid \
    --model "$MODEL" --assistant "$DRAFT" --suite smoke --tokens 128 \
    --variants plain chain7 tree15-cpu tree15-gpu --seed 1760 \
    --pairs 1 --warmup 0 --check-prompts --trace --out "$OUT/wide"
~~~

**Expected numerical differences on the test machine.** Both planners
agreed with each other. Copy, edit and JSON matched K7. On the Japanese
prompt the wider tree first differed from K7 at index 34 and from
single-row greedy at 43. For the story these indices were 22 and 110.
The runner returned status 2. Do not count these runs as speed wins.
Unset `WARPGRID_MG_TREE_NODES` to restore N7, or disable the tree entirely.
