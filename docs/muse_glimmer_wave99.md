# Wave 99 — Reduce CPU waits for GPU Tree DF2 on M3 Ultra

The [Tree DF2 experiment](muse_glimmer_wave60.md) remains off by
default. For a single-slot M3 Ultra INT4 run with an INT4 assistant,
fixed K7 and precompiled Metal 4, the following environment requests
the new path. Keep the other [eligibility settings](muse_glimmer_wave60.md#controls)
unchanged.

~~~sh
export WARPGRID_MG_TREE_MODE=gpu
export WARPGRID_MG_TREE_NODES=7
export WARPGRID_MG_TREE_GPU_WALK=1
~~~

Look for `[mg-tree-gpu-walk] requested=1 enabled=1 reason=ok`.
An unavailable route, optional pipeline or buffer layout leaves the
previous path in place. Check the effective tree mode as well. Unset
`WARPGRID_MG_TREE_GPU_WALK` and restart for the original GPU tree, or
unset all three variables to return to the regular chain. The 15-node
experiment accepts the switch too. It has [known output differences](muse_glimmer_wave60.md).

For a separate comparison of GPU execution time at the same number of
waits, see [eight-row INT4 verification](muse_glimmer_eight_row.md).

## When the CPU waits

| Mode | Waits in one full Tree round | Work at the boundaries |
|---|---:|---|
| Split or CPU | 3 | Scores for the CPU planner, verification, then gather and assistant projection |
| Original GPU | 2 | Verification including draft and planning, then gather and projection |
| GPU walk during generation | 1 | Verification, path selection and target cache writes |
| GPU walk finishing the request | 2 | Verification and target writes, then the final assistant projection |
| GPU walk with an eligible prompt-only terminal | 1 | Verification and target writes. No later request can read the last assistant projection |

The table describes the successful Tree call. Prompt processing, short
tails on the chain, calls with a hook, cancellation and flushing an
ordinary pending projection affect total request counts. An in-flight
hook retains the original ordering. Its GPU round uses two waits.

For the new path a serial Metal encoder executes verification and then
selects the accepted path. The shader checks the input and proposal
indices, topology, ranks, generation stamps and predictions before any
selected rows are copied. It writes the selected target K/V rows for
all 52 layers and compacts the five tap rows. The other candidates stay
in scratch. The extra shared result is 284 bytes. The CPU still checks
command completion, validates the sources, independently walks the tree
and compares the entire decision and round identifiers before publishing
tokens. A mismatch invalidates the request, including its cache.

The assistant needs exactly the accepted number of rows. During
generation, the existing pending commit runs at the start of the next
command, before it consumes the assistant history or overwrites the
taps. This also works when the next call verifies a chain or generates
a single final token. By default, at EOS or a sequence or generation limit the
Tree call submits and checks the projection immediately. A final scalar
token can have an additional projection of its own at the end. Dropping
a cancelled slot discards its unsubmitted Tree projection. Already
submitted work is checked before the slot can be released.

## Skipping an unused final projection on the server

Set `WARPGRID_MG_TREE_PROMPT_ONLY=1` in addition to the three GPU walk
settings above and restart the server. Unset it to restore immediate
projection. It is off by default. This option can remove **one wait per
completed request** when the last round is a full-width Tree verification
that reaches EOS or the requested output limit. It leaves one checked
completion per verification. The CPU reads the decision at that point
and must check it before emitting tokens.

This applies to the greedy N7 server with a fixed draft width, a single
slot, no snapshots, and effective `WARPGRID_MG_INPLACE_REUSE=exact+tiled`.
The previous prompt must be intact and the assistant must cover the
retained window. An in-flight callback, branch reuse, a raw prefix
policy, a short chain tail or a context limit alone keeps the original
behavior. The CLI and regular K7 are unchanged.

For example, suppose the prompt ends at 3,089 and the last round commits
six inputs starting at 3,180. The target history still ends at 3,186.
The next request can reuse at most 3,089 rows. The assistant advertises
coverage only through the first 3,180 rows. The six omitted assistant
rows have no valid contents. The low end of the ring advances as if the
writes had occurred, so this cannot expose an evicted window. A raw
prefix hit at 3,186 would need all six rows, which is why that policy
cannot use this option. No work is moved past the completion notification.

## Moving the assistant projection into the next prompt chunk

When a long request arrives in 2,048-token chunks, a complete chunk
can leave a projection for the assistant to perform. The HTTP worker
normally submits and waits for this work before starting the next
forward pass. To run the queued projection before layer zero of the
next chunk in the same command buffer, set
`WARPGRID_MG_TREE_PREFILL_MERGE=1` alongside GPU walk. The option is off
by default. Remove it and restart to restore separate submissions. It
works independently of `WARPGRID_MG_TREE_PROMPT_ONLY`.

The worker checks eligibility at startup. Look for
`[mg-tree-prefill-config] requested=1 enabled=1`. This indicates the
server can attempt the optimization. Each attempt still requires a
greedy, text-only, single-slot request, fixed K7 and a contiguous
pending projection from a complete, aligned chunk of **this** prompt.
The last chunk may be short. Snapshot reuse, layer-level cancellation
and in-flight hooks keep separate submissions. The check between
target chunks stays in place. A failed command invalidates the worker
and cannot be replayed as an ordinary forward.

The probe logs `[mg-tree-prefill-merge]` after each successful join.
Add `--prefill-merge` to both runs of the HTTP example below. The
runner only requests it for `tree7-single`, validates the logged
positions and sizes against the prompt and the retained assistant
window, and checks the prefill wait counts against `tree7-gpu`. A
prompt too short to exercise the option cannot certify timings.

For example, with a 10,240-token assistant ring and a cold prompt of
12,288 tokens, the first 2,048 tokens fall outside the retained
window. There is no pending projection to consume at position 2,048.
The next four boundaries are eligible. The worker still completes
each target chunk separately and checks the results. Exact replays
perform no new prompt computation.

## Reproduce the comparison

Start with a clean shell. Set MODEL and DRAFT to local INT4 snapshots
and OUT to a fresh, private directory. The runners explicitly configure
each process. Use the same compiled sources for both arms and keep
other work off the GPU.

~~~sh
umask 077
make -j8 warpgrid tools/mg_server_probe
make test-mg-tree-walk
make test
mkdir -p "$OUT"
python3 -B tools/mg_tree_bench.py --binary ./warpgrid \
  --model "$MODEL" --assistant "$DRAFT" --check-prompts --seed 1760 \
  --variants plain chain7 tree7-gpu tree7-single --suite smoke \
  --tokens 128 --max-seq-len 65536 --pairs 1 --repeat 1 --warmup 0 \
  --trace --out "$OUT/trace"
~~~

The synthetic test uses the application library. Run it separately with
`MTL_DEBUG_LAYER=1` and `MTL_SHADER_VALIDATION=1` for Metal validation.
The trace checks CPU and GPU paths, scores and committed inputs. Use
`--cases edit story ja` in place of the suite and test both `--tokens 9`
and `--tokens 10` for the terminal and single-token cases. A short test
with no branching cannot pass the general branch-coverage check.

For ordinary timing omit `--trace`, choose a new output directory and
use `--warmup 1 --repeat 2 --pairs 10`. Read
`aggregate.tree7-single.vs_gpu` in the summary. The verifier checks
identical output, stop reason, round structure and the expected wait
difference against the matching GPU control. Only the diagnostic trace
can check every intermediate proposal. A successful comparison to the
original GPU tree does not guarantee a match to K7 or plain decoding.
The [absolute-position check](muse_glimmer_wave78.md) addresses one 8K
example and remains a separate opt-in.

~~~sh
REV=$(git rev-parse HEAD)
python3 -B tools/mg_tree_http.py --binary tools/mg_server_probe \
  --model "$MODEL" --assistant "$DRAFT" --revision "$REV" \
  --variants chain7 tree7-gpu tree7-single --fine off on \
  --steps 3 --lines 192 --tokens 128 --probe --out "$OUT/probe"
python3 -B tools/mg_tree_http.py --binary ./warpgrid \
  --model "$MODEL" --assistant "$DRAFT" --revision "$REV" \
  --variants chain7 tree7-gpu tree7-single --fine off on \
  --steps 3 --lines 192 --tokens 128 --pairs 10 \
  --reference "$OUT/probe" --out "$OUT/http"
~~~

Build both executables before probing. The probe records the SHA-256 of
the ordinary server next to the tools directory. For a separate build
directory, pass `--timing-binary FILE` to the probe. Keep the executables,
source, runner, snapshots and revision fixed. The ordinary run checks
the matched probe and its request log before launch. Rebuilding the
server requires a fresh probe if the binary changed. A reduced
`--edits-only` diagnostic cannot certify the full timing workload.

Compare `vs_gpu` and `warm_vs_gpu` for each matching pair of options.
Values above one mean higher speed. A timing summary's `recovery` field
describes the probe. The timing pass itself omits cancellations and
fallbacks. For a quick check use two pairs in a separate directory.
Intervals require ten independent pairs per input. The pooled p95
threshold is left undecided with fewer than thirty pairs.

With a single slot and explicit tree mode, the full probe records
three Metal completion counts in `runs.jsonl` under `rows[].counters`.

* `prefill_wait_count` covers admission through the first generated token.
* `decode_wait_count` covers the remaining generation through slot release.
* `wait_count` is their sum.

Reading the counters neither submits work nor waits for completion.
A prior pending projection can count toward the next prefill. No dispatch
line is produced for a request cancelled before the first token.
Compare completed requests on the same inputs, cache policy and round
history. The eager GPU and device walk runs must agree on prefill waits.
The decrease in decode waits normally equals `tree_deferred_commits`.
To check the prompt-only policy, pass `--prompt-only` in **both** HTTP
commands and use fresh output directories. Only `tree7-single` enables
it. For this variant the tool requires both executables to report
`[mg-tree-prompt-only] requested=1 eligible=1` at startup. Each request
still needs a qualifying terminal walk. The probe checks the extra
saved wait against the terminal event
and the shortened assistant extent at the next admission. The ordinary
server omits these events. Use the matching diagnostic run to attribute
a timing difference to this path.
A disconnect can interrupt different rounds, so its counts are reported
separately. The ordinary server leaves these diagnostics off.

Use the full probe for cancellation, failure recovery, resend, edits and
independent cold checks. For a separate growing session, change both
commands to use `--append-only --steps 32 --fine off on direct` and new
directories for the probe, reference and timing. The direct setting adds
both short projection options. Its probe requires evidence of both.
Start with `--variants chain7` for the append controls. With all three
variants and all three settings the probe alone starts 297 processes
to compare 32 warm requests per configuration to independent cold runs.
The ordinary run can use `--warmup-pairs 2` to validate two additional
pairs and exclude them from the speed estimates.

## Initial M3 Ultra sample

This was a same-binary development comparison on one 80-core, 512 GB
M3 Ultra using ordinary CLI timing. Both arms used GPU Tree N7. Each of
five smoke inputs ran in ten independent pairs with alternating order,
one warmup and two measured 128-token generations per process. The
runner checked each measured output against a separate trace. The
12,800 generated IDs per arm agreed across the two GPU implementations.
Counts below exclude warmups. Input processing and all final flushes
are included in the request time.

| Metric | Original GPU | GPU walk |
|---|---:|---:|
| Total completion waits | 6,740 | 3,600 |
| Total time for 100 requests | 267.830 s | 267.161 s |
| Generated tokens after the first token per request | 12,700 | 12,700 |

The equal-input geometric mean of the paired speed ratios was 1.00246
for whole requests (95% interval 1.00214–1.00277) and 1.00442 for
generation including the final flush (1.00391–1.00493). The first-token
ratio was 1.00005 (0.99972–1.00037). The intervals resample whole pairs
within each input 10,000 times. They apply to this workload and machine.
Most GPU work remains, so a large drop in the number of waits yielded
a small speed improvement. This sample does not justify changing the
defaults.
