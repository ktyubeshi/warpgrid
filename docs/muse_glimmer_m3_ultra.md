# Editing code on the M3 Ultra

This is a local, single-user configuration for the Metal 4 backend,
Muse-Glimmer 1.5 30B **INT4** and the matching INT4 DFlash2 assistant.
Use a clean shell without earlier WarpGrid overrides. Set `MODEL` and
`DRAFT` to the local snapshot directories. The following settings keep
the server running between edits and allow verified prefixes to stay
in the same slot.

```sh
make -j8 warpgrid
WARPGRID_MG_OPT_PROFILE=m3_ultra \
WARPGRID_MG_SPEC_POLICY=fixed \
WARPGRID_MG_PREFIX_SNAPS=off \
WARPGRID_MG_INPLACE_REUSE=exact+tiled \
WARPGRID_MG_SHORT_TILED_PREFILL=1 \
WARPGRID_MG_APPEND_TILED_PREFILL=1 \
WARPGRID_MG_PARTIAL_TILED_PREFILL=1 \
./warpgrid --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
  --host 127.0.0.1 --port 8080 --max-slots 1 \
  --max-chunk 2048 --max-seq-len 32768
```

Look for `draft_k=7`, `inplace_reuse=exact+tiled`,
`short_tiled_prefill=1`, `append_tiled_prefill=1` and
`partial_tiled_prefill=1` in the load and startup messages. A setting
reported as zero or a different reuse policy means that path was
unavailable. These optimizations are opt-in. Remove the three
`*_TILED_PREFILL` settings and set `WARPGRID_MG_INPLACE_REUSE=aligned`
to limit reuse to complete chunks. Restart after a change.

- Use the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1`.
  Send the complete message history, including the previous visible
  answer. The client owns the conversation. The server can reuse common
  tokens while the slot remains available.
- Put stable system text and tool definitions first. Add the changed
  instructions at the end when appropriate. Editing a message near the
  beginning can require processing most of the conversation again.
- The edit checks used greedy sampling, `reasoning_effort="low"`, and
  streaming. The client can wait longer for visible text than for the
  first internal token. The cache does not skip the work of generating
  the whole response to an identical request.
- Use `--max-seq-len 135168` at startup for a session that may grow to
  128 Ki tokens. This is a capacity limit including role tokens, tool
  definitions and the output allowance. It does not send a 128 Ki prompt.
  Leave room for further turns or compact the history before the limit.
  A new process needs to compute the history again. The 1,048,576-token
  model limit has not been validated end to end here.

## Measurements on the 80-core M3 Ultra

The table shows ordinary server processes on the same 512 GB machine,
with one slot, no prefix snapshots, a 32,768-token capacity and a
2,048-token chunk. The session starts with a 3,089-token code request
and grows to 4,856 over 31 changes. Each process answered all 32 requests.
The second group ran in reverse order. Times exclude server startup.
For follow-ups the table takes a median within each process, then a
median over two processes.

| Build | First visible text | Follow-up text | Follow-up completion | Total HTTP time | Prefill rows |
|---|---:|---:|---:|---:|---:|
| C, aligned | 7.645 s | 3.269 s | 3.360 s | 99.582 s | 37,008 |
| Wave 39 | 7.630 s | 1.055 s | 1.102 s | 43.081 s | 10,000 |
| Wave 41 | 7.633 s | 0.848 s | 0.932 s | 38.615 s | 8,336 |

The two groups were a pilot with no excluded warmups. The settings above
correspond to Wave 41 (`c459605`), Wave 39 was `f9c6fba` and the aligned
control was `4fe3b94`. Timing used the standard server and request-level
width counters. It excluded shader validation, kernel traces and
synchronous profiling. All 192 requests matched expected code and line
counts. Both response channels, completion counts and stop reasons
matched the checked reference. The ordinary server does not export the
actual generated token sequence or the first logit vector.

In a separate check, each of the 32 prompts above and each of 11 prompts
in a session reaching 16,384 tokens went through a new `6c5209d` probe
process with an empty slot. The 43 answers matched the Wave 36 and
Wave 41 reused runs on all 2,002 generated IDs, the two output channels,
stops and all 8,688,064 first-token FP32 scores across the requests.
Only the first generation step has full-vocabulary evidence.

[Long-session results](muse_glimmer_session.md) describe growing a
conversation to 131,072 tokens, continuing in the same slot to 133,405
and checking the final prompt from scratch. The [variable-size edits](muse_glimmer_wave41.md)
use a separate synthetic C++ project with Japanese and English requests,
a resend and a branch change. For NVFP4, use the [separate NVFP4 tests](muse_glimmer_wave40.md).
See [upstream integration](muse_glimmer_wave17_upstream.md) and
[known greedy differences](muse_glimmer_wave17.md) before changing the
draft width. Equality at fixed K with and without prefix reuse does not
establish equality between plain and speculative generation.

## Reducing the wait between one-line edits

For single-slot dynamic INT4 with the settings above, try adding
`WARPGRID_MG_FINE_APPEND=1` to the server environment. Look for
`fine_append=1 requested=1`. It keeps the original projection and
attention plan while retaining complete groups of eight rows. See the
[eligibility rules](muse_glimmer_wave43.md). Leave BF16 residency,
prepacking, layer grouping and speculative tree controls off for this
comparison. Unset the extra variable and restart to return to the
configuration above.

On the same 80-core M3 Ultra, ten independent process pairs on
`196e088` compared these settings with and without fine append. Two
extra pairs ran first for warmup. The order alternated within the
session of paired runs. Both modes processed exactly the 32 requests
described above. The off control used the earlier reuse settings in
the **same binary** as the candidate. The two-process measurements
above remain a separate series.

| Ordinary HTTP measurement | Off | On | On/off time ratio (95% interval) |
|---|---:|---:|---:|
| First request, first visible text | 7.619 s | 7.625 s | 1.001 (1.000–1.002) |
| Follow-up, first visible text | 0.848 s | 0.666 s | 0.787 (0.785–0.788) |
| Follow-up, response complete | 0.931 s | 0.756 s | 0.812 (0.811–0.814) |
| All 32 HTTP requests combined | 38.579 s | 32.623 s | 0.846 (0.845–0.846) |

Times are medians over processes, taking the median over 31 follow-ups
per process for the middle rows. Ratios are geometric means of paired
times with 10,000 bootstrap draws of whole pairs (seed 1760). Each run
generated 1,358 tokens. The ordinary runs matched the reference content,
reasoning channel, counts, cache hits and finish reasons. The
[separate all-turn diagnostic](muse_glimmer_wave56.md) checks IDs
and first-token scores. Ordinary runs do not export these arrays.

Prefill fell from 8,336 to 6,360 rows. In 20 of the 31 follow-ups a
larger shared prefix could actually be retained. Three more entered
the fine path at the same boundary as the control. Follow-ups 18–25
spanned a chunk crossing and the short final-call region. Those eight
requests had identical work (1,876 rows) and essentially unchanged
visible wait. The measured improvement applies to this editing sequence.
It does not speed up cold input or establish p95 latency across projects.

## Choosing options for small edits

The build used for the [Tree DF2 experiment](muse_glimmer_wave60.md)
also ran this 32-request sequence with **Tree disabled throughout**.
Each comparison used the same dynamic INT4 executable, ten independent
process pairs in alternating order after two warmup pairs, and the
timing method above. The first comparison enabled Fine Append on its
own. The second kept it on in both runs and enabled
`WARPGRID_MG_DIRECT32_APPEND=1` and `WARPGRID_MG_DIRECT64_APPEND=1`
together in the candidate.

| Comparison | Metric | Control | Candidate | Candidate/control time (95% interval) |
|---|---|---:|---:|---:|
| Fine Append | First visible text on the initial request | 7.621 s | 7.623 s | 1.0002 (0.9991–1.0015) |
| Fine Append | First visible text on follow-ups | 0.848 s | 0.666 s | 0.7853 (0.7845–0.7862) |
| Fine Append | All 32 requests combined | 38.592 s | 32.610 s | 0.8450 (0.8447–0.8454) |
| Add both direct paths | First visible text on all follow-ups | 0.667 s | 0.662 s | 0.9923 (0.9905–0.9940) |
| Add both direct paths | First visible text on the three affected edits | 0.965 s | 0.603 s | 0.6259 (0.6253–0.6265) |
| Add both direct paths | All 32 requests combined | 32.614 s | 31.446 s | 0.9641 (0.9636–0.9645) |

For the three affected follow-ups (22, 23 and 25), the direct paths
reduced prefill work from 798 rows to 286. Over the entire session
they reduced it from 6,360 to 5,848. They are most useful on histories
that meet the [direct projection conditions](muse_glimmer_wave44.md).
Restart without the two direct settings to keep Fine Append by itself.

Both comparisons checked streamed text, reasoning, generated counts,
stop reasons, cache hits and speculative statistics. In a separate
diagnostic for Fine Append off and on, every turn was also run from
scratch in a fresh process using the original request history. For each
setting, the 1,358 generated IDs and all first-token scores agreed
between session and fresh execution. This comparison did not enable
the direct paths. A warm server is needed to benefit from reuse. The
first request still has to process the complete code input.

The [assistant loader checks](muse_glimmer_wave75.md) help identify
incompatible weights at startup. If a user often cancels long inputs,
see [cancelling the final chunk](muse_glimmer_wave53.md#cancelling-a-final-prompt-chunk)
for a separate opt-in with extra GPU submissions.

## Replaying a growing session

For the longer regression check we added these options to the
configuration above, in addition to using a 135,168-token capacity.

~~~sh
export WARPGRID_MG_FINE_APPEND=1
export WARPGRID_MG_DIRECT32_APPEND=1 WARPGRID_MG_DIRECT64_APPEND=1
export WARPGRID_MG_FIRST_APPEND=32 WARPGRID_MG_FINE_EDIT=1
~~~

The [direct projections](muse_glimmer_wave44.md), [first-chunk
appends](muse_glimmer_wave45.md) and [last few tokens of a complete
chunk](muse_glimmer_wave48.md) have separate guards. Each option may
be removed independently. A startup flag confirms eligibility only.

The `8d6a250` diagnostic started at 3,072 tokens. Appends, rewinds, edits
and repeats reached 131,072 in 88 requests. Then 32 code changes took
the session to 133,405. All 120 requests matched the saved Wave 41
session on prompt and generated ID digests, both response channels,
counts, stops and first-position FP32 score digests. All 32 code checks
passed. The last 31 changes consumed 2,338 prefill rows versus 4,090 in
the archived reference. This compares work with an earlier configuration.
It uses no new cold 128K request or independent cold replay per turn.
