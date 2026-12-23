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
