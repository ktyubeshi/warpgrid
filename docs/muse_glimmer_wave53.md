# Wave 53 — Check for cancellation between completed layer groups

For an editor that often cancels a long read before the first token,
add these settings to the [single-slot setup](muse_glimmer_m3_ultra.md).

```sh
export WARPGRID_MG_PREFILL_KEEPALIVE=1
export WARPGRID_MG_PREFILL_CANCEL_LAYERS=4
```

A streaming request needs [initial keepalives](muse_glimmer_wave50.md)
for the second setting to take effect. The supported group sizes are
4, 8 and 16 layers. Unset the second variable and restart to restore
the original command boundaries while retaining the keepalives.

The optimization covers full, aligned, nonfinal 2,048-token KV-only
chunks on the eligible tiled Muse Glimmer Metal path. It requires a
single slot, dynamic weights, text input and no stage profiler or
inflight hook. It leaves the final chunk and generation alone. Extra
command submissions can add overhead even when the client stays
connected. Use an ordinary server to evaluate this cost.

On a disconnect, an already submitted group finishes. A Metal error
still propagates. If the cancellation flag is set and more layers
remain, the worker invalidates the slot before admitting another
request. It does not publish a partially written chunk, a new
assistant commit or an exact response. The HTTP handler also reads
the worker result after waiting for it, so a concurrent failure cannot
be hidden by an earlier snapshot of the error status.

## How to check a resumed edit

Cancel a long streamed read before its first token. Verify that the
worker finishes without publishing tokens and that it cannot reuse
the partially computed prefix on the following request. Compare that
request with a fresh control. Repeat it exactly and then append another
edit. With the parity probe, check the generated IDs, first scores,
assistant range and the order of the completed layer groups. Include
a run with no cancellation to check normal completion.

## Cancelling a final prompt chunk

The earlier option only checks between layer groups in KV-only
prefill. A disconnect during the **last** chunk can still leave
a full command in flight. For an independent opt-in, add all three
settings to the single-slot streaming server before launch.

~~~sh
export WARPGRID_MG_PREFILL_KEEPALIVE=1
export WARPGRID_MG_PREFILL_CANCEL_LAYERS=4
export WARPGRID_MG_PREFILL_CANCEL_LAST=1
~~~

The last variable reuses the selected group size. It has no effect
without the first two. This path accepts a whole final call of
385–2,048 rows starting on a 2,048-token boundary. It requires
short tiled prefill eligibility, dynamic weights and an unconstrained
text request. Reused partial tiles, forced panels, an inflight hook,
explicit layer grouping and stage profiling keep their usual path.

The worker waits for each submitted group. If it observes a cancellation
before finishing, it discards the partial slot without publishing a first
token. A subsequent request needs a valid prefix of its own. Keeping the
client connected can cost extra command submissions. Unset just
`WARPGRID_MG_PREFILL_CANCEL_LAST` and restart to restore whole final
commands without changing the checks on earlier chunks.
