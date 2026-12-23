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
