# Wave 22 — Reuse two prompt tokens across a local edit

`WARPGRID_MG_W8_ROUTE=edit` enables an experimental variant of the
[three-row prompt route](muse_glimmer_wave19.md). It scans the original
prompt for a 32-token window ending with the current anchor. Up to
three previous tokens can differ. The anchor must match. Reject ties
with different continuations, a missing continuation, stop tokens or
the source value of a known edit. The two proposed tokens are never
substituted into the answer directly. The target verifies each one
and uses its normal rollback rules on a mismatch.

The profile, k=2, single-slot and attention restrictions match the
narrow route. A miss uses DF2. Use `off` for ordinary DF2. Neither
the route nor the three-row projection option changes the default.

```sh
make -j8 warpgrid tools/mg_server_probe
out=$(mktemp -d)
python3 tools/mg_narrow_server.py --binary tools/mg_server_probe \
  --model "$MODEL" --assistant "$DRAFT" --port 0 --pairs 1 --tokens 256 \
  --route edit --three-row linear --baseline-three-row off \
  --require-token-ids --out "$out/combined"
```

To isolate just the prompt policy, drop `--baseline-three-row off`.
The server probe hashes the consumed IDs. The control
`WARPGRID_MG_SERVER_DIAG=1` reports effective parameters and counts
dispatches after prefill for one slot. It is available in both builds.

On M3 Ultra the three servers each passed 11 greedy requests, including
a real stop, repeated prefix, non-streaming and recovery after a disconnect.
The sampling and cancellation controls were checked separately. All
consumed-ID and text channel digests agreed for the greedy requests.
The first 256-token CLI screen skipped 45 and 43 assistant calls on
the C++ type edit and JavaScript route change respectively. All 176
proposals were accepted. Compared with aligned k=2, the combined option
reduced request time by 7.3% and 7.7%. The three-row projections alone
reduced these times by 3.3% and 4.4%. Single-run results are provisional.
