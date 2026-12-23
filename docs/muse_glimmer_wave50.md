# Wave 50 — Detect a disconnected editor during prefill

Set `WARPGRID_MG_PREFILL_KEEPALIVE=1` when starting the Muse Glimmer
Metal server to cap the initial interval between SSE keepalive attempts
at 250 ms. After the first generated token reaches the stream handler,
the server restores its normal interval. Unset the variable and restart
to return to the usual interval throughout.

The setting affects streaming requests while they wait for their first
token, including time in the queue. It can send more SSE comments. A
keepalive comment has no generated text and does not count as first
content. Non-streaming requests retain their usual behavior.

Cancellation still requires a failed write. A client that finishes
sending the request and closes only its write side can keep reading the
answer. A proxy or an OS buffer can delay a write failure. The server
may also need to finish an outstanding Metal command before it can use
the slot again. The interval is not a deadline for releasing the slot.

## Local test on M3 Ultra

With the [single-slot configuration](muse_glimmer_m3_ultra.md) and a
16,384-token context, start a streamed request for 8,459 input tokens.
After the status endpoint reports prefill, close the connection before
the first generated token. Test an orderly close and a reset in fresh
processes. Record the time until the slot becomes idle, then send a
569-token request twice. Verify the first result against an independent
control and the second against the first, including the stop reason,
all generated IDs and first-token scores.

In a diagnostic pass with the matching INT4 assistant and K=7, the
orderly close took 12.785 s to release the slot at the usual 5 s
interval and 4.255 s with the initial cap. The reset took 8.494 s
and 4.252 s respectively. All eight follow-up responses matched.
Each close type was measured once per variant. These timings are
local observations and cannot predict a remote client's timeout.
