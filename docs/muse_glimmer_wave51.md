# Wave 51 — Attribute terminal prefill work to the correct request

The first generated token can end the request. An exact replay that
follows it should show no new assistant projection. Previously, a
deferred DFlash2 projection could appear in the trace for that replay.

The server probe now flushes pending assistant work before handing off a
terminal first token from a tiled prefill. It requires a trace and at
least one newly committed row. The code is compiled only into the parity
probe. Production inference keeps its original submission schedule.

The long-session checker also inspects the next admission on the same
slot. With a prior greedy K=7 request it checks the highest physical
write, including rejected proposals, and the assistant's committed
extent. The last emitted token may never have been fed back. An explicit
assistant reset following a scalar tail is valid only if the usual cache
rules allow the next admission.

## Checks on M3 Ultra

At an output limit of one token, two four-turn INT4 sequences started
at 569 and 3,089 input tokens. Cache hits were 0, 544, 626 and 608 in
the first sequence and 0, 3,088, 3,146 and 3,144 in the second. The
generated IDs, first-token scores, finish reasons and retained ranges
matched the unmodified probe. In each sequence the exact repeat had no
new projection in the corrected trace.

A separate local test treated the observed first token as an additional
stop token and allowed eight outputs. Both five-turn traces took the
first-token stop branch. Each recorded three completed terminal flushes,
two short assistant projections and two exact replays with no new work.
This synthetic assignment exercises the stop condition independently of
the one-token limit. The model did not choose a natural EOS in these
fixtures. No tokenizer changes are included.

For a regression check without a model, run the following from the
repository root.

```sh
python3 -B -m unittest discover -s bench/tests -p 'test_mg_wave17_long.py'
```
