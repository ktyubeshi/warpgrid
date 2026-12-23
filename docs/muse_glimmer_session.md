# Growing an editing session on Muse Glimmer Metal

The single-slot probe builds a chat one turn at a time. Each new message adds
synthetic C++ to the preceding conversation. The test preserves the actual
visible assistant replies, removes reasoning and applies the server's template
and tokenizer anew. It uses one resident server with snapshots disabled.
A separate process computes the final history from scratch as a reference.

## Run

Use the INT4 target and matching assistant. Pick a new private path for each
run. The default session stops at 16,384 input tokens. A longer run accepts
multiples of 16,384 up to 131,072. Reserve additional room for generation.

```sh
make -j8 tools/mg_server_probe
python3 -B tools/mg_wave17_session.py --model "$MODEL" --dflash2 "$DRAFT" \
  --length 16384 --max-seq-len 32768 --out "$out/session16.jsonl"
python3 -B tools/mg_wave17_session.py --model "$MODEL" --dflash2 "$DRAFT" \
  --length 131072 --max-seq-len 135168 --out "$out/session128.jsonl"
```

Use `--plan` with another output path for a CPU geometry check. Only that
mode substitutes canonical answers. Its prompt hashes can differ from real
requests, even for correct answers with extra whitespace.

## What the test proves

Eight user messages add 3072, 768, 1536, 4096, 512, 2560, 1408 and 2432
tokens to the templated input. These deltas include the visible answer and
the next role headers. After turn seven, an edit changes the value read
from three messages back. The previous answer to that earlier message
depends on a separate constant. After turn eight the latest constant changes
and an identical request follows. Only the accepted branch continues. The
final question retrieves three unique definitions from near the start,
middle and end. The probe rejects leakage of these values elsewhere in
the final conversation.

- `prompt_length_delta` measures net prompt growth. `lcp` is the common prefix
  of two tokenized prompts. A small part of the previous generated header
  may also match. This check never certifies reuse of any generated row.
- `changed_suffix` counts rows after the common prompt prefix.
  `shared_recomputed` counts common rows computed again. Their sum is
  `recomputed`. The actual prefill partition and target and draft retention
  bounds are checked independently.
- `visible_ms` measures POST to first visible SSE content. `elapsed_ms` runs
  through completion. The server's `ttft_ms` can end on a hidden token.
- The reference uses the exact final edited request, including the prior
  visible replies. It compares generated IDs, stopping, both channel hashes,
  first-token argmax and every first-token FP32 logit. Repeated edits also
  check the full-hit replay. Intermediate responses are scored for exact
  retrieval and format. They do not each get a separate cold reference.
- The file stores metrics, counters and hashes. Raw replies and token lists
  stay in memory, and private logit vectors are checked and removed.

This is a functional diagnostic. A 128K conversation has eight repetitions
of each edit, with changing context length. It does not establish a p95
for a fixed context or prove correctness for arbitrary coding tasks.

## Measured baseline for a growing history

On the M3 Ultra, the saved Wave 36 binary from `32845e1` and the driver
from `a774e47` completed both sessions below. Each used INT4 with INT4
assistant, K=7, one slot, low effort, temperature zero, 2048-token chunks,
the default seed, 128 output tokens, snapshots off and exact+tiled.
The 16K and 128K contexts reserved 32768 and 135168 slots for sequence
positions respectively. In each case all resident requests returned the
right values in the requested format. The last edit, its repeat and the
independent fresh process matched on response hashes, finish, generated
IDs and all 202048 first-step FP32 logits (zero max absolute and relative
L2 errors). The 128K reference found the three definitions near token
offsets 153, 65560 and 131033.

| Final input | Requests | Recomputed inputs (cumulative) | Shared rows recomputed just on appends | KV MiB |
|---:|---:|---:|---:|---:|
| 16384 | 11 | 30592 | 9088 | 1006 |
| 131072 | 88 | 259072 | 87040 | 2306 |

In the last 16K interval of the larger session:

| Operation | Templated input | Reused | Computed | Visible seconds |
|---|---:|---:|---:|---:|
| Grow by 512 | 124672 | 122880 | 1792 | 6.650 |
| Grow by 4096 | 124160 | 118784 | 5376 | 18.445 |
| Edit three turns back | 128640 | 124032 | 4608 | 16.760 |
| Grow by 2432 | 131072 | 126976 | 4096 | 14.542 |
| Late edit | 131072 | 130560 | 512 | 2.932 |
| Repeat | 131072 | 131072 | 0 | 0.698 |
| Fresh reference | 131072 | 0 | 131072 | 349.196 |

These are one-off diagnostic observations including SSE processing. There
was no concurrent inference. A CPU build overlapped the fresh control,
and some CPU tests and builds overlapped the growing session. Peak child
RSS was 30.30 GiB. Swap usage was zero before and after both trials.
The exercise demonstrates retrieval in this conversation. It does not
establish fixed-context p95, general coding accuracy or full 1M support.

## Continue coding in the same slot

A conversation with 131,072 tokens of history is different from sending
a new 131,072-token request before every small change. To measure the
former, let the history reach the target once, then make 32 one-line
changes without restarting the server. The first request in the run has
3,072 tokens. The capacity includes room for later prompts and replies.

```sh
out=$(mktemp -d)
python3 -B tools/mg_wave17_edits.py --model "$MODEL" --dflash2 "$DRAFT" \
  --draft-k 7 --grow-to 16384 --max-seq-len 32768 --lines 32 --steps 32 \
  --short-tiles --append-tiles --partial-tiles --out "$out/edits16.jsonl"
python3 -B tools/mg_wave17_edits.py --model "$MODEL" --dflash2 "$DRAFT" \
  --draft-k 7 --grow-to 131072 --max-seq-len 135168 --lines 32 --steps 32 \
  --short-tiles --append-tiles --partial-tiles --out "$out/edits128.jsonl"
```

Run with `--plan` and a different output path first to check the
expected size. Only a measured request captures actual reply lengths.
The 128K run can take many minutes. Keep other GPU trials idle.

The `history_*` records describe the growing part. They include the
mid-conversation correction, the late edit and its exact replay. Check
the expected cache boundaries, retrieved values and stop reasons before
starting the short edits. The next turn adds a new synthetic file. Its
tokenized prefix must include the whole last request, followed by the
actual visible answer. Remaining turns change the same function. Each
`edit` uses the existing slot. Report the new file separately from the
later corrections. A single `reference` recomputes the **last** prompt
in a fresh process after all the edits. It is excluded from the time
for interactive turns. Logit and ID equality there does not by itself
prove equality at earlier turns.

## Continued edit checks on the M3 Ultra

A Wave 39 run at `f9c6fba` first carried out the eleven-request 16K
session. All prior input, generated ID and first-logit digests and stops
matched the original Wave 36 control. The next request added a file and
a correction with 566 tokens. It reused the completed 16,384 rows.
The remaining 31 corrections each added 57 tokens. They recomputed 5,882
in total. The median time to visible text for these 31 was 1.220 s.
All 32 functions matched the expected line after trimming whitespace.

The last 18,717-token input reused 18,432 rows. Its 39 generated IDs and
all 202,048 first logits matched a fresh process. Time to visible text
was 1.178 s in the ongoing session and 40.353 s from scratch. The context
allocation was 1,006 MiB of KV. Peak child RSS was 30.30 GiB and swap
usage was zero before and after. This is a single diagnostic session,
with a host build overlapping part of the test. Results from independent
process pairs on the ordinary server are more suitable for performance
decisions.
