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
