# Wave 32 — Long prompts on M3 Ultra

The local INT4 and NVFP4 text configurations for both target and assistant
specify 1,048,576 positions. HTTP reserves space for output inside this
limit. Count the template too. A prompt of 1,048,448 tokens leaves 128
positions for generation.

## Reproduce

Use a fresh private output directory and a clean environment. This
loopback diagnostic uses one slot, snapshots off and exact greedy replay.
It exits after three requests. Default server behavior is unchanged.

```sh
make -j8 warpgrid tools/mg_server_probe tests/test_host tests/test_mg_metal_commands
tests/test_host --filter radix_prefix_cache
tests/test_host --filter muse_glimmer_context_bounds
tests/test_mg_metal_commands
python3 -B -m unittest bench.tests.test_mg_wave17_long
python3 -B tools/mg_wave17_long.py --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
  --length 131072 --max-seq-len 135168 --tokens 128 --max-chunk 2048 --seed 1729 --out "$out/128k.jsonl"
python3 -B tools/mg_wave17_long.py --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
  --length 131072 --max-seq-len 135168 --tokens 128 --max-chunk 2048 --seed 1729 --edited-first --out "$out/128k-reversed.jsonl"
python3 -B tools/mg_wave17_long.py --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
  --length 1048448 --max-seq-len 1048576 --tokens 128 --seed 1760 --plan --out "$out/million-plan.jsonl"
```

The CPU plan validates both tokenized inputs. Synthetic C++ source
defines three five-digit constants at the beginning, middle and end.
The question gives names and order, never numbers. The tool changes
each leading digit separately to measure the actual token positions.
The third request changes only the last constant. In a fresh process
use `--edited-first` and match cold and edited prompt digests across
runs. Compare output IDs, first logits, stop reasons and content using
hashes. No raw text, token sequences or logits are retained.

## 128K smoke test

INT4 target and assistant with K=7 on the prototype at d364457, after
model loading. All three requests returned the correct numbers in order
and exact format, generated 92 tokens and stopped normally. The three
zero-based positions were 190, 65,588 and 131,022.

| Request | Cached | Recomputed | Engine TTFT (s) | First visible content (s) | Complete (s) | Rounds |
|---|---:|---:|---:|---:|---:|---:|
| Cold | 0 | 131072 | 348.420 | 349.673 | 349.737 | 20 |
| Repeat | 131072 | 0 | 0.016 | 1.192 | 1.255 | 20 |
| Edit | 129024 | 2048 | 7.017 | 8.206 | 8.269 | 19 |

All 202,048 first-token logits were finite on each request. Replay
matched the first logits and entire generated ID sequence. Cache counts
agreed across status, stream and slot diagnostics. Maximum child RSS
was 30.30 GiB. System swap was zero at both endpoints. CPU builds
overlapped part of this smoke test. One instrumented run cannot
establish throughput or p95 for production.

The reverse-order run at 042a4bf started with the edited prompt in a
fresh server. All three requests again returned the three constants in
order, stopped normally and generated 92 tokens. In **both** directions
the prompt digest, first 202,048 FP32 logits, generated ID digest,
visible content digest and stop reason of the edited request matched
the other process's cold request. The measured K was seven in each of
19, 19 and 20 rounds. This tests overwriting the changed suffix as well
as replaying an identical prompt.

## Capacity checks

- The radix tree now releases leaves iteratively on reset and shutdown.
  Instrumented stack use fell from 786,512 to 1,072 bytes for 16,381
  blocks on Darwin. The regression creates the same depth with shared
  branches on a normal worker thread.
- Metal validates all positions before writing a batch, including the
  DF2 tap stride. CLI prefill predicts the first output, leaving
  `context - prompt + 1` outputs. HTTP retains `context - prompt`.
- A 1,048,577-row prefill, 142 input plus 2,048 outputs in 2,048
  positions, that same input in eight positions, and a 1,048,576-row
  chunk were rejected before model allocation. Inputs of 4,096 and
  16,256 with exactly 128 output positions completed three requests
  each with matching IDs and first logits on replay. The latter used
  512-row chunks and reused 15,872 rows after the edit.
