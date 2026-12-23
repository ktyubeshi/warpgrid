# Distinguishing prefill shape from warm-cache effects

Use the standalone Metal parity probe for correctness checks. The
production server does not include this instrumentation. Start a new
output file for each run. These diagnostics add I/O and synchronization,
so compare speed with the normal server separately.

    make tools/mg_server_probe
    python3 tools/mg_wave17_cache.py --binary ./tools/mg_server_probe \
      --model "$MODEL" --dflash2 "$DF2" --draft-k 15 \
      --cases repeat,rewind1,delete1,delete8191,delete8192 \
      --max-chunk 2048 --split-cold --numeric-logits --out "$RESULTS"

Omit --dflash2 and --draft-k for plain decode. Set --prefill-cut N for a
known positive hit. This implies --split-cold and requires the actual
warm cached length to equal N. Use --cases repeat --prefill-cut 12287
only when the tokenizer and template give that exact hit. Split and
numeric checks require a probe, an enabled cold comparison and an actual
run. They cannot be combined with --plan or --smoke.

## Trials

1. Seed and warm requests run on one process. Each request uses its
   original full chat input. The existing oracle checks retention,
   prompt length and digest, HTTP usage, status and completion ID digest.
2. An ordinary cold process receives the entire follow-up prompt.
   Its top-level match fields compare the warm response to this cold
   reference. They remain visible even when a later split agrees.
3. With --split-cold and a positive warm hit, a third fresh process
   recomputes the same full prompt. It ends a prefill call exactly at the
   observed cached length and restarts chunking there. It reuses zero
   tokens and publishes no partial checkpoint. A zero hit is recorded as
   split_skipped=no_cache_hit. The split row reports warm_vs_split and
   split_vs_cold separately.

The probe logs each completed model call's position, row count, prompt
length, hit and cut. The client rejects missing, reordered, mismatched,
extra, encoder-only or checkpointed calls. For a prompt of length 4100,
chunk size 2048 and observed hit 4097, expect ordinary cold rows
[2048, 2048, 4], split rows [2048, 2048, 1, 3] and warm rows [3].
suffix_verified covers the actual forward-call sequence after the cut.
It says nothing about identical internal Metal dispatches or the shape
of the earlier seed's partially retained final block. When
same_partition_as_cold is true, the cut already coincided with an ordinary
chunk boundary. This is a control for run-to-run variation.

A warm/split logits hash match together with a warm/cold mismatch is
consistent with a partition effect. It cannot prove KV identity.
Preserve negative cases, compare completion IDs and response hashes, and
investigate any argmax change independently. Existing --strict-logits
also fails the run on logits hash differences. A split match never
overrides a cold mismatch.

## Numeric checks and privacy

--numeric-logits enables a private owner-only temporary directory per
server. The parent passes its open directory descriptor explicitly.
Only this probe accepts WARPGRID_MG_PROBE_LOGITS_FD. It creates one file
per request with mode 0600, O_EXCL and O_NOFOLLOW. The client unlinks
the file immediately after opening it, checks size, SHA-256, finiteness
and argmax, and removes the directory on context exit. No vectors,
prompts, generated text or raw IDs are included in JSONL. Keep the raw
JSONL local. As with all temporary files, a machine crash or uncatchable
process kill can interrupt cleanup.

Each logits record includes top1_top2_gap. Pair metrics are max_abs
and relative_l2, defined as the Euclidean norm of the difference divided
by the norm of the second vector in the comparison. The ordinary cold
row uses cold as the reference. A zero denominator gives null.
WARPGRID_MG_PROBE_PREFILL_TRACE=1 requests call records without changing
chunking. WARPGRID_MG_PROBE_PREFILL_CUT=N is restricted to the first
uncached request on an in-place server without scheduled checkpoints.
The benchmark driver sets these switches for its child processes only.

## Host-only tests

    clang++ -std=c++20 -Wall -Wextra -Werror -Isrc tests/test_mg_cache_probe.cpp -o /tmp/test_mg_cache_probe
    /tmp/test_mg_cache_probe
    python3 -B -m unittest discover -s bench/tests -p 'test_mg_wave17_cache.py'
