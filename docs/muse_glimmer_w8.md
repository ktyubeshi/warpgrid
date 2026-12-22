# Muse Glimmer on Metal — experimental history routing

These experiments target single-slot greedy DFlash-2 (DF2) on M3 Ultra.
The default is off. The server's single-request speculative path and the
Metal generation benchmark use the same controller. Streaming, cancellation
and prefix reuse need independent server validation before deployment.

## Run

Build with `make -j8 warpgrid tools/mg_lookup_replay tests/test_host tests/test_metal_kernels`.
Set MODEL and DRAFT to local INT4 target and assistant directories. Run
each GPU command separately.

```sh
export WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_LOOKUP=off
export WARPGRID_MG_W8_ROUTE=cost WARPGRID_MG_W8_MAX_W=64
./warpgrid --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 --max-slots 1 \
  --max-seq-len 8192 --bench --bench-tokens 256 --bench-warmup 2 \
  --bench-repeats 1 --bench-jsonl trial.jsonl --prompt-file copy.txt
```

* `off` disables this controller and its indexes.
* `shadow` keeps DF2 and compares a suffix against the observable accepted
  prefix and bonus. A shorter observed prefix censors the comparison.
* `suffix` and `engram` run the corresponding proposer in isolation.
  Engram uses at most 16 candidate tokens, hence at most 16 verify rows.
* `hybrid` merges identical proposed verify sequences and ranks cursor,
  match length, support and source order.
* `cost` is a pilot for short INT4 copies at k=7. It scores only prompt
  suffixes with cursor continuity or at least 16 matching tokens. Other
  sources have no calibrated cost and fall back to DF2. This mode uses the
  M3 Ultra profile, chained verification, default weight layout, and at most
  2048 committed tokens. Repeated timings from a single C++ copy prompt
  supply the constants in mg_w8_cost_width. They are workload-specific.
  Each width needs 30 observations and a 3% expected advantage over DF2.

The width limit accepts 8 (default), 16, 32 or 64. W includes the anchor.
The controller can select 4 rows and falls back to DF2 at shorter tails.
Widths above 16 need adequate max-chunk and context capacity. No candidate
is padded. Check startup flags, per-round source and verify_m, and diagnostic
counts. An effective mode alone does not show that DF2 was bypassed.

To disable all experimental routing and layouts, set
`WARPGRID_MG_W8_ROUTE=off WARPGRID_MG_LOOKUP=off WARPGRID_MG_PREPACK=off WARPGRID_MG_RESIDENT_BF16=off`.
The worker and FFN benchmarks below are standalone. Neither runs in production.

## Reproduce the copy screen

```sh
python3 tools/mg_w8_layout.py --binary ./warpgrid --model "$MODEL" \
  --assistant "$DRAFT" --out layout-results
```

Use a fresh output directory. The width is a cap, and the test checks
the requested width ran in both trials. First and second requests are
reported separately. These two timings are exploratory. For paired runs,
create a case file using the same generated prompt.

```sh
PYTHONPATH=tools python3 - "$MODEL" "$DRAFT" > cases.json <<'PY'
import json, sys
from mg_w8_layout import copy_prompt
print(json.dumps({"cases": [dict(case_id="json_holdout", prompt=copy_prompt(),
    env={"WARPGRID_MG_OPT_PROFILE": "m3_ultra"}, draft_k=7, bench_tokens=256,
    args=["--model", sys.argv[1], "--dflash2", sys.argv[2],
          "--max-seq-len", "8192", "--max-slots", "1"])]}))
PY
python3 tools/mg_wave4_bench.py --cases cases.json --baseline ./warpgrid \
  --candidate ./warpgrid --modes off --warmup 2 --pairs 6 \
  --candidate-env-json '{"WARPGRID_MG_W8_ROUTE":"cost","WARPGRID_MG_W8_MAX_W":"64"}' \
  --require-candidate-counter w8_suffix_rounds --out paired
```

Here `--modes off` fixes the older lookup controller. The W8 flags change
only on the candidate side. Drop the positive counter requirement for a
negative control and inspect the DF2 counts instead.

## Validation and standalone experiments

```sh
./tests/test_host
./tests/test_metal_kernels
MTL_SHADER_VALIDATION=1 ./tests/test_metal_kernels muse_glimmer_wave8
python3 -m unittest discover -s bench/tests
clang++ -std=c++20 -pthread -O3 -Isrc tools/mg_w8_worker_bench.cpp -o /tmp/w8-worker
/tmp/w8-worker
clang++ -std=c++20 -pthread -O1 -fsanitize=thread -Isrc tools/mg_w8_worker_bench.cpp -o /tmp/w8-tsan
/tmp/w8-tsan
clang++ -O3 -std=c++20 -Isrc -fobjc-arc -DWARPGRID_METAL -DWARPGRID_METAL_PRECOMPILED \
  tools/mg_w8_ffn.mm -framework Metal -framework Foundation -framework Accelerate -o /tmp/w8-ffn
/tmp/w8-ffn "$MODEL"
```

The worker experiment measures one outstanding lookup with an immutable
snapshot. It excludes snapshot construction and GPU overlap. The FFN test
uses actual layer-zero INT4 weights, a synthetic BF16 input, production
Metal gate/up and down dispatch, and a pre-expanded FP32 CPU tail via
Accelerate. It times submission, compute, wait, merge and one CPU post-norm
for all shares. CPU and GPU accumulate in different orders. The reported
GB/s uses logical compressed weight bytes, not a hardware traffic counter.
