# Wave 18 — INT4 verification with single-row accumulation order

This standalone experiment keeps the M3 Ultra INT4 dequantization, dot
product grouping, lane assignment and SIMD reduction used by single-row
GEMV. A SIMD group reuses one or two output channels' weights across two,
four or eight input rows. Two-channel tiles also share each activation
vector. The Metal compiler sees constant row indices. Only the loop over
the input dimension remains. Loads clamp incomplete tiles and stores mask
the extra rows and columns.

## Findings

The five new kernels agreed bit for bit with single-row GEMV across
86,850 synthetic and 8,596,480 real BF16 values. The synthetic run used
Metal shader validation, 99 shapes with M from 1 through 9, odd N, all four
possible final lane counts for group-256 INT4, scale changes, a last-element
impulse, signed zero and guard words. The real replay used layer zero of
the [Wave 17](muse_glimmer_wave17.md) Japanese row at M=2 through 8 and
the story row at M=3 and 8. For shorter widths only the initial rows
of the same teacher-forced sequence were evaluated.

The following GPU medians are in microseconds for M=8. The two-row,
two-channel tile was the fastest of the five alternatives on all four
Japanese projection shapes. The Q and gate rows measure independent
linear projections. They exclude the normal QKVG and SwiGLU fusions.

| Input | Operation | Multi-M | 2 × 2 | 8 × 2 | SG8 |
|---|---|---:|---:|---:|---:|
| Japanese | O | 96.42 | 64.20 | 68.55 | 41.31 |
| Japanese | MLP down | 755.45 | 319.17 | 341.58 | 166.91 |
| Japanese | Q | 100.59 | 70.54 | 76.79 | 43.11 |
| Japanese | MLP gate | 452.68 | 296.86 | 327.97 | 172.13 |
| Story | O | 96.07 | 64.40 | 68.50 | 41.44 |
| Story | MLP down | 756.27 | 320.24 | 342.13 | 168.04 |
| Story | Q | 100.62 | 70.19 | 76.70 | 43.15 |
| Story | MLP gate | 453.29 | 305.84 | 331.25 | 169.14 |

The best tile cut the Japanese M=8 down projection time by 57.8% versus
Multi-M, while SG8 remained faster and had 19,332 differences on that
projection. At M=3 the same tile took 167.31 µs versus 169.72 µs for
down and 43.65 µs versus 38.49 µs for O. A blanket substitution is
unwarranted. Evaluate shape-specific tiles with the actual fused
Gate/Up kernels. The stock application still uses its original dispatch.

## Reproduction

Build on macOS with the Metal CLI. Use the two Wave 17 eight-row input
files. Set `ROW` to one file at a time and keep the results outside Git.

```bash
make -j8 tools/mg_exact_check tools/mg_projection
lib=tools/mg_exact_int4.metallib
MTL_SHADER_VALIDATION=1 tools/mg_exact_check "$lib"
export WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_ATTN_SPLIT_KV=decode
out=$(mktemp -d)
tools/mg_projection "$MODEL" tools/mg_projection_fp32.metallib 0 24 "$lib" \
  < "$ROW" > "$out/metrics.csv" 2> "$out/timing.log"
python3 - "$out/timing.log" <<'PY'
from collections import defaultdict
from statistics import median
import sys
groups = defaultdict(list)
for line in open(sys.argv[1]):
    if line.startswith("gpu_us,"):
        _, layer, op, m, variant, i, value = line.split(",")
        groups[layer, op, m, variant].append(float(value))
assert groups and all(len(v) == 24 for v in groups.values())
for key, values in groups.items():
    print(*key, round(median(values), 2))
PY
```

The run uses 24 measured blocks of 16 dispatches for M=8 and 14 blocks
for M=3. It rotates starting positions and reverses adjacent orders. For
an M=3 replay change the third header integer to 3, retain the selected
row if it is in range, and truncate the ID array to the anchor position
plus three. For other widths set the sample count to zero for a correctness
check. The libraries are separate from the application. The timings reflect
hot weights and cannot establish request throughput or token parity.
