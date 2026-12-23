# Muse Glimmer Metal upstream integration on M3 Ultra

The objective is to measure local, single-user code generation with
repeatable token-level controls. All results below refer to a Mac Studio
M3 Ultra with 32 CPU cores, 80 GPU cores and 512 GiB of unified memory.
The machine ran macOS 26.6.1 (25G76), Xcode 26.6 (17F113), Metal compiler
32023.883 and offline Metal 4.0. Keep validation separate from timing.
Run only one GPU experiment at a time.

## Sources and rollback

| Label | Reproduction point | Role |
|---|---|---|
| A | `3b9fd6a87d176915b764676c79a238fbcb6a940a` | Pinned upstream, no forced M3 profile |
| B | `5c4e3c9a2def8dc824980337662e19120e2543f7` | Wave 16, local M3 profile |
| C | `8c9aa87` initial, `5977952` retention verification | B with the three fixes, diagnostics and subsequent checks |
| D trials | `4f1672c` | Experimental kernels and adaptive policy on C, all disabled by default |

The common ancestor is `6fb604c5af95a29373a97b73f7f87f991055d828`.
B and A have 89 and 78 unique commits, respectively. Eleven files changed
on both sides. The ports below preserve the local INT4 and NVFP4
dispatches, proposal routing and checkpoint planner.

| Upstream change | Local commit | Scope and reversal |
|---|---|---|
| #254 `ae8df4c668c1` | `08298a3` | Separate explicit and omitted DF2 widths. Pass 7 explicitly to limit the server. |
| #242 `6b58f1b2fc9f` | `f67fb4e` | Bounded slot rewinds with target and DF2 history checks. Rebuild B for the old memory budget. |
| #244 `9a563b8b93e6` | `c48c5f7` | Muse template, tool and reasoning controls. Revert this isolated port to compare the previous template. |
| Server audits | `8c9aa87`, `11726e3`, `5977952` | Token hashes, shape controls, numerical comparisons and invalid-ID counts in a separate probe. Use the regular binary for timing. |
| Submission checks | `e1f04d8`, `e8168dd` | Check encode, submit and completion errors before publishing KV or output. CPU mock exercises the failure paths. |
| Prefill reproducibility | `3290bd8`, `28a2c19` | Restrict in-place restore to completed chunks and preserve the DF2 projection boundary. `INPLACE_REUSE=lcp` reproduces the unsafe comparison for diagnosis. |

The environment names below have prefix `WARPGRID_MG_`. Use a fresh
process with no candidate variables to restore the control. For a
historical comparison use an isolated checkout of its recorded commit.
Reversing capacity, addressing or checked submission individually in a
later build can invalidate assumptions in dependent changes.

## Model identity

These are local snapshots of the four `meta-models/Muse-Glimmer-1.5-30B-`
distributions, as identified by the download metadata. The two targets
have identical tokenizer.json SHA-256
`c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d`.
Use the matching assistant. The file manifest and raw prompt material
remain outside version control.

| Suffix | Revision | Files | Draft block |
|---|---|---:|---:|
| INT4 | `a40eef960bfbb0afd41ced4ba1fc168f46d968bf` | 12 | — |
| INT4-assistant | `1966a87abdb368b106ae19d1382667ecf6d0b928` | 4 | 16 |
| NVFP4 | `10be8b0abc62ea899ac715f7d9ad29517b203604` | 13 | — |
| NVFP4-assistant | `29586efd3008f8df8f0c6fd573ec283e3cd85e43` | 4 | 16 |

## Build and run

Run these commands in each checkout, with MODEL and DRAFT pointing to
the local directories. Keep each tree's binary and libraries together.
The probe target and Wave 17 drivers are present on the integration trees.

```sh
git rev-parse HEAD
git status --short
make -j8 warpgrid
make test
make -j8 tools/mg_server_probe
python3 -B -m unittest discover -s bench/tests -p 'test_mg_wave17*.py'
MTL_SHADER_VALIDATION=1 tests/test_metal_kernels muse_glimmer_metal_swa_inplace_truncation_reuse
MTL_DEBUG_LAYER=1 tests/test_metal_kernels muse_glimmer_metal_prefix_snapshot_roundtrip
```

The first three controls reported the following counts. The host suites
skipped four optional GGUF fixture checks because unrelated model
files were unavailable. These suites alone cannot certify model outputs.

| Build | Host passes | Metal passes | Python cases |
|---|---:|---:|---:|
| A | 513 | 84 | 262 |
| B | 413 | 99 | 267 |
| C initial | 418 | 100 | 294 |

Use a free loopback port. The following is the one-slot diagnostic
configuration. For the plain control remove both draft options and leave
n-gram speculation disabled. Omit the M3-specific variables on A.

```sh
WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_WIDTH_TRACE=1 \
  ./warpgrid --model "$MODEL" --dflash2 "$DRAFT" --draft-k 15 \
  --max-slots 1 --max-chunk 2048 --max-seq-len 65536 \
  --host 127.0.0.1 --port "$PORT"
```

Run the API suite against the corresponding build with its own source
root. Use a new output directory for each test. Run the cache command
only after stopping the API server.

```sh
out=$(mktemp -d)
python3 -B tools/mg_wave17_api.py --port "$PORT" --df2 on \
  --source-root "$PWD" --stream both --output "$out/api.json"
python3 -B tools/mg_wave17_cache.py --binary tools/mg_server_probe \
  --model "$MODEL" --dflash2 "$DRAFT" --draft-k 15 \
  --inplace-reuse aligned --strict-logits --numeric-logits \
  --out "$out/df2.jsonl"
python3 -B tools/mg_wave17_cache.py --binary tools/mg_server_probe \
  --model "$MODEL" --inplace-reuse aligned --strict-logits \
  --numeric-logits --out "$out/plain.jsonl"
```

## Effective widths

The B benchmark accepts 15, but B's **server** configured 7 and verified
8 rows for each of 21 rounds on the 610-token INT4 copy case. In the
width-only port the same 128-output test yielded the following first
request. The accepted numerator excludes the anchor and any bonus.
The denominator is the number actually drafted. Tail calls are included.

| Requested | Configured | Verify rows × rounds | Accepted / drafted |
|---|---:|---|---:|
| omitted | 7 | 8 × 20, 3 × 1 | 106 / 142 |
| 1 | 1 | 2 × 66 | 61 / 66 |
| 3 | 3 | 4 × 34, 3 × 1 | 92 / 104 |
| 7 | 7 | 8 × 20, 3 × 1 | 106 / 142 |
| 8 | 8 | 9 × 19 | 107 / 152 |
| 15 | 15 | 16 × 13, 11 × 1 | 113 / 205 |
| 16 | 15 | 16 × 13, 11 × 1 | 113 / 205 |
| 15 with synthetic block 8 | 7 | 8 × 20, 3 × 1 | 106 / 142 |

The NVFP4 K=15 control also used 16 rows in 14 rounds followed by
14 rows once (112 / 223). A remaining budget of 1 skipped verification.
Budgets of 2, 15 and 16 bounded verification to 2, 15 and 16 rows. A
legacy adaptive run at a ceiling of 15 started at 7. Zero retains the
legacy omitted-value convention. The defaults remain DF2 server 7,
benchmark 15 and n-gram 5, with n-gram capped at 7. Never label the
B server run as a fixed-15 measurement.

## API and memory

Run nine cases with and without streaming, including required function,
JSON arguments, call ID, continuation with a tool result, structured
JSON, reasoning controls, public content and stop handling. Input
rendering changed, so use fixed token streams for numerical comparisons.

| Format | B plain | B DF2 7 | C plain | C DF2 7 | C DF2 15 |
|---|---:|---:|---:|---:|---:|
| INT4 | 2/18 | 2/18 | 18/18 | 18/18 | 18/18 |
| NVFP4 | 2/18 | 2/18 | 18/18 | 18/18 | 18/18 |

These are **combined** template and response passes. B executed the
required tool. In each B run 16 templates differed and 10 responses
reached the output budget. C passed all 108 checks. A could not load the
local INT4 target because its loader required NVFP4 embedding components.
Only NVFP4 is a common format for all four trees.

The INT4 DF2 K=7 allocation check used a fresh process with one active
64-output request per configuration. Values are GiB.

| Slots | Snapshot count | B allocated KV | C allocated KV | Delta | B / C max RSS |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 1.00 | 1.39 | 0.39 | 30.30 / 30.29 |
| 2 | 0 | 2.01 | 2.78 | 0.77 | 30.29 / 30.29 |
| 4 | 0 | 4.02 | 5.55 | 1.53 | 30.29 / 30.29 |
| 8 | 0 | 8.03 | 11.11 | 3.08 | 30.30 / 30.29 |
| 1 | 16 automatic | 10.57 | 17.11 | 6.54 | 30.30 / 30.29 |

Zero swap was observed. These are not fully populated multi-slot RSS
measurements. The extra 8192 rows on the live rings also affect full-ring
snapshot allocation.

## Cache regression and control

The initial C implementation validated the retained KV interval, including
speculative writes, yet the raw longest match changed the shape of the
remaining prefill. With a 10241-token prompt, reusing 10236 rows turned
a final single-row call into a five-row one. Both plain and K=15 kept
the same first argmax but later generated different IDs. A fresh
process with a forced cut at 10236 reproduced the same changed logits
and response. The maximum absolute logit difference against the ordinary
fresh run was 0.206077 and relative L2 was 0.004493.

Using only whole completed chunks restored 8192 tokens and recalculated
2049. With DF2 K=15 at `5977952` the internal first-token times for that
case were 4413 ms with history and 21614 ms from scratch. Across all
14 scenarios and 17 follow-ups, generated IDs, responses and all 202048
first logits matched the fresh controls, including the 8192-row rewind
boundary. The initial longest-match mode matched 16/17 ID sequences and
5/17 complete logit vectors. These are single diagnostic observations
with snapshots off. See [the numerical probe](muse_glimmer_cache_probe.md).

Plain decode also matched all 17 aligned follow-ups exactly. At 10241
tokens its internal first-token times were 4345 ms with history and
21254 ms from scratch. These checks used fresh comparison processes and
the diagnostic build. The Metal Muse in-place default therefore uses
aligned boundaries. Snapshot-enabled restores are a separate policy.
See [the chunk rule](muse_glimmer_wave26.md) for the cost on short prompts.
