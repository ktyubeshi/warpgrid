# DFlash2 residual gains on M3 Ultra

## E1 — Metal intervention

The optional environment variable `WARPGRID_MG_DF2_GAINS` takes ten comma-separated numbers in [0.9, 1.1]. In layer order, each pair scales the attention and MLP branch respectively. The setting requires a five-layer Muse Glimmer DFlash2 assistant. With no setting the gains are all one, including on other assistant depths. The target model and checkpoint files stay unchanged.

```sh
WARPGRID_MG_DF2_GAINS=1.04,1,1,1,1,1,1,1,1,1 ./warpgrid --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7
```

Each Metal addition uses the BF16 convolution result and computes `residual + gain * branch` in float before storing the BF16 residual. The existing unrounded attention sum and rounded MLP sum feed RMSNorm. The fused path and both separate paths carry the coefficient in their dispatch constants. There is no extra dispatch. The gains belong to the loaded model and are shared across slots. This experiment uses one slot, one candidate per process and multiple prompts per candidate. It does not implement runtime routing.

## E2 — parity against the base revision

On macOS, point MODEL and DRAFT at the local Muse Glimmer 1.5 30B INT4 and matching INT4-assistant safetensors directories. Run from the repository root with Xcode Metal tools available. Use the same toolchain for both builds. The probe hashes prompt and consumed output IDs including EOS before SSE channel parsing.

```sh
git worktree add --detach ../warpgrid-before-gains ac64c2fa4c070af461f34e08c85bd839d002bf5c
make -C ../warpgrid-before-gains -j4 tools/mg_server_probe
make -j4 tools/mg_server_probe tests/test_mg_df2_gains tests/test_metal_kernels
./tests/test_mg_df2_gains
./tests/test_metal_kernels
for f in 0 1; do
  python3 tools/mg_df2_gains.py --model "$MODEL" --assistant "$DRAFT" \
    --reference ../warpgrid-before-gains/tools/mg_server_probe \
    --fusion "$f" --parity-only --out "parity-$f" || exit 1
done
```

The Metal kernel test compares fused and separate residuals to a host reference with gains 1, 0.9375 and 1.0625. The driver requires identical prompt/output hashes, lengths, stop reasons and every parsed WidthTrace round for the training prompts. It writes parity.json only after success. Without --reference the check compares unset versus explicit unit gains on the **same** executable. This weaker smoke check cannot detect a regression shared by both runs. The startup marker checks availability of the requested fused pipeline. An individual execution can still take a fallback path.

## E3 — domain experiment

```sh
python3 tools/mg_df2_gains.py --model "$MODEL" --assistant "$DRAFT" \
  --reference ../warpgrid-before-gains/tools/mg_server_probe \
  --k 7 --fusion 1 --rounds 0 --out pilot

python3 tools/mg_df2_gains.py --model "$MODEL" --assistant "$DRAFT" \
  --reference ../warpgrid-before-gains/tools/mg_server_probe \
  --data bench/mg_df2_domains.json --rounds 2 --children 4 --seed 42 --out search42
```

Use a fresh output directory. The driver reuses the Wave 17 loopback server, greedy sampling, fixed width, width trace validator and speculative status counters. It requires token hashes even for non-unit candidates. A changed output aborts the run. History, n-gram and tree trials are excluded by rejecting unsupported traces. Hashes and numerical traces are saved without raw text or token IDs. The process restarts for every distinct candidate and split. Keep the input order fixed to reproduce within-process prefix reuse. Startup and probe timings are unsuitable for production speed claims.

The sample JSON covers Japanese prose, Python, math and JSON. Replace it with larger disjoint train/test sets before drawing conclusions. Avoid near-duplicates across splits and control for language versus task. Each split needs at least two unique prompts per domain. Use prompts long enough to exercise verification.

* **settings.json** identifies the binaries, model files, prompts and search settings.
* **observations.jsonl** contains individual rounds, counts and hashes. The score is accepted draft tokens divided by verification steps per prompt, including shortened final rounds and excluding bonus tokens. Each prompt has equal weight within its domain.
* **report.json** gives the best observed gains per domain and a pooled winner with equal domain weights. All domains see the same training pool. Start at unity and try ±0.04 on each axis (21 candidates). Each additional round samples clipped Gaussian perturbations around each distinct winner. Ties favor earlier candidates. Only selected candidates and unity run on test prompts.
* **heldout** has experts as rows and test domains as columns. **pairs** reports left minus right and RMS distance in percentage points. Compare with **domain.*.within_rms_pp**, the mean distance between 250 pairs of bootstrap winners from the fixed training pool. **domain.*.pooled.delta** is the specialist's mean gain over the pooled winner on its own test prompts. The paired 95% bootstrap interval uses 1,000 resamples and ignores search uncertainty and multiple comparisons. Repeat seeds and use fresh test prompts after tuning. A large coefficient distance alone is insufficient evidence for routing.

CPU checks from the repository root (Python 3.10+ and C++20):

```sh
c++ -std=c++20 -Isrc tests/test_mg_df2_gains.cpp -o /tmp/test_mg_df2_gains && /tmp/test_mg_df2_gains
python3 -m unittest bench.tests.test_mg_df2_gains bench.tests.test_mg_wave17_server
```

## E4 — Draft Replay Evaluator

Run a resident Metal worker to avoid repeating target inference for every
candidate. The worker uses the same model directories as E3. It owns one
model pair and a single slot for the run. It never starts an HTTP server.

```sh
make -j4 tools/mg_df2_replay tests/test_mg_df2_replay
./tests/test_mg_df2_replay

# Check baseline reproduction first.
python3 tools/mg_df2_replay.py --model "$MODEL" --assistant "$DRAFT" \
  --parity-only --out replay-parity

# Unity and 20 single-axis changes, followed by held-out cross evaluation.
python3 tools/mg_df2_replay.py --model "$MODEL" --assistant "$DRAFT" \
  --k 7 --tokens 128 --rounds 0 --out replay-pilot

# Joint search using the same candidate generator and report as E3.
python3 tools/mg_df2_replay.py --model "$MODEL" --assistant "$DRAFT" \
  --data bench/mg_df2_domains.json --rounds 2 --children 4 --seed 42 \
  --cache-mib 2048 --out replay-search
```

1. Each prompt is rendered with the Muse chat template and low reasoning effort.
   Capture uses ordinary greedy draft and target verify calls with unit gains.
   It records the committed token stream, live proposals and the context K/V
   produced from target taps. Rejected suffix rows are never committed.
2. Only the ten residual gains may change. Context K/V is computed independently
   from the taps, feature projection, normalization and per-layer K/V projections.
   Changing those weights would require new tapes. Use one fixed width, model
   pair and fusion mode per run.
3. For each candidate the worker restores the prompt's K/V on device. Attention
   uses only history before the current anchor. Each draft is compared to the
   fixed continuation up to its first mismatch. The next anchor advances by
   the matches plus a bonus, capped by EOS. A single remaining output is scalar.
   The original budget determines tail widths so early EOS cannot leak into
   the proposed block size. Candidate boundaries can differ from the reference.
4. Unit replay must reproduce every live anchor, width, proposed token (even
   rejected ones), and accepted length before scoring other candidates. Each
   split starts from unity. The training tapes are released before collecting
   test prompts. A parity-only run checks training prompts only.

The cache is private Metal memory scoped to the process. No checkpoint changes,
prompt text, raw IDs or K/V are written to result files. The default 2048 MiB cap
covers snapshot buffers only. For five layers, eight KV heads, head dimension
128 and BF16, each committed position costs 20 KiB. Increase the cap or reduce
the data per split if necessary. Prompt tokens plus requested generation must
fit both the context and the DF2 ring without wrap. Overflows, empty speculative
runs, and parity failures stop the study. The timeout is per worker response,
including a whole split for one candidate.

* `parity.json` reports the checked splits, cache size and unit replay time.
* `observations.jsonl` records one trace per prompt and candidate. Each tuple is
  [absolute anchor position, proposal width, accepted count].
* `report.json` uses E3's scoring, bootstrap and held-out matrix, with
  `mode=fixed_greedy_replay`.

This estimates acceptance on a fixed greedy trajectory. A different live
verification width or batching path can change target rounding and future taps.
The replay worker uses separate draft and verify calls, with no HTTP sampling
processors, tree, adaptive width or chained verification. Validate finalists
with E3 and measure actual tokens/second separately. This tool targets Apple
Metal. Its host algorithm and protocol can be tested on Linux:

```sh
c++ -std=c++20 -Isrc tests/test_mg_df2_replay.cpp -o /tmp/test_mg_df2_replay
/tmp/test_mg_df2_replay
python3 -m unittest bench.tests.test_mg_df2_replay
```
