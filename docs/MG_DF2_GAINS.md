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
