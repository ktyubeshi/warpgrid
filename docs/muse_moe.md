# Muse INT4 residual-gain routing

This is a top-1 routing experiment on the fixed blocks in muse_collection.md.
All experts share the same five-layer DFlash2 checkpoint. The only expert
parameters are ten multipliers, in attention then MLP order per layer. A
per-block three-way linear classifier selects one vector. This does not
implement runtime routing in the Metal server.

## Reproduce

Use the same tool directory and dependencies as the collection, plus NumPy.
Verify the downloaded checkpoint files using mg_colab.fetch on the GPU host
before starting. The default cache path is /content/muse-int4. Include the
three text shards, assistant and tokenizer. Run in a fresh working directory.

```sh
python tools/mg_moe.py --data /path/to/traces.jsonl.gz --context-cache ctx.pt
python tools/mg_moe_report.py moe-result.json
```

The script also reads a compact version of the same JSONL containing id,
domain, group, split, input_ids, target and old (the list of draft ID arrays).
The cache stores recomputed BF16 contexts and padding lengths. It is local
to the inputs, prefill batch size, model revisions and GPU setup. Remove or
rename the cache after changing the prefill implementation. Use smaller
--prefill and --batch values for less memory. File hashes and package
versions matter for reproduction. Monitor Colab usage and release the VM.

## Estimation

1. Teacher-force each recorded prefix up to, and excluding, its anchor.
   Concatenate five hidden states, apply the draft projection and normalize.
   The left padding is masked. The cached contexts contain no future target
   IDs. The original greedy continuation is the fixed scoring reference.
2. Train a three-output ridge classifier on the last projected vector with
   either 128 pooled features or all 6656. Choose dimension and regularization
   on dev accuracy. The exported matrix includes training-set scaling.
   Use the argmax of x @ weight + bias in the order code, en, ja. For the
   128-feature version, average contiguous groups of 52 first.
3. Search within [0.9,1.1] using a seed-37 sample of 192 training blocks per
   domain. Evaluate identity and 20 coordinate perturbations, followed by 32
   rounds of mutation and crossover. Each round adds a shared candidate
   scored in every domain and a domain-specific candidate for each domain.
   This gives the specialist search extra flexibility and a larger candidate
   pool. These are empirical winners within a finite search.
4. Re-rank the top six non-identity candidates per search on the full training
   fold, also considering shared candidates for each domain. Validate the
   top three per search plus identity and the shared shortlist. Maximize
   mean matching prefix length, breaking ties by first-position match rate.
   Freeze all choices before test evaluation.
5. Compare the original, shared, label-selected and classifier-selected
   vectors on identical test rows. Verify identity against an unscaled call
   and mixed-batch routing against independent expert runs. The main metric
   is mean matching tokens per block, up to 15 and capped at available
   gold tokens. Averages pool blocks rather than weighting domains equally.
   Intervals use 20,000 paired cluster bootstrap draws over tasks and topics,
   with paired English and Japanese topics and separate code draws. Each
   stratum has only eight held-out groups. Intervals describe test variation
   conditional on the selected policy and do not include search variability.

The full-vocabulary PyTorch draft path bypasses native pruning. Mixed precision
and batching can alter greedy IDs, so compare against the same-run control.
Fixed anchors do not move with acceptance. Matching prefix improvements alone
do not establish speedup. Remeasure using native dynamic scheduling, selector,
router overhead, throughput and held-out production-like prompts on Metal.
