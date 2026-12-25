# Muse INT4 block traces

Run from the tools directory with Python 3.11+, PyTorch 2.8+, Triton,
tokenizers, safetensors and requests on a CUDA VM. Place mg_colab.py,
mg_inputs.py, mg_collect.py and mg_unpack.py together. Model downloads
use the revisions and SHA-256 checks in mg_colab.py. Allow 17 GB for model
files plus working space. Use a fresh output directory. The Colab CLI can
upload each file and run the script using a Python subprocess in colab exec.

```sh
python mg_collect.py --steps 32 --batch 128
```

Copy every completed trace-*.jsonl.gz to the local machine and verify transfer
before terminating the VM. On the local machine run

```sh
python tools/mg_pack.py traces/ dataset/ /path/to/tokenizer.json
```

The packer expects all 2,304 prompts and one control. It checks prompt IDs,
input tokenization, decoded continuations, top-1 consistency, prefix lengths
and feature alignment. The control is excluded from the data. Cold download
and compute time depend heavily on the runtime. Check session usage, stop
your named session explicitly, and verify the assignment was released.

## Data contract

The dataset consists of completions of synthetic raw textual prefixes, not
chat turns. No private data is required. Topic IDs for matched English and
Japanese prompts share a split. Code groups are separate tasks rendered in
four languages with three variable names. Within-language templates recur
by design. Hold out groups, not individual rows or blocks.

* traces.jsonl.gz has one UTF-8 JSON object per prompt. id is unique,
  group identifies a topic or task, variant the template, split is train,
  dev or test. input_ids includes BOS. target contains model-generated
  greedy continuation IDs, including EOS when reached. text decodes target.
  target_top5 and target_logp5 contain the top five IDs and natural log
  probabilities after the target output multiplier and softcap.
* For a block starting at s, the context is input_ids followed by target[:s].
  anchor is target[s]. The assistant receives the anchor and 15 mask tokens.
  Compare draft against target[s+1:s+16], stopping at the end of the row.
  top5 and logp5 describe the full-vocabulary assistant distribution. gold_rank
  is one plus the count of strictly higher logits. gold_logp is the natural
  log probability assigned to the target token. A tied token may have rank 1
  without being the selected argmax. matches stops at the first disagreement.
* context.safetensors contains context[feature_row], the BF16 6656-wide
  vector for the last token before the anchor, after concatenating target
  taps 1, 13, 25, 37, 49 and applying assistant fc and hidden_norm. feature is
  its compact representation, means of 128 consecutive groups of 52 values.
  Neither representation uses future tokens. This is a routing feature,
  not the entire sequence of KV states needed for replay.
* summary.csv reports per-split micro averages. first_match is a fraction of
  blocks, mean_matches is measured in tokens per block, top1_all includes
  positions after mismatches, and mean_gold_nll is in nats per valid position.
  These fixed-stride observations do not measure native acceptance or speed.

Use the baseline gains (all ones) as the control. For routing, use the causal
features and anchor only. Never feed the gold tokens, scores or target text to
a pre-draft router. A single expert cannot label which expert would win.
Evaluate candidate experts against the same prefixes before fitting a router.
The PyTorch reference omits native candidate pruning and uses full vocabulary.
The low-memory CUDA path expands fractional Q4 one matrix at a time. On T4
the linear projections use FP16 operands after BF16 rounding, and round the
result to BF16. The attention path uses FP32 on T4. Results can differ from
native Metal or other GPUs. Compare shortlisted policies separately on Metal.

index.csv provides a compact per-input view. It flags early EOS, case-insensitive
TODO substrings and exact duplicate decoded output within each domain, and
lists the matches and feature offsets for anchors at offsets 0 and 16.
Those flags are retrospective audit fields and are unsuitable for routing.
The JSONL is authoritative for runs with more than two blocks.
