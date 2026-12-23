# Wave 26 — Preserve the cold prefill partition during in-place reuse

The physical ring check and numerical reproducibility cover different
failure modes. In an INT4 trial with a 10240-row SWA ring, the last five
tokens of an edited 10241-token prompt were prefetched together on a hit.
A fresh run produced five chunks of 2048 and one final row. The first
argmax agreed, but the generated tokens subsequently diverged in both
plain decode and DF2 at K=15. The seed generated a single token, so it
left no rejected verification rows. Both rings contained the required
history. See [the shape-control probe](muse_glimmer_cache_probe.md).

## Experiment

With no snapshots, Metal Muse Glimmer uses completed chunks by default.
The equivalent explicit `WARPGRID_MG_INPLACE_REUSE=aligned` tracks a separate
end position for each slot. Only contiguous, full, **non-final** prefill
chunks advance that end. Prior generated tokens, verification tails and
partial prompt chunks cannot advance it. Compute the longest common
prefix while leaving a final logit to calculate. Cap it by the recorded
end, round down to a full chunk, and then check the high water and both
retained intervals at that earlier position. The same decision drives
scheduling and admission. If the earlier position falls outside retention,
recompute from scratch. A shorter branch must retain the old high water.
When the first retained assistant projection straddles the start of the
required history, project its whole input chunk. This preserves its shape
across changes in prompt length. The live ring still bounds retention.

The tradeoff is extra prefill work. A prompt shorter than one full chunk
gets no aligned hit. In the 10241-token case the eligible prefix is 8192,
leaving 2049 input tokens. In-place reuse does not use radix snapshots.
Use the existing `lcp` mode to isolate the effect of the boundary rule.

```sh
make -j8 tools/mg_server_probe tests/test_host tests/test_mg_cache_probe
tests/test_mg_cache_probe
python3 -B -m unittest discover -s bench/tests -p 'test_mg_wave17_cache.py'
out=$(mktemp -d)
python3 tools/mg_wave17_cache.py --binary tools/mg_server_probe \
  --model "$MODEL" --dflash2 "$DRAFT" --draft-k 15 --cases wrap-after \
  --inplace-reuse lcp --split-cold --numeric-logits --out "$out/shape.jsonl"
python3 tools/mg_wave17_cache.py --binary tools/mg_server_probe \
  --model "$MODEL" --dflash2 "$DRAFT" --draft-k 15 --cases all \
  --inplace-reuse aligned --strict-logits --out "$out/aligned.jsonl"
```

The first command deliberately reproduces a failing comparison. Run the
second command independently, then repeat both without the assistant.
The probe records the warm request, a fresh process with the original
partition, and optionally another fresh process with a cut at the hit.
The valid comparison requires the same full tokenized prompt and actual
suffix partition. The split control can help explain a mismatch. Only the
ordinary cold process is the reference for the aligned mode.
