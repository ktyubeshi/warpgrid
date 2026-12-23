# Wave 23 — Select checkpoints from recurring edit positions

`WARPGRID_MG_PREFIX_CHUNKS=observed` enables a single-slot, text-only
alternative to [retain](muse_glimmer_wave21.md). It tracks distinct aligned
edit positions up to the snapshot budget. Only a repeated position may
change the extra rolling checkpoint, and only if the next known edit is
at least 512 tokens away on both sides. A short match, image input or
a change to the first 512 tokens clears the hint history. The hint
never authorizes reuse. The radix match and snapshot checks still decide.

When space is needed, the ordinary eviction pass can prefer an earlier
snapshot along an unbranched path to another live snapshot. A fork
terminates the search. Pins, references and protected tails keep their
existing behavior. Switch back to `retain` or `rolling` for the controls.

Use the Wave 21 cumulative command with `--retry-first` and a new server
for each policy. Single passes on M3 Ultra gave these totals.

| Input / slots | Policy | Restored tokens | Return s | Retries s | Entire sequence s |
|---|---|---:|---:|---:|---:|
| 3102 / 8 | rolling | 17216 | 6.527 | 13.239 | 58.012 |
| 3102 / 8 | retain | 16128 | 0.803 | 19.638 | 58.679 |
| 3102 / 8 | observed | 20096 | 0.803 | 13.208 | 51.650 |
| 4782 / 16 | rolling | 37568 | 9.825 | 18.362 | 131.987 |
| 4782 / 16 | retain | 41536 | 0.925 | 18.870 | 123.231 |
| 4782 / 16 | observed | 47360 | 1.065 | 12.997 | 108.445 |

All 30 requests matched both earlier controls in prompt, response,
consumed IDs, lengths and stop reason. Saved-token totals matched the
CPU prediction. These are historical controls and one pass per policy.
Random rewind simulations sometimes lost useful checkpoints. Keep
the option experimental and repeat with the upstream fixes before
using the speed difference as a recommendation.
