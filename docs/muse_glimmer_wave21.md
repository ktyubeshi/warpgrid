# Wave 21 — Retaining the restored endpoint

Set `WARPGRID_MG_PREFIX_CHUNKS=retain` to try retaining a recently
restored tail snapshot on a single-slot Muse Glimmer Metal server. The
preference affects ordinary eviction only, and does not override pins or
live references. It is cleared on reuse. Use `rolling` to return to the
Wave 13 policy. All other configurations retain their previous behavior.

## Reproduction

Use the Wave 13 server command with INT4, the M3 Ultra profile, DF2 k=2,
`WARPGRID_MG_ATTN_SPLIT_KV=decode`, W8 off, 2,048-token chunks and a
65,536-token context. Start a fresh server per condition.

```sh
out=$(mktemp -d)
python3 tools/mg_wave12.py --port 18761 --lines 250 --rounds 2 \
  --cumulative --retry-first --out "$out/rolling.jsonl"
# Restart with retain and the same WARPGRID_MG_PREFIX_SNAPS=8.
python3 tools/mg_wave12.py --port 18761 --lines 250 --rounds 2 \
  --cumulative --retry-first --reference "$out/rolling.jsonl" --out "$out/retain.jsonl"
```

Repeat with 390 lines, four rounds and 16 snapshots. These single-pass
measurements used the token-digest probe. Greedy IDs, generated counts,
stop reasons and answers agreed on all 30 paired requests.

| Snapshot budget | Input tokens | Requests | Policy | Return ms | Three retries ms | Entire sequence ms |
|---|---:|---:|---|---:|---:|---:|
| 8 | 3102 | 12 | rolling | 6527 | 13239 | 58012 |
| 8 | 3102 | 12 | retain | 803 | 19638 | 58679 |
| 16 | 4782 | 18 | rolling | 9825 | 18362 | 131987 |
| 16 | 4782 | 18 | retain | 925 | 18870 | 123231 |

Retaining the original displaced useful checkpoints for the retries at
eight snapshots. A faster return alone is insufficient for adoption.
