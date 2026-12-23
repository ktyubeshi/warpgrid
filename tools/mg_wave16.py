"""Check and summarize the complete output of the Wave 16 Metal probe."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

VARIANTS = ("sg8", "residual", "fp32", "multi", "fp32_1", "fp32_2", "fp32_8", "sg8_8")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def summarize(rows):
    errors = {v: {} for v in VARIANTS}
    times = {v: {} for v in VARIANTS}
    splits = {}
    for fields in rows:
        require(len(fields) >= 2 and fields[1] in errors, "unknown variant")
        kind, v, *values = fields
        if kind == "error":
            part, index, n, changed, peak, squared, norm = values
            key = (part, int(index))
            n, changed = int(n), int(changed)
            peak, squared, norm = float(peak), float(squared), float(norm)
            require(key not in errors[v] and n > 0 and 0 <= changed <= n, "invalid output count")
            require(all(math.isfinite(x) and x >= 0 for x in (peak, squared, norm))
                    and (peak > 0) == (changed > 0) == (squared > 0), "invalid error")
            errors[v][key] = n, changed, peak, squared, norm
        elif kind == "time":
            pair, us, split = values
            pair, us, split = int(pair), float(us), int(split)
            require(pair not in times[v] and math.isfinite(us) and us > 0, "invalid timing")
            require(1 <= split <= 8 and splits.setdefault(v, split) == split, "split changed")
            times[v][pair] = us
        else:
            raise ValueError("unknown metric")
    base = errors["sg8"]
    m = len(base)//4
    expected = {(part, i) for part in ("q", "k", "v", "gate") for i in range(m)}
    require(4 <= m <= 8 and set(base) == expected, "missing SG8 output")
    require(set(times["sg8"]) == set(range(24)), "incomplete SG8 timings")
    result = {}
    for v in VARIANTS:
        data, t = errors[v], times[v]
        require(set(data) == expected and t.keys() == times["sg8"].keys(), "incomplete variant")
        require(all(data[k][0] == base[k][0] and data[k][4] == base[k][4] for k in expected),
                "different reference")
        split = {"multi": 1, "fp32_1": 1, "fp32_2": 2, "fp32_8": 8, "sg8_8": 8}.get(v, splits["sg8"])
        require(splits[v] == split, "unexpected split count")
        size, changed, peak, squared, norm = zip(*data.values())
        require(sum(norm) > 0, "empty reference")
        result[v] = dict(width=m, splits=split, changed=sum(changed), elements=sum(size),
                         max_abs=max(peak), relative_l2=math.sqrt(sum(squared)/sum(norm)),
                         min_us=min(t.values()), median_us=statistics.median(t.values()),
                         max_us=max(t.values()), paired_ratio=statistics.median(
                             t[i]/times["sg8"][i] for i in t))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open(newline="") as f:
        print(json.dumps(summarize(csv.reader(f)), indent=2, allow_nan=False))
