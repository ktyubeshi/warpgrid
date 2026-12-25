"""Paired held-out comparisons, resampling whole topics and code tasks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

DOMAINS = ("code", "en", "ja")
METRICS = ("base", "shared", "labelled", "routed")


def summarize(records):
    rng = np.random.default_rng(123)
    # English and Japanese share the same topics. Code task IDs are unrelated.
    strata = {}
    for row in records:
        family = "code" if row["domain"] == "code" else "prose"
        task = strata.setdefault(family, {}).setdefault(row["group"], np.zeros(5))
        task += np.array([1] + [row[k] for k in METRICS])
    res = np.zeros((20000, 5))
    for groups in strata.values():
        x = np.stack(list(groups.values()))
        res += x[rng.integers(len(x), size=(len(res), len(x)))].sum(axis=1)
    means = res[:, 1:] / res[:, :1]
    data = np.array([[r[k] for k in METRICS] for r in records])
    summary = {
        "blocks": len(records),
        "route_accuracy": np.mean([r["domain"] == r["route"] for r in records]),
    }
    for i, k in enumerate(METRICS):
        summary[k] = float(data[:, i].mean())
        summary[k + "_first"] = float((data[:, i] > 0).mean())
    for j, k in enumerate(("base", "shared")):
        diff = data[:, 3] - data[:, j]
        lo, hi = np.quantile(means[:, 3] - means[:, j], [0.025, 0.975])
        summary.update(
            {
                f"vs_{k}_delta": diff.mean(),
                f"vs_{k}_pct": 100 * diff.mean() / summary[k] if summary[k] else None,
                f"vs_{k}_low": lo,
                f"vs_{k}_high": hi,
                f"vs_{k}_wins": int((diff > 0).sum()),
                f"vs_{k}_losses": int((diff < 0).sum()),
            }
        )
    return summary


def report(path):
    result = json.loads(path.read_text())
    records = result["test"]
    assert result["identity_ok"]
    assert all(
        row["experts"][DOMAINS.index(row["route"])] == row["routed"]
        and row["experts"][DOMAINS.index(row["domain"])] == row["labelled"]
        for row in records
    )
    rows = []
    for d in ("all", *DOMAINS):
        selected = [r for r in records if d == "all" or r["domain"] == d]
        rows.append({"domain": d, **summarize(selected)})
    with path.with_name("cross.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "domain",
                "blocks",
                "base",
                "shared",
                "routed",
                *["fixed_" + d for d in DOMAINS],
            ]
        )
        for d in ("all", *DOMAINS):
            group = [r for r in records if d == "all" or r["domain"] == d]
            w.writerow(
                [
                    d,
                    len(group),
                    *[
                        np.mean([r[k] for r in group])
                        for k in ("base", "shared", "routed")
                    ],
                    *np.mean([r["experts"] for r in group], axis=0),
                ]
            )
    with path.with_name("summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with path.with_name("gains.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["expert"] + [f"{key}{i}" for i in range(5) for key in ("alpha", "beta")]
        )
        for d, g in result["choices"].items():
            writer.writerow([d, *g])
    policy = {"order": DOMAINS, "router": result["router"], "gains": result["choices"]}
    path.with_name("policy.json").write_text(json.dumps(policy))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    print(json.dumps(report(parser.parse_args().result), indent=2))
