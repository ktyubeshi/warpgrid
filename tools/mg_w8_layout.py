"""Serial E48 INT4 layout screen. Does not change profile defaults."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess

def check_gpu_exclusive():
    # Match executable basenames only. A repository path in an editor or
    # compiler argument is not a concurrent inference process.
    processes = subprocess.check_output(["ps", "-ax", "-o", "comm="], text=True)
    for command in processes.splitlines():
        name = Path(command.strip()).name
        if name == "warpgrid" or name.startswith("warpgrid_") or name == "test_metal_kernels":
            raise RuntimeError(f"Concurrent GPU process: {name}")



def copy_prompt():
    rows = [f'{{"port":{3000+i},"enabled":true,"group":"east"}}' for i in range(36)]
    return "Output the entire JSON array below exactly. No Markdown.\n[" + ",\n".join(rows) + "]\n\nAnswer:\n"


LAYOUTS = {
    "base": {},
    "pack": {"WARPGRID_MG_PREPACK": "gate_up_pair"},
    "bf16": {"WARPGRID_MG_RESIDENT_BF16": "ffn"},
}


def measure(opts, width, layout):
    name = f"w{width}_{layout}"
    path = opts.out / (name + ".jsonl")
    if path.exists():
        raise FileExistsError(path)
    env = {k: v for k, v in os.environ.items() if not k.startswith("WARPGRID_")}
    env.update(WARPGRID_MG_OPT_PROFILE="m3_ultra", **LAYOUTS[layout])
    cmd = [str(opts.binary.resolve()), "--model", str(opts.model), "--max-seq-len", "8192",
           "--max-slots", "1", "--bench", "--bench-tokens", "256", "--bench-warmup", "0",
           "--bench-repeats", "2", "--bench-jsonl", str(path), "--bench-run-id", name,
           "--bench-case-id", "json_layout", "--bench-variant", layout, "--bench-pair-id", "0",
           "--prompt", copy_prompt()]
    if width > 1:
        cmd += ["--dflash2", str(opts.assistant), "--draft-k", "7"]
        env.update(WARPGRID_MG_W8_ROUTE="suffix", WARPGRID_MG_W8_MAX_W=str(width))
    with (opts.out / (name + ".log")).open("x") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=log, check=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    st, = [r for r in rows if r["type"] == "startup"]
    flags = st["flags"]
    if (flags["quant_format"] != "int4" or flags["prepack_eff"] != ("gate_up_pair" if layout == "pack" else "off")
            or flags["resident_bf16"] != ("ffn" if layout == "bf16" else "off")):
        raise ValueError(f"{name} unexpected effective layout")
    trials = [r for r in rows if r["type"] == "trial"]
    if len(trials) != 2 or any(t["emitted"] != 255 or t["stop_reason"] != "length" for t in trials):
        raise ValueError(f"{name} incomplete trials")
    exact = [r for r in rows if r["type"] == "spec_round" and r["source"] == "w8_suffix" and r["verify_m"] == width]
    if width > 1 and {r["trial_idx"] for r in exact} != {0, 1}:
        raise ValueError(f"{name} requested width not exercised in both trials")
    return dict(width=width, layout=layout, binary=st["binary_sha256"], load_ms=st["load_ms"],
                allocated_bytes=st["current_allocated_bytes"], kv_bytes=st["kv_bytes"],
                request_ms=[t["request_total_ms"] for t in trials], ttft_ms=[t["ttft_ms"] for t in trials],
                output=[t["output_sha256"] for t in trials], exact_calls=len(exact),
                exact_ms=statistics.median(r["round_ms"] for r in exact) if exact else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "model", "assistant", "out"):
        ap.add_argument("--" + arg, type=Path, required=True)
    ap.add_argument("--widths", nargs="+", type=int, choices=(1, 8, 16, 32, 64), default=[1, 8, 16, 32, 64])
    opts = ap.parse_args()
    check_gpu_exclusive()
    opts.out.mkdir(parents=True, exist_ok=True)
    reference = None
    with (opts.out / "results.jsonl").open("x") as result:
        for width in opts.widths:
            for layout in LAYOUTS:
                row = measure(opts, width, layout)
                if reference is None:
                    reference = row
                row["matches"] = (row["output"] == [reference["output"][0]] * 2 and row["binary"] == reference["binary"])
                print(json.dumps(row), file=result, flush=True)
                print(width, layout, row["matches"], row["request_ms"], flush=True)
                if not row["matches"]:
                    raise ValueError("Output or binary changed, inspect raw trials")


if __name__ == "__main__":
    main()
