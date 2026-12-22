"""Serial loopback SSE benchmark for Muse Glimmer prefix snapshots."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import time


def digest(data):
    return hashlib.sha256(data.encode()).hexdigest()


def source(lines, edit):
    target = lines * 7 // 10
    return source_at(lines, target, edit)


def source_at(lines, target, edit):
    return source_revision(lines, target, {target: edit})


def source_revision(lines, target, edits):
    return ("Read this C++ file.\n" +
            "".join(f"static const int item_{i:04d} = {i * 17 + edits.get(i, 0)};\n"
                    for i in range(lines)) +
            f"Return only the integer assigned to item_{target:04d}. No explanation.")


def stream(port, prompt):
    body = json.dumps(dict(model="Muse-Glimmer-1.5", messages=[dict(role="user", content=prompt)],
                           temperature=0, max_tokens=768, stream=True,
                           reasoning_effort="low"))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.status)
        first = usage = stop = None
        content = []
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            choice = event["choices"][0]
            piece = choice["delta"].get("content")
            if piece:
                if first is None:
                    first = time.perf_counter()
                content.append(piece)
            if choice.get("finish_reason"):
                stop = choice["finish_reason"]
                usage = event["usage"]
        else:
            raise ValueError("incomplete SSE")
        end = time.perf_counter()
        if not usage or first is None:
            raise ValueError("missing usage or visible content")
        return dict(prompt_sha=digest(prompt), output_sha=digest("".join(content)),
                    tokens=usage["prompt_tokens"], cached=usage["prompt_tokens_details"]["cached_tokens"],
                    generated=usage["completion_tokens"], stop=stop,
                    ttft=round((first-start)*1000, 2), total=round((end-start)*1000, 2))
    finally:
        conn.close()


def validate(row, lines, edit, reference=None):
    validate_at(row, lines * 7 // 10, edit, reference)


def validate_at(row, target, edit, reference=None):
    name = row["case"]
    cached = row["cached"]
    if type(cached) is not int or not 0 <= cached < row["tokens"] or cached % 64:
        raise ValueError(f"{name} invalid cache length")
    if name == "cold" and cached:
        raise ValueError("restart the server before benchmarking")
    expected = str(target * 17 + edit)
    if row["stop"] != "stop" or row["output_sha"] != digest(expected):
        raise ValueError(f"{name} did not return exactly the expected integer")
    keys = ("case", "prompt_sha", "output_sha", "tokens", "generated", "stop")
    if reference is not None and any(row[k] != reference[k] for k in keys):
        raise ValueError(f"{name} output or input mismatch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18761)
    parser.add_argument("--lines", type=int, default=610)
    parser.add_argument("--edits", type=int, default=2)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.lines < 1 or args.edits < 1:
        parser.error("lines and edits must be positive")
    ref = [json.loads(s) for s in args.reference.read_text().splitlines()] if args.reference else None
    cases = [("cold", 0), ("repeat", 0)]
    cases.extend(("edit" if n == 1 else f"edit{n}", n) for n in range(1, args.edits + 1))
    cases.append(("return", 0))
    if ref is not None and len(ref) != len(cases):
        raise ValueError("incomplete reference")
    with args.out.open("x") as log:
        for i, (name, edit) in enumerate(cases):
            row = dict(case=name, **stream(args.port, source(args.lines, edit)))
            print(json.dumps(row), file=log, flush=True)
            print(name, row["tokens"], row["cached"], row["ttft"], row["total"], row["output_sha"][:8], flush=True)
            validate(row, args.lines, edit, ref[i] if ref is not None else None)


if __name__ == "__main__":
    main()
