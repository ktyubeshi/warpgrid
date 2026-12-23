"""Collect private loopback HTTP trials for mg_wave17.py on a Metal host.

    python3 tools/mg_wave17_server.py --binary ./warpgrid --model MODEL --assistant DRAFT \\
      --variants Cplain:plain C7:7 C15:15 --cases copy ja story 2k --tokens 128 \\
      --pairs 5 --warmup 2 --out RESULTS

Use NAME:plain, NAME:default or NAME:K, optionally followed by :fixed,
:draft_only, :vcap_only, :both, :elastic or :unverified. For older servers
use e.g. B15:15:unverified --binary-for B15=PATH. Such servers receive no
forced profile or policy. Add --env B15:OPT_PROFILE=m3_ultra if appropriate.
The optional --require-token-ids uses the separate mg_server_probe build.
Keep ID diagnostics and normal timing runs separate.

Each case, variant and pair starts a fresh process. Warm trials first prime
the exact same batch. Warmup trials are additional processes excluded from
analysis. Concurrency sets both requests and slots. Request starts follow
SSE header order so a response can be joined to the numeric server request.
Timing includes this stagger in batch_ms. Size labels are nominal. Use the
measured prompt_tokens, including the server's chat template, in reports.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import tempfile
import threading
import time

if __package__:
    from .mg_wave17 import require, validate, valid_warm_hit
else:
    from mg_wave17 import require, validate, valid_warm_hit


HOST = "127.0.0.1"
LINES = {"copy": 0, "2k": 140, "4k": 285, "8k": 610, "16k": 1230, "23k": 1800, "32k": 2460}
POLICIES = ("fixed", "draft_only", "vcap_only", "both", "elastic", "unverified")
SPEC = ("steps", "drafted", "accepted")
PREFIX = "WARPGRID_MG_"


def synthetic(name):
    if name == "short":
        return "Explain how a sundial works and why it can disagree with a clock."
    if name == "ja":
        return "Rustの所有権と借用を、初心者向けに具体的なコード例を交えて説明してください。"
    if name == "story":
        return "Write an original English story about a violin maker investigating a radio signal."
    # Keep the Wave 9 copy task and its 2k prefix reproducible across trees.
    return ("".join(f"static const int item_{i:04d} = {i*17};\n" for i in range(LINES[name]))
            + "\nCopy only the source between BEGIN and END verbatim. No Markdown.\nBEGIN\n"
            + "".join(f"const int sensor_{i:03d} = {i*31+7};\n" for i in range(48))
            + "END\nExact copy:\n")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(folder):
    files = sorted(f for f in folder.iterdir() if f.suffix in (".json", ".safetensors") and f.is_file())
    require(files, "no model files")
    return digest({f.name: sha(f) for f in files})


def variants(args):
    configs = {}
    for spec in args.variants:
        name, k, *tail = spec.split(":")
        require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,63}", name) and name not in configs,
                "invalid or duplicate variant")
        mode = tail[0] if tail else "fixed"
        require(len(tail) <= 1 and mode in POLICIES and (k != "plain" or mode in ("fixed", "unverified")),
                "invalid policy")
        require(k in ("plain", "default") or re.fullmatch(r"[0-9]{1,3}", k), "invalid draft width")
        plain = k == "plain"
        policy = "plain" if plain else "adaptive" if mode in ("draft_only", "vcap_only", "both") else mode
        env = {PREFIX + "WIDTH_TRACE": "1"}
        if mode != "unverified":
            env[PREFIX + "OPT_PROFILE"] = "m3_ultra"
            if not plain:
                env[PREFIX + "SPEC_POLICY"] = mode
        configs[name] = dict(binary=args.binary, policy=policy, legacy=mode == "unverified", env=env,
                             requested_k=None if k in ("plain", "default") else int(k))
    assigned = set()
    for item in args.binary_for:
        name, sep, path = item.partition("=")
        require(sep and name in configs and name not in assigned, "invalid binary override")
        configs[name]["binary"] = Path(path)
        assigned.add(name)
    for item in args.env:
        name, _, tail = item.partition(":")
        key, _, value = tail.partition("=")
        key = key.removeprefix(PREFIX)
        require(name in configs and re.fullmatch("[A-Z][A-Z0-9_]*", key) and value and
                key not in ("TRACE_DISPATCH", "WIDTH_TRACE", "SPEC_POLICY", "LOOKUP_TRACE")
                and PREFIX + key not in configs[name]["env"], "invalid or duplicate environment override")
        configs[name]["env"][PREFIX + key] = value
    for cfg in configs.values():
        path = cfg["binary"].resolve()
        require(path.is_file() and os.access(path, os.X_OK), "missing server executable")
        cfg.update(binary=path, binary_sha256=sha(path))
    return configs


def plan(names, cases, pairs, warmup):
    for phase, count in (("warmup", warmup), ("measure", pairs)):
        for pair in range(count):
            for offset, case in enumerate(cases):
                start = (offset + pair // 2) % len(names)
                order = names[start:] + names[:start]
                for i, name in enumerate(order[::-1] if pair % 2 else order):
                    yield dict(phase=phase, pair_id=pair, case_id=case, variant=name, order=i)


@contextmanager
def exclusive():
    # Serialize this driver across output directories and check older tools too.
    path = Path(tempfile.gettempdir()) / f"warpgrid-mg-{os.getuid()}.lock"
    with os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check_idle():
    commands = subprocess.check_output(["ps", "-ax", "-o", "comm="], text=True)
    for command in commands.splitlines():
        name = Path(command.strip()).name
        require(name not in ("warpgrid", "mg_server_probe", "mg_projection", "test_metal_kernels")
                and not name.startswith("warpgrid_"), "another WarpGrid process is running")


def thermal():
    if platform.system() != "Darwin":
        return None
    # On an idle Mac, pmset can return only "No ... status has been recorded".
    # Capture the current process thermal state outside the timed request.
    try:
        data = subprocess.check_output(["pmset", "-g", "therm"], text=True, timeout=4, stderr=subprocess.DEVNULL)
        cpu = dict(re.findall(r"(CPU_\w+)\s*=\s*(\d+)", data))
        if cpu:
            return cpu
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        script = 'ObjC.import("Foundation"); $.NSProcessInfo.processInfo.thermalState'
        state = subprocess.check_output(["/usr/bin/osascript", "-l", "JavaScript", "-e", script],
                                        text=True, timeout=4, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return {"thermal_state": state} if state in ("0", "1", "2", "3") else None


def status(port):
    conn = http.client.HTTPConnection(HOST, port, timeout=5)
    try:
        conn.request("GET", "/status")
        with conn.getresponse() as response:
            require(response.status == 200, "status unavailable")
            return json.loads(response.read())
    finally:
        conn.close()


def idle_status(proc, args, port, total):
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        require(proc.poll() is None, f"server exited with {proc.returncode}")
        try:
            st = status(port)
        except ConnectionRefusedError:
            time.sleep(0.1)
            continue
        requests = st["requests"]
        require(requests["total"] <= total and not requests["error"] and not requests["cancelled"],
                "extra, failed or cancelled request")
        if (requests["total"] == total and not requests["active"] and not requests["pending"]
                and not any(s["active"] for s in st["slots"])):
            return st
        time.sleep(0.03)
    raise TimeoutError("server did not become idle")


def read_stream(conn, response, start, *, capture=None):
    body, reasoning, tools = [], [], []
    ttft = final = None
    try:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            event = json.loads(raw)
            require(final is None and "error" not in event and "warpgrid_loop" not in event, "invalid SSE event")
            choice, = event["choices"]
            delta = choice["delta"]
            if "reasoning" in delta and "reasoning_content" in delta:
                require(delta["reasoning"] == delta["reasoning_content"], "conflicting reasoning fields")
            content = delta.get("content") or ""
            calls = delta.get("tool_calls") or []
            if ttft is None and (content or calls):
                ttft = (time.perf_counter() - start) * 1000
            body.append(content)
            reasoning.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
            tools.extend(calls)
            if choice.get("finish_reason") is not None:
                final = event
        else:
            raise ValueError("SSE ended before DONE")
        end = time.perf_counter()
        require(final is not None, "missing SSE finish")
        reason = final["choices"][0]["finish_reason"]
        require(reason in ("stop", "length", "tool_calls"), "unexpected finish")
        usage = final["usage"]
        prompt, count = usage["prompt_tokens"], usage["completion_tokens"]
        require(prompt + count == usage["total_tokens"] and count > 0, "invalid usage")
        channels = ["".join(body), "".join(reasoning), tools]
        require(any(channels), "empty SSE reply")
        if capture is not None:
            # The long-context probe scores synthetic answers in memory. Keep
            # raw channels out of the hash-only measurement below.
            capture(channels, reason, usage)
        return dict(total_ms=(end - start)*1000, ttft_ms=ttft, finish_reason=reason,
                    prompt_tokens=prompt, completion_tokens=count, content_sha256=digest(channels),
                    cached_tokens=usage["prompt_tokens_details"]["cached_tokens"],
                    visible=bool(channels[0].strip() or tools)), end
    finally:
        response.close()
        conn.close()


def start_stream(workers, args, port, text):
    body = json.dumps(dict(model="Muse-Glimmer-1.5", temperature=0, stream=True, reasoning_effort="low",
                           max_tokens=args.tokens, messages=[dict(role="user", content=text)]))
    conn = http.client.HTTPConnection(HOST, port, timeout=args.timeout)
    start = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        require(response.status == 200 and response.getheader("Content-Type", "").startswith("text/event-stream"),
                f"unexpected stream response {response.status}")
        return workers.submit(read_stream, conn, response, start), start
    except BaseException:
        conn.close()
        raise


def batch(proc, args, port, before, text):
    jobs, starts = [], []
    with ThreadPoolExecutor(args.concurrency) as workers:
        # This endpoint emits a constant SSE id. The server assigns its numeric
        # id before sending headers, so wait for headers before opening each lane.
        for lane in range(args.concurrency):
            job, start = start_stream(workers, args, port, text)
            jobs.append(job)
            starts.append(start)
        rows, ends = zip(*(job.result() for job in jobs))
    require(min(ends) > starts[-1], "HTTP requests did not overlap")
    first = before["requests"]["total"] + 1
    after = idle_status(proc, args, port, first + len(rows) - 1)
    recent = {r["req_id"]: r for r in after["recent_requests"]}
    for lane, row in enumerate(rows):
        req = first + lane
        entry = recent[f"req-{req}"]
        require(not entry["cancelled"] and not entry["error"] and
                all(entry[k] == row[k] for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "finish_reason")),
                "SSE and status disagree")
        require(row["prompt_tokens"] + args.tokens <= args.context, "insufficient context for requested output")
        row.update(req=req, lane=lane, server_ttft_ms=entry["ttft_ms"], server_total_ms=entry["total_ms"],
                   decode_ms=entry["total_ms"] - entry["ttft_ms"], batch_ms=(max(ends) - starts[0])*1000,
                   start_offset_ms=(starts[lane] - starts[0])*1000)
    delta = {k: after["speculative"][k] - before["speculative"][k] for k in SPEC}
    return rows, delta, after


def parse_lines(lines, cfg):
    """Never persist arbitrary stderr, prompts or token IDs."""
    header, loaded, elastic = [], [], []
    ids, rounds = {}, defaultdict(list)
    for line in lines:
        if line.startswith("[warpgrid] MuseGlimmer DFlash2 loaded:"):
            loaded.append(int(re.search(r"draft_k=(\d+)", line)[1]))
            continue
        if not line.startswith(("[mg-width]", "[mg-round]", "[mg-ids]", "[mg-elastic-startup]")):
            continue
        tag, *items = line.split()
        f = dict(part.split("=", 1) for part in items)
        require(len(f) == len(items), "duplicate diagnostic key")
        if tag == "[mg-width]":
            header.append(f)
        elif tag == "[mg-elastic-startup]":
            elastic.append(int(f["configured"]))
        elif tag == "[mg-ids]":
            number = int(f["req"])
            require(number not in ids and all(re.fullmatch("[a-f0-9]{64}", f[k]) for k in ("prompt_sha256", "sha256")),
                    "invalid token digest")
            ids[number] = f
        else:
            rd = {k: int(f[k]) for k in ("slot", "i", "pos", "remaining", "planned", "actual", "verified",
                                         "rows", "accepted", "committed")}
            require(f["source"] in ("history", "ngram", "chained", "sampled", "df2", "batch")
                    and f["end"] in ("none", "eos", "length") and
                    f["limit"] in ("adaptive", "history", "budget", "context", "batch", "verify", "proposal", "none"),
                    "unknown verification path")
            if cfg["policy"] == "elastic":
                b, k = int(f["elastic_b"]), int(f["elastic_k"])
                cap = 15 if b == 1 else 3 if b == 2 else 2 if b <= 4 else 1
                require(1 <= b <= 16 and 0 < k == rd["verified"] <= rd["planned"] <= cap and
                        f["elastic_mode"] == ("solo_adaptive" if b == 1 else "batch_elastic"),
                        "invalid Elastic verification")
                rd.update(elastic_batch=b, elastic_mode=f["elastic_mode"])
            rounds[int(f["req"])].append(dict(rd, source=f["source"], limit=f["limit"], end=f["end"]))
    plain = cfg["policy"] == "plain"
    require(len(loaded) == int(not plain), "unexpected assistant startup")
    if cfg["legacy"]:
        require(not rounds, "unverified server produced verification trace")
        return (0 if plain else loaded[0]), rounds, ids
    require(len(header) == 1, "missing or duplicate mg-width")
    h = header[0]
    requested = cfg["requested_k"]
    require(h["source"] == ("plain" if plain else "df2") and
            h["requested"] == ("omitted" if requested is None else str(requested)), "wrong startup width")
    cap, selected = int(h["configured"]), int(h["selected"])
    require(elastic == ([cap] if cfg["policy"] == "elastic" else []), "wrong Elastic startup")
    if plain:
        require(cap == selected == 0, "plain configured drafts")
    else:
        require((not requested or selected == requested) and
                0 < loaded[0] == cap == min(selected, 15, int(h["block"])-1, int(h["scratch_rows"])-1)
                and (cap == selected or h["limit"] != "none"), "invalid configured width")
        if cfg["policy"] == "fixed":
            require(all(rd["limit"] != "adaptive" for group in rounds.values() for rd in group),
                    "fixed policy ran adaptive controller")
    return cap, rounds, ids


def observed(row, rounds, cap, args):
    hist = {k: Counter() for k in ("planned_widths", "draft_widths", "widths", "verify_rows", "shorten_reasons")}
    consumed = accepted = drafted = committed = 0
    tokens = args.tokens[row["lane"]] if isinstance(args.tokens, list) else args.tokens
    for i, rd in enumerate(rounds):
        remaining = rd["remaining"]
        # Gaps correspond to scalar fallback tokens, including batch fallback.
        offset = tokens - 1 - remaining
        a, n, k = rd["accepted"], rd["committed"], rd["verified"]
        require(rd["i"] == i and 0 <= rd["slot"] < args.concurrency and rd["slot"] == rounds[0]["slot"]
                and offset >= consumed and rd["pos"] == row["prompt_tokens"] + offset,
                "wrong round position, order or slot")
        require(0 <= a <= k <= rd["actual"] <= cap and 0 < rd["planned"] <= cap and k > 0
                and rd["rows"] == k + 1 <= remaining and rd["pos"] + k + 1 <= args.context,
                "invalid draft or verification width")
        require(n > 0 and (n == a+1 or (rd["end"] == "eos" and n == a)), "invalid commit")
        consumed = offset + n
        require(consumed < row["completion_tokens"], "commit beyond output")
        if rd["end"] != "none":
            require(i + 1 == len(rounds) and consumed == row["completion_tokens"] - 1 and
                    (rd["end"] == "eos" or n == remaining), "incorrect end of verification")
            require((rd["end"] == "length") == (row["finish_reason"] == "length"), "incorrect trace stop")
        if k < cap:
            require(rd["limit"] != "none", "unexplained width reduction")
            hist["shorten_reasons"][rd["limit"]] += 1
        for key, field in (("planned_widths", "planned"), ("draft_widths", "actual"),
                           ("widths", "verified"), ("verify_rows", "rows")):
            hist[key][str(rd[field])] += 1
        committed += n
        accepted += a
        drafted += k
    row.update(hist, steps=len(rounds), drafted=drafted, accepted=accepted, committed=committed,
               first_verify_rows=rounds[0]["rows"] if rounds else None)


def join(rows, delta, cfg, diagnostics, args):
    cap, by_req, ids = diagnostics
    plain = cfg["policy"] == "plain"
    if plain:
        require(all(delta[k] == 0 for k in SPEC), "plain ran speculation")
    for row in rows:
        req = row["req"]
        row.update(policy=cfg["policy"], requested_k=cfg["requested_k"], configured_k=cap,
                   prompt_sha256=None, output_sha256=None)
        if ids or (args.require_token_ids and not cfg["legacy"]):
            require(req in ids, "missing ID digest")
            item = ids[req]
            require(int(item["count"]) == row["completion_tokens"] and int(item["prompt_count"]) == row["prompt_tokens"],
                    "token digest counts disagree")
            row.update(prompt_sha256=item["prompt_sha256"], output_sha256=item["sha256"])
        if cfg["legacy"] and not plain:
            # Old /status exposes process totals, not an independent width histogram.
            row.update(widths=None, verify_rows=None, committed=None,
                       **{k: delta[k] if len(rows) == 1 else None for k in SPEC})
        else:
            observed(row, by_req.get(req, []), cap, args)
    if not cfg["legacy"]:
        require(all(sum(r[key] for r in rows) == delta[key] for key in SPEC),
                "trace and status counters disagree")


@contextmanager
def launch(args, cfg):
    check_idle()
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    binary = cfg["binary"]
    require(sha(binary) == cfg["binary_sha256"], "server binary changed")
    cmd = [binary, "--model", args.model, "--host", HOST, "--port", str(port),
           "--max-slots", str(args.concurrency), "--max-seq-len", str(args.context), "--max-chunk", str(args.chunk)]
    if cfg["policy"] != "plain":
        cmd += ["--dflash2", args.assistant]
    if cfg["requested_k"] is not None:
        cmd += ["--draft-k", str(cfg["requested_k"])]
    env = {k: v for k, v in os.environ.items() if not k.startswith("WARPGRID_")}
    env.update(cfg["env"])
    cwd = binary.parent.parent if binary.parent.name == "tools" else binary.parent
    lines = []
    with subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          text=True, errors="replace") as proc:
        reader = threading.Thread(target=lines.extend, args=(proc.stderr,))
        reader.start()
        try:
            st = idle_status(proc, args, port, 0)
            require(st["backend"] == "metal" and st["max_seq_len"] == args.context and
                    st["max_slots"] == args.concurrency and st["dflash2_enabled"] is (cfg["policy"] != "plain"),
                    "unexpected server geometry or assistant")
            yield proc, port, st, lines
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise TimeoutError("server did not drain")
            finally:
                reader.join()
    require(proc.returncode == 0, f"server exit {proc.returncode}")


def measure(args, cfg, text):
    with launch(args, cfg) as (proc, port, st, lines):
        prime = None
        if args.cache == "warm":
            prime, prime_delta, st = batch(proc, args, port, st, text)
        rows, delta, st = batch(proc, args, port, st, text)
    diagnostics = parse_lines(lines, cfg)
    expected = set(range(1, st["requests"]["total"] + 1))
    require((diagnostics[1].keys() | diagnostics[2].keys()) <= expected, "orphan diagnostic")
    if prime:
        join(prime, prime_delta, cfg, diagnostics, args)
    join(rows, delta, cfg, diagnostics, args)
    for i, r in enumerate(rows):
        r["ok"] = r["visible"]
        if prime:
            r["warm_parity"] = all(prime[i][k] == r[k] for k in
                                   ("prompt_tokens", "completion_tokens", "finish_reason", "content_sha256",
                                    "prompt_sha256", "output_sha256"))
            r["ok"] &= r["warm_parity"] and valid_warm_hit(r, cfg["env"], args.chunk)
    return rows, diagnostics[1]


def collect(args):
    configs = variants(args)
    require(args.model.is_dir(), "missing model directory")
    assistant = None
    if any(c["policy"] != "plain" for c in configs.values()):
        require(args.assistant and args.assistant.is_dir(), "missing assistant directory")
        args.assistant = args.assistant.resolve()
        assistant = fingerprint(args.assistant)
    args.model = args.model.resolve()
    model_id = fingerprint(args.model)
    if args.prompt_file:
        data = args.prompt_file.read_text(encoding="utf-8")
        require(data.strip(), "empty prompt file")
        inputs = {"file-" + digest(data)[:16]: data}
    else:
        cases = args.cases or ["short"]
        require(len(set(cases)) == len(cases), "duplicate case")
        inputs = {name: synthetic(name) for name in cases}
    inputs = {f"{k}.{args.quant_format}.{args.cache}.c{args.concurrency}.t{args.tokens}": v
              for k, v in inputs.items()}
    schedule = list(plan(list(configs), inputs, args.pairs, args.warmup))
    flags = {k: dict(binary=c["binary_sha256"], env=c["env"], context=args.context, chunk=args.chunk,
                     assistant=assistant if c["policy"] != "plain" else None,
                     temperature=0, reasoning_effort="low", host_os=platform.platform())
             for k, c in configs.items()}
    manifest = dict(variants=flags, model_id=model_id, schedule=schedule, cache=args.cache,
                    process_mode="fresh", runner_sha256=sha(Path(__file__)),
                    input_sha256={k: digest(v) for k, v in inputs.items()},
                    concurrency=args.concurrency, tokens=args.tokens, quant_format=args.quant_format)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    errors = failures = 0
    with (args.out / "trials.jsonl").open("x") as log, (args.out / "rounds.jsonl").open("x") as trace:
        for i, run in enumerate(schedule):
            name, case = run["variant"], run["case_id"]
            if i and args.delay:
                time.sleep(args.delay)
            print(f"[{i+1}/{len(schedule)}] {run['phase']} {run['pair_id']} {case} {name}", flush=True)
            try:
                therm = thermal()
                rows, rounds = measure(args, configs[name], inputs[case])
                for row in rows:
                    row.update(run, max_tokens=args.tokens, model_id=model_id, quant_format=args.quant_format,
                               cache=args.cache, thermal=therm, concurrency=args.concurrency, temperature=0,
                               flags=dict(flags[name], id_probe=row["output_sha256"] is not None))
                    validate(row)
                for req, events in rounds.items():
                    for event in events:
                        print(json.dumps(dict(run_id=i, req=req, **event)), file=trace)
                for row in rows:
                    failures += int(not row["ok"])
                    print(json.dumps(dict(row, run_id=i)), file=log)
                    print(" ", row["lane"], "tokens", row["completion_tokens"], "K", row["configured_k"],
                          "rows", row["verify_rows"], "ok", row["ok"], flush=True)
                log.flush()
                trace.flush()
            except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError,
                    http.client.HTTPException, subprocess.SubprocessError) as exc:
                errors += 1
                # Avoid copying arbitrary server payloads or exception bodies into logs.
                detail = str(exc) if type(exc) in (ValueError, TimeoutError) else type(exc).__name__
                with (args.out / "errors.jsonl").open("a") as failed:
                    print(json.dumps(dict(run, run_id=i, error=detail)), file=failed)
                print("  error", detail, flush=True)
    return 2 if errors else int(bool(failures))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("binary", "model", "out", "assistant"):
        parser.add_argument("--" + key, type=Path, required=key != "assistant")
    parser.add_argument("--variants", nargs="+", required=True, metavar="NAME:K[:POLICY]")
    parser.add_argument("--binary-for", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--env", action="append", default=[], metavar="NAME:KEY=VALUE")
    parser.add_argument("--require-token-ids", action="store_true", help="check probes on all non-legacy variants")
    parser.add_argument("--quant-format", type=str.lower, choices=("int4", "nvfp4"), default="int4")
    parser.add_argument("--concurrency", choices=(1, 2, 4), type=int, default=1)
    parser.add_argument("--cache", choices=("cold", "warm"), default="cold")
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument("--cases", nargs="+", choices=("short", "ja", "story", *LINES))
    prompt.add_argument("--prompt-file", type=Path)
    for key, default in (("tokens", 128), ("warmup", 0), ("pairs", 1), ("context", 65536),
                         ("chunk", 2048), ("timeout", 240)):
        parser.add_argument("--" + key, type=int, default=default, help=f"default {default}")
    parser.add_argument("--delay", type=float, default=0, help="seconds between processes")
    args = parser.parse_args(argv)
    if not (args.warmup >= 0 and 0 <= args.delay < float("inf") and 0 < args.tokens < args.context
            and min(args.chunk, args.pairs, args.timeout) > 0):
        parser.error("invalid counts")
    try:
        with exclusive():
            check_idle()
            return collect(args)
    except BlockingIOError:
        parser.error("another Wave 17 driver is active")
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
