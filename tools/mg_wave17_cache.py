"""Loopback partial-prefix oracle for the Muse Glimmer Metal server (Wave 17.2).

Build tools/mg_server_probe for cache, ID and logits diagnostics. Use --smoke
with an uninstrumented baseline, --plan to validate geometry without a GPU.
Each case starts with an empty server. Cold comparison uses a fresh process
for each selected follow-up. --split-cold adds a fresh full-prompt trial
cut at the observed warm hit. --numeric-logits compares temporary FP32
vectors and keeps only summary metrics. No prompts, text or raw logs are saved.
"""
import argparse
from array import array
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import heapq
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import queue
import re
import socket
import stat
import struct
import subprocess
import tempfile
import threading
import time


HOST = "127.0.0.1"
SLACK = 8192
CASES = ("repeat", "rewind1", "delete1", "delete8191", "delete8192", "delete8193",
         "end-edit", "return", "middle", "strip-thought", "wrap-before", "wrap-after",
         "switch", "hwm")
# The helper uses exactly the server's tokenizer and chat template. Its only
# inputs are the public model tokenizer and synthetic requests on stdin.
ENCODER = r"""
#include <iostream>
#include "tokenizer.hpp"
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    ink::Tokenizer tok;
    tok.load(argv[1]);
    tok.set_chat_template(ink::Tokenizer::ChatTemplate::MuseGlimmer);
    std::string line;
    while (std::getline(std::cin, line)) {
        for (auto id : tok.encode_chat(json::parse(line))) std::cout << id << ' ';
        std::cout << std::endl;
    }
}
"""


@contextmanager
def tokenizer(args):
    with tempfile.TemporaryDirectory() as tmp:
        helper = Path(tmp) / "encode"
        subprocess.run([args.cxx, "-std=c++20", "-O1", "-I", str(args.source_root / "src"),
                        "-x", "c++", "-", "-o", str(helper)], input=ENCODER, text=True,
                       cwd=tmp, check=True)
        proc = subprocess.Popen([str(helper), str(args.model / "tokenizer.json")],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                text=True, stderr=subprocess.DEVNULL)

        def encode(body):
            proc.stdin.write(json.dumps(body) + "\n")
            proc.stdin.flush()
            ids = tuple(map(int, proc.stdout.readline().split()))
            if not ids:
                raise RuntimeError("temporary tokenizer failed")
            return ids
        try:
            yield encode
        finally:
            proc.stdin.close()
            proc.stdout.close()
            proc.wait()


def common(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                min(len(left), len(right)))


@dataclass
class Turn:
    body: dict
    ids: tuple

    @property
    def digest(self):
        return hashlib.sha256(struct.pack(f"<{len(self.ids)}i", *self.ids)).hexdigest()


def user(text):
    return dict(role="user", content=text)


def plan(name, encode, ring, tokens, *, repeat_length=None, repeat_count=1):
    """Keep the single-output-token seed's physical and logical ends equal."""
    def turn(messages, limit=1):
        body = dict(model="Muse-Glimmer-1.5", messages=messages, temperature=0,
                    max_tokens=limit, stream=False, reasoning_effort="low")
        return Turn(body, encode(body))

    size = {"wrap-before": ring - 1, "wrap-after": ring + 1}.get(name, ring + 2048)
    if name == "repeat" and repeat_length is not None:
        size = repeat_length
    header = ("Return only the value of answer from this C++ code. Ignore the comment.\n"
              "const int answer = 37;\n//")
    if name == "hwm":
        header = ("List integers 1 through 100, separated by commas. Ignore this comment.\n//")
    start = len(turn([user(header)]).ids)
    # Every space-prefixed word below should encode as one token. Check the
    # complete result after templating, including EOT, START, assistant.
    words = " blue green red white black gold light dark sky night day water earth stone tree".split()
    pads = [" " + words[(i * 7 + i // 29) % len(words)] for i in range(size - start)]
    base = [user(header + "".join(pads))]
    seed = turn(base, 64 if name == "hwm" else 1)
    if len(seed.ids) != size:
        raise ValueError(f"{name} cannot realize exact seed length with this tokenizer")
    trailer = size - common(seed.ids, turn([user(header)]).ids) - len(pads)

    def cut(distance, limit=tokens):
        drop = distance - trailer
        if not 0 < drop < len(pads):
            raise ValueError("invalid deletion distance")
        target = turn([user(header + "".join(pads[:-drop]))], limit)
        if size - len(target.ids) != drop or size - common(seed.ids, target.ids) != distance:
            raise ValueError("deletion missed the requested physical rewind")
        return target

    def edited(index, limit=tokens):
        changed = pads.copy()
        changed[index] = " purple"
        return turn([user(header + "".join(changed))], limit)

    if name == "repeat":
        return [seed] + [turn(base, tokens)] * repeat_count
    if name == "rewind1":
        # Another user turn replaces just the final 'assistant' header token.
        target = turn(base + [user("Return only that integer.")], tokens)
        if size - common(seed.ids, target.ids) != 1:
            raise ValueError("one-row header rewind could not be realized")
        return [seed, target]
    if name.startswith("delete"):
        # One literal word costs an extra three rows of chat trailer. Larger
        # distances are physical rewinds, so remove three fewer content words.
        return [seed, cut(1 + trailer if name == "delete1" else int(name[6:]))]
    if name == "return":
        return [seed, edited(-2, 1), turn(base, tokens)]
    if name == "switch":
        other = turn([user("Different task.\n" + "".join(pads))])
        return [seed, other, edited(-2)]
    if name == "hwm":
        # Shorten once after several verify rounds, then try to recover rows
        # beyond the *old* high water even though the new turn is shorter.
        return [seed, cut(2048, 1), cut(SLACK + 1)]
    if name == "strip-thought":
        answer = dict(role="assistant", content="37")
        last = user("Repeat the integer.")
        history = dict(answer, reasoning_content="The assignment sets answer to thirty-seven.")
        return [turn(base + [history, last]), turn(base + [answer, last], tokens)]
    if name in ("wrap-before", "wrap-after", "end-edit", "middle"):
        return [seed, edited(len(pads) // 2 if name == "middle" else -2)]
    raise ValueError("unknown case")


# Parse an allowlist only. Drop server startup text, model paths and all other
# diagnostics without ever persisting a subprocess transcript.
PROBES = {"cache": "req slot committed hwm lcp hit ds_start ds_end source reason",
          "prefill": "req slot pos rows prompt hit cut checkpoint encoder",
          "ids": "req prompt_count prompt_sha256 count sha256",
          "logits": "req count sha256 finite argmax"}


def read_event(line):
    match = re.match(r"\[mg-(cache|ids|logits|prefill)\] (.+)", line)
    if not match:
        m = re.match(r"\[warpgrid\] req slot=(\d+) prompt=(\d+) cached=(\d+) gen=(\d+) ", line)
        return ("request", tuple(map(int, m.groups()))) if m else None
    kind, pairs = match.groups()
    data = {}
    for field in pairs.split():
        key, _, value = field.partition("=")
        if key.endswith("sha256"):
            valid = re.fullmatch("[a-f0-9]{64}", value)
        elif key == "source":
            valid = value in ("inplace", "none", "snapshot")
        elif key == "reason":
            valid = value in ("ok", "cold", "swa", "df2", "no_match", "partition")
        else:
            valid = re.fullmatch(r"-?\d+", value)
            if valid:
                value = int(value)
        if key in data or not valid:
            raise ValueError("invalid probe field")
        data[key] = value
    if set(data) != set(PROBES[kind].split()):
        raise ValueError("incomplete or unexpected probe fields")
    return kind, data


def collect(pipe, events):
    for raw in pipe:
        try:
            event = read_event(raw.decode("utf-8", "replace"))
            if event:
                events.put(event)
        except ValueError:
            events.put(("invalid", None))


def diagnostics(events, number, smoke):
    seen, parts = {}, []
    while len(seen) < (1 if smoke else 4):
        try:
            name, data = events.get(timeout=10)
        except queue.Empty:
            raise RuntimeError("missing server diagnostics, use the probe or --smoke") from None
        if name == "invalid" or name in seen or (name != "request" and
                                                 (smoke or data["req"] != number)):
            raise ValueError("unexpected or duplicate server diagnostics")
        if name == "prefill":
            parts.append(data)
        else:
            seen[name] = data
    seen["prefill"] = parts
    return seen


def http(port, timeout, body=None):
    conn = HTTPConnection(HOST, port, timeout=timeout)
    try:
        if body is None:
            conn.request("GET", "/status")
        else:
            conn.request("POST", "/v1/chat/completions", json.dumps(body),
                         {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"loopback HTTP {response.status}")
        return json.load(response)
    finally:
        conn.close()


@contextmanager
def private_logits(enabled):
    if not enabled:
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="mg-logits-") as tmp:
        fd = os.open(tmp, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
        try:
            yield fd
        finally:
            os.close(fd)


@contextmanager
def server(args, slots):
    with private_logits(getattr(args, "numeric_logits", False)) as fd:
        with launch(args, slots, fd) as session:
            yield session[0], session[1], fd


@contextmanager
def launch(args, slots, fd, *, snapshots=None):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    cmd = [str(args.binary), "--model", str(args.model), "--max-slots", str(slots),
           "--max-seq-len", str(args.max_seq_len), "--max-chunk", str(args.max_chunk),
           "--host", HOST, "--port", str(port)]
    if args.dflash2:
        cmd.extend(["--dflash2", str(args.dflash2), "--draft-k", str(args.draft_k)])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("WARPGRID_", "OTEL_"))}
    env.update(WARPGRID_MG_PREFIX_SNAPS="off", WARPGRID_MG_OPT_PROFILE="m3_ultra")
    if not args.smoke:
        env["WARPGRID_MG_INPLACE_REUSE"] = getattr(args, "inplace_reuse", "lcp")
    if args.split_cold or args.numeric_logits or getattr(args, "inplace_reuse", "") in ("tiled", "exact", "exact+tiled"):
        env["WARPGRID_MG_PROBE_PREFILL_TRACE"] = "1"
    if getattr(args, "probe_cut", 0):
        env["WARPGRID_MG_PROBE_PREFILL_CUT"] = str(args.probe_cut)
    if fd is not None:
        env["WARPGRID_MG_PROBE_LOGITS_FD"] = str(fd)
    if snapshots is not None:
        snapshots.configure(env)
    proc = subprocess.Popen(cmd, env=env, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            pass_fds=() if fd is None else (fd,),
                            stdin=subprocess.DEVNULL, cwd=args.source_root)
    events = queue.Queue()
    pipe = snapshots.capture(proc.stderr) if snapshots is not None else proc.stderr
    reader = threading.Thread(target=collect, args=(pipe, events), daemon=True)
    reader.start()
    try:
        until = time.monotonic() + args.timeout
        while time.monotonic() < until:
            if proc.poll() is not None:
                raise RuntimeError(f"server failed at startup with status {proc.returncode}")
            try:
                state = http(port, args.timeout)
                break
            except ConnectionRefusedError:
                time.sleep(0.1)
        else:
            raise TimeoutError("server startup timeout")
        if (state["max_slots"] != slots or state["max_seq_len"] != args.max_seq_len or
                state["requests"]["total"] or state["dflash2_enabled"] != bool(args.dflash2)):
            raise ValueError("unexpected server configuration or nonempty server")
        yield port, events
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        finally:
            reader.join()
            proc.stderr.close()
    if proc.returncode or not events.empty():
        raise RuntimeError(f"abnormal exit ({proc.returncode}) or unused diagnostics")


def request(session, args, turn, number, steps, *, snapshot_parts=None, transport=None, spec_counts=None):
    port, events = session[:2]
    reply = (transport or http)(port, args.timeout, turn.body)
    diags = diagnostics(events, number, args.smoke)
    state = http(port, args.timeout)
    status = state["recent_requests"][0]
    usage = reply["usage"]
    n, generated = usage["prompt_tokens"], usage["completion_tokens"]
    hit = usage["prompt_tokens_details"]["cached_tokens"]
    slot, sn, sh, sg = diags["request"]
    choice = reply["choices"][0]
    finish = choice["finish_reason"]
    ttft = status["ttft_ms"]
    rounds = state["speculative"]["steps"] - steps
    if spec_counts is not None:
        spec_counts.update(state["speculative"])
    exact = getattr(args, "inplace_reuse", "") in ("exact", "exact+tiled")
    if (state["requests"]["total"] != number or status["req_id"] != f"req-{number}" or
            status["cancelled"] or status["error"] or status["finish_reason"] != finish or
            finish not in ("length", "stop") or not math.isfinite(ttft) or ttft < 0 or rounds < 0 or
            any(type(x) is not int for x in (n, hit, generated)) or n != len(turn.ids) or
            not 0 <= hit <= (n if exact else n - 1) or not 1 <= generated <= turn.body["max_tokens"] or
            (n, hit, generated) != (sn, sh, sg) or (n, hit, generated) !=
            (status["prompt_tokens"], status["cached_tokens"], status["completion_tokens"])):
        raise ValueError("inconsistent HTTP usage, token counts, status or request summary")
    row = dict(req=number, slot=slot, prompt_count=n, prompt_sha256=turn.digest,
               generated=generated, cached=hit, recomputed=n-hit, finish=finish,
               ttft_ms=ttft, total_ms=status["total_ms"], spec_steps=rounds)
    for field in ("content", "reasoning_content"):
        text = choice["message"].get(field) or ""
        row[field + "_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    if not args.smoke:
        ids, cache, logits = (diags[k] for k in ("ids", "cache", "logits"))
        if (ids["count"] != generated or ids["prompt_count"] != n or
                ids["prompt_sha256"] != turn.digest or cache["slot"] != slot or cache["hit"] != hit):
            raise ValueError("probe disagrees with tokenizer or request")
        if logits["finite"] != 1 or not 0 <= logits["argmax"] < logits["count"]:
            raise ValueError("nonfinite logits or invalid argmax")
        row.update(cache=cache, logits=logits, ids_sha256=ids["sha256"])
        tiled = getattr(args, "inplace_reuse", "") in ("tiled", "exact+tiled")
        if snapshot_parts is not None:
            snapshot_parts.extend(diags["prefill"])
        elif exact or tiled or getattr(args, "split_cold", False) or getattr(args, "numeric_logits", False):
            verify_prefill(row, diags["prefill"], args.max_chunk, getattr(args, "probe_cut", 0), tiled, exact)
        elif diags["prefill"]:
            raise ValueError("unexpected prefill trace")
    return row



def first_append_hit(previous, current, alignment):
    """Enumerate complete 32-query groups, optionally requiring full adaptive panels."""
    if (alignment not in (32, 128) or not 385 <= previous < current < 2048 or
            not 33 <= current - previous <= 128):
        return None
    return max(end for end in range(32, previous + 1, 32) if alignment == 32 or end % 128 == 0)


def direct_append_plan(previous, current, allow32, allow64):
    """Enumerate the last safe original panel independently of the C++ planner."""
    if previous <= 2048 or current - previous < 8:
        return None
    base = (previous - 1) // 2048 * 2048
    old, end = previous - base, current - base
    if allow32 and 129 <= old < end <= 256:
        for pos in reversed(range(base + 32, previous + 1, 32)):
            if 65 <= current - pos <= 128:
                return pos, 32, 4
    if allow64 and 257 <= old < end <= 384:
        pos = max(range(base + 64, previous + 1, 64))
        if 33 <= current - pos <= 128:
            return pos, 64, 1
    return None


def branch_tile_hit(previous, current, matched):
    """Enumerate retained complete panels in two shorter-than-chunk final calls."""
    base = (previous-1) // 2048 * 2048
    if not (base >= 2048 and base+513 <= current < previous < base+2048 and base < matched < current):
        return None
    return max((pos for pos in range(base+128, matched+1, 128) if 17 <= current-pos <= 384), default=None)


def fine_edit_hit(previous, current, lcp):
    """Select one SG8 64-row panel on an actual late same-length change."""
    changed = current - lcp
    if previous != current or current < 4096 or current % 2048 or not 1 <= changed <= 64:
        return None
    return current - next(m for m in (40, 48, 56, 64) if m >= changed)


def fine_append_hit(previous, current):
    if previous <= 2048 or current - previous < 8:
        return None
    start = (previous - 1) // 2048 * 2048
    if previous - start < 385 or current >= start + 2048:
        return None
    pos = next(i for i in range(previous, previous-8, -1) if i % 8 == 0)
    return pos if 33 <= current - pos <= 128 else None


@dataclass(frozen=True)
class Geometry:
    window: int
    ring: int
    df2_window: int = 0
    df2_ring: int = 0
    aligned_chunk: int = 0
    tiled: bool = False
    exact: bool = False
    short_tiles: bool = False
    append_tiles: bool = False
    partial_tiles: bool = False
    nvfp4_tiles: bool = False
    fine_append: bool = False
    direct32_append: bool = False
    direct64_append: bool = False
    first_append: int = 0
    fine_edit: bool = False
    branch_tiles: bool = False

    def tile_floor(self, rows):
        if self.nvfp4_tiles:
            # Never retain an interior tile of a partial final call.
            return 512 if rows == 2048 else rows
        if self.short_tiles and self.partial_tiles and 513 <= rows < 2048:
            return 17  # Smaller M can enter a verification-specific projection.
        return 128 if self.short_tiles and rows == 2048 else 385

    def branch_hit(self, previous, current, matched):
        if (not (self.branch_tiles and self.exact and self.tiled and self.short_tiles and
                 self.partial_tiles and self.append_tiles) or self.nvfp4_tiles or self.fine_edit or
                self.fine_append or self.first_append or self.direct32_append or self.direct64_append or
                (self.aligned_chunk, self.window, self.df2_window, self.ring, self.df2_ring)
                != (2048, 2048, 2048, 10240, 10240)):
            return None
        return branch_tile_hit(previous, current, matched)

    def edit_hit(self, previous, current, lcp):
        if (not (self.fine_edit and self.exact and self.tiled and self.short_tiles and
                 self.partial_tiles and self.append_tiles) or self.nvfp4_tiles or
                (self.aligned_chunk, self.window, self.df2_window) != (2048, 2048, 2048)):
            return None
        return fine_edit_hit(previous, current, lcp)

    def append_hit(self, previous, current):
        """Find the latest safe boundary without using the generated continuation."""
        if not 0 < previous < current or self.aligned_chunk <= 0:
            raise ValueError("expected an extension of a nonempty prompt")
        start = (previous-1) // self.aligned_chunk * self.aligned_chunk
        if not self.append_tiles:
            return start
        if (not self.tiled or self.aligned_chunk != 2048 or self.window != 2048 or
                self.df2_window not in (0, 2048)):
            raise ValueError("wrong append route")
        if previous == start+2048:
            return previous
        if self.first_append and self.partial_tiles and self.short_tiles and not self.nvfp4_tiles:
            first = first_append_hit(previous, current, self.first_append)
            if first is not None:
                return first
        if (self.direct32_append or self.direct64_append) and self.partial_tiles and self.short_tiles and not self.nvfp4_tiles:
            direct = direct_append_plan(previous, current, self.direct32_append, self.direct64_append)
            if direct is not None:
                return direct[0]
        if self.fine_append and self.partial_tiles and self.short_tiles and not self.nvfp4_tiles:
            fine = fine_append_hit(previous, current)
            if fine is not None:
                return fine
        if not start or previous-start < 512:
            return start
        end = min(current, start+2048)
        return max(p for p in range(start, previous+1, 128) if end-p >= self.tile_floor(end-start))


def verify_tile(geo, slots, previous, current, candidate, hit):
    """Check an interior hit against both original, unsplit call partitions."""
    if (not geo.tiled or slots != 1 or geo.aligned_chunk != 2048 or geo.window != 2048 or
            geo.df2_window not in (0, 2048)):
        raise ValueError("reuse includes an incomplete prefill chunk")
    if hit and hit == geo.branch_hit(previous, current, candidate):
        return
    start = min(previous - 1, candidate) // 2048 * 2048
    stop = min(current, start + 2048)
    old_stop = min(previous, start + 2048)
    floor = geo.tile_floor(stop - start)
    if (stop != old_stop or (current == stop) != (previous == old_stop) or stop < 2048 or
            hit <= start or hit % 128 or stop - hit < floor or hit + 128 <= min(candidate, stop - floor)):
        raise ValueError("reuse crosses an incompatible prefill tile")


def verify(row, turn, previous, geo, *, allow_reply_prefix=False):
    """Validate the selected slot, independently of the server's rejection reason."""
    n = len(turn.ids)
    hit = row["cached"]
    old, prior = previous or (None, {})
    plen = len(old.ids) if old else 0
    raw = common(old.ids, turn.ids) if old else 0
    replay = geo.exact and old is not None and raw == n == plen and hit == n
    candidate = n if replay else min(raw, n - 1)
    appending = allow_reply_prefix and geo.append_tiles and old is not None and raw == plen < n
    extends = old is not None and raw == plen < n and prior["generated"] > 1
    if extends and not (allow_reply_prefix and geo.aligned_chunk and "cache" in row and
                        (hit < plen or (appending and hit == plen))):
        raise ValueError("cannot infer generated continuation LCP from a hash")
    row.update(lcp=raw, candidate=candidate, prompt_length_delta=n-plen,
               prompt_rewind=plen-candidate if old else None)
    if not 0 <= hit <= candidate:
        raise ValueError("reuse exceeds tokenized LCP or skips final logits")
    if replay:
        if ("cache" not in row or row.get("prefill_rows") != [] or
                not prior.get("logits", {}).get("sha256") or
                prior["logits"]["sha256"] != row.get("logits", {}).get("sha256")):
            raise ValueError("a full hit needs a zero-row replay of the same prompt logits")
    elif geo.edit_hit(plen, n, raw) == hit:
        if (row.get("slots", 1) != 1 or row.get("slot") != 0 or row.get("prefill_rows") != [n-hit] or
                row.get("cache", {}).get("ds_end", -1) < n):
            raise ValueError("incompatible fine edit or missing committed prompt")
    elif appending:
        base = (plen-1) // 2048 * 2048
        if ("cache" not in row or row.get("slots", 1) != 1 or
                hit not in (0, base, geo.append_hit(plen, n))):
            raise ValueError("uncertified append boundary or generated reuse")
    elif geo.aligned_chunk and hit:
        if hit >= plen:
            raise ValueError("reuse includes an incomplete or generated prefill chunk")
        if hit % geo.aligned_chunk:
            verify_tile(geo, row.get("slots", 1), plen, n, candidate, hit)
            if hit == geo.branch_hit(plen, n, candidate):
                if (row["slot"] != 0 or row.get("prefill_rows") != [n-hit] or row.get("prefill_cut") != 0 or
                        row.get("cache", {}).get("ds_end", -1) < plen):
                    raise ValueError("incompatible branch or missing prior DF2 prompt")
    if geo.tiled:
        row["tile_rows_reused"] = 0 if replay else hit % geo.aligned_chunk
    if "cache" not in row:
        # B has strict whole-slot matching only. Its verifier HWM and DF2
        # interval are not observable from /status, never certify a rewind.
        if hit and (hit != plen or prior["generated"] != 1):
            raise ValueError("uncertified partial hit on the uninstrumented baseline")
        row.update(source="unprobed", reason="unprobed", physical_rewind=None)
        return
    c = row["cache"]
    end, hwm = c["committed"], c["hwm"]
    # A chat template can reproduce a few tokens of the previous assistant
    # header. Its generated IDs are hashed, so certify only the prompt prefix.
    # Reuse must stop before the first generated ID, even on an exact append.
    lcp_valid = raw <= c["lcp"] <= min(end, n) if extends else c["lcp"] == raw
    if (not lcp_valid or c["hit"] != hit or c["slot"] != row["slot"] or
            c["source"] != ("inplace" if hit else "none") or (c["reason"] == "ok") != bool(hit)):
        raise ValueError("inconsistent cache diagnostic for selected slot")
    old_hwm = prior["cache"]["hwm"] if prior.get("cached") else 0
    # The last output need not have been used as an input. A verifier may
    # have written extra rejected rows, but a one-token seed cannot do so.
    minimum_end = plen + prior["generated"] - 1 if old else 0
    if (not minimum_end <= end <= minimum_end + int(bool(old and prior["spec_steps"])) or
            hwm < max(end, old_hwm) or
            (not prior.get("spec_steps") and hwm != max(end, old_hwm))):
        raise ValueError("impossible committed end or lost verification high water")
    row.update(source=c["source"], reason=c["reason"],
               selected_rewind=hwm-hit if hit else None,
               physical_rewind=hwm-candidate if old else None,
               committed_rewind=end-candidate if old else None,
               retained_from=max(0, hwm-geo.ring))
    if not hit:
        return  # conservative recomputation is always allowed
    if (hit > end or hwm-hit > geo.ring-geo.window or
            max(0, hit-geo.window) < max(0, hwm-geo.ring)):
        raise ValueError("reuse exceeds target SWA retention")
    if geo.df2_window and n-hit < geo.df2_window:
        # A whole new DF2 window can be re-primed from new taps. A shorter
        # suffix requires the previous contiguous interval, even after wrap.
        start, written = c["ds_start"], c["ds_end"]
        need = max(0, hit-geo.df2_window)
        inherited = prior["cache"]["ds_start"] if prior["cached"] else 0
        if not (max(0, inherited, written-geo.df2_ring) <= start <= need and
                hit <= written <= end):
            raise ValueError("reuse exceeds DF2 retention")


def verify_prefill(row, parts, chunk, cut, tiled=False, exact=False):
    """Certify the actual forward-call partition, including both sides of any cut."""
    n, pos = row["prompt_count"], row["cached"]
    if chunk < 1 or (cut and (pos or not 0 < cut < n)):
        raise ValueError("invalid cold cut or prefill size")
    if exact and pos == n:
        expected = dict(req=row["req"], slot=row["slot"], pos=n, rows=0,
                        prompt=n, hit=n, cut=0, checkpoint=0, encoder=0)
        if list(parts) != [expected]:
            raise ValueError("missing or ambiguous zero-row replay")
        row.update(prefill_cut=0, prefill_rows=[])
        return
    sizes = []
    for part in parts:
        limit = cut if pos < cut else n
        size = min(chunk - pos % chunk if tiled else chunk, limit - pos)
        if size <= 0 or part != dict(req=row["req"], slot=row["slot"], pos=pos, rows=size,
                                    prompt=n, hit=row["cached"], cut=cut, checkpoint=0, encoder=0):
            raise ValueError("unexpected prefill partition or checkpoint")
        sizes.append(size)
        pos += size
    if pos != n or not sizes:
        raise ValueError("missing or incomplete prefill trace")
    row.update(prefill_cut=cut, prefill_rows=sizes)


def read_logits(session, row):
    """Take ownership by unlinking the temporary file before reading the vector."""
    directory = session[2]
    name = f"{row['req']}.f32"
    entry = row["logits"]
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory), "rb") as src:
        os.unlink(name, dir_fd=directory)
        info = os.fstat(src.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077 or
                info.st_nlink or entry["count"] < 2 or info.st_size != 4 * entry["count"]):
            raise ValueError("unsafe or incomplete private logits file")
        raw = src.read()
    if len(raw) != info.st_size or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError("logits digest mismatch")
    values = array("f", raw)
    if not all(map(math.isfinite, values)) or values.index(max(values)) != entry["argmax"]:
        raise ValueError("nonfinite or unexpected first logits")
    best, second = heapq.nlargest(2, values)
    entry["top1_top2_gap"] = best - second
    return values


def errors(candidate, reference):
    if len(candidate) != len(reference) or not reference:
        raise ValueError("different logits geometry")
    denom = math.fsum(b*b for b in reference)
    diff = math.fsum((a-b)**2 for a, b in zip(candidate, reference))
    return dict(max_abs=max(abs(a-b) for a, b in zip(candidate, reference)),
                relative_l2=math.sqrt(diff / denom) if denom else None)


def compare(warm, cold, warm_values=None, cold_values=None):
    if cold["cached"]:
        raise ValueError("contaminated or different cold input")
    return compare_outputs(warm, cold, warm_values, cold_values)


def compare_outputs(warm, cold, warm_values=None, cold_values=None):
    if any(warm[k] != cold[k] for k in ("prompt_sha256", "prompt_count")):
        raise ValueError("contaminated or different cold input")
    same = all(warm[k] == cold[k] for k in ("generated", "finish", "content_sha256", "reasoning_content_sha256"))
    result = dict(response_match=same, ids_match=None, logits_match=None, argmax_match=None)
    if "ids_sha256" in warm:
        result.update(ids_match=warm["ids_sha256"] == cold["ids_sha256"],
                      logits_match=warm["logits"]["sha256"] == cold["logits"]["sha256"],
                      argmax_match=warm["logits"]["argmax"] == cold["logits"]["argmax"])
    if warm_values is not None or cold_values is not None:
        if warm_values is None or cold_values is None:
            raise ValueError("missing logits vector")
        result.update(errors(warm_values, cold_values))
    return result


def split_comparison(warm, cold, split, warm_values=None, cold_values=None, split_values=None):
    cut = warm["cached"]
    if not cut or split["prefill_cut"] != cut or cold["prefill_cut"] or warm["prefill_cut"]:
        raise ValueError("split must be at the observed warm cache hit")
    suffix = warm["prefill_rows"]
    if (not suffix or split["prefill_rows"][-len(suffix):] != suffix or
            sum(split["prefill_rows"][:-len(suffix)]) != cut):
        raise ValueError("split does not reproduce the warm suffix partition")
    return dict(suffix_verified=True, same_partition_as_cold=cold["prefill_rows"] == split["prefill_rows"],
                warm_vs_split=compare(warm, split, warm_values, split_values),
                split_vs_cold=compare(split, cold, split_values, cold_values))


def run_case(args, name, turns, geo, emit):
    slots = 2 if name == "switch" else 1
    history = {}
    rows = []
    numeric = getattr(args, "numeric_logits", False)
    vectors = {}

    def failed(result):
        return (not result["response_match"] or result["ids_match"] is False or
                (args.strict_logits and result["logits_match"] is False))

    def fresh(turn, cut=0):
        opts = argparse.Namespace(**vars(args), probe_cut=cut)
        with server(opts, slots) as session:
            row = request(session, opts, turn, 1, 0)
            verify(row, turn, None, geo)
            values = read_logits(session, row) if numeric else None
        return row, values

    steps = 0
    with server(args, slots) as session:
        for number, turn in enumerate(turns, 1):
            row = request(session, args, turn, number, steps)
            if numeric:
                vectors[number] = read_logits(session, row)
            steps += row["spec_steps"]
            row.update(case=name, stage="warm" if rows else "seed", slots=slots)
            try:
                if not 0 <= row["slot"] < slots:
                    raise ValueError("invalid slot")
                verify(row, turn, history.get(row["slot"]), geo)
                if geo.exact and name == "repeat" and number > 1 and row["cached"] != len(turn.ids):
                    raise ValueError("repeat did not exercise a full greedy replay")
                if name == "hwm" and number == 1 and args.dflash2 and row["spec_steps"] < 2:
                    raise ValueError("hwm seed failed to exercise multiple DF2 rounds")
                if name == "switch" and number == 2 and row["slot"] == rows[0]["slot"]:
                    raise ValueError("second slot was not exercised")
            except ValueError as exc:
                emit(dict(row, failure=str(exc)))
                raise
            history[row["slot"]] = turn, row
            rows.append(row)
            emit(row)
    failures = 0
    if name in args.cold_cases:
        for number, (turn, warm) in enumerate(zip(turns[1:], rows[1:]), 2):
            cold, cold_values = fresh(turn)
            result = compare(warm, cold, vectors.get(number), cold_values)
            split_enabled = getattr(args, "split_cold", False)
            if split_enabled and not warm["cached"]:
                result["split_skipped"] = "no_cache_hit"
            emit(dict(cold, case=name, stage="cold", slots=slots, warm_req=number,
                      warm_ttft_ms=warm["ttft_ms"], **result))
            failures += int(failed(result))
            if split_enabled:
                cut = warm["cached"]
                if args.prefill_cut is not None and args.prefill_cut != cut:
                    raise ValueError("--prefill-cut disagrees with observed warm hit")
                if not cut:
                    continue
                split, split_values = fresh(turn, cut)
                paired = split_comparison(warm, cold, split, vectors.get(number), cold_values, split_values)
                emit(dict(split, case=name, stage="split", slots=slots, warm_req=number,
                          warm_ttft_ms=warm["ttft_ms"], cold_ttft_ms=cold["ttft_ms"], **paired))
                failures += int(failed(paired["warm_vs_split"]) or failed(paired["split_vs_cold"]))
    return failures



def selection(value, choices):
    if value == "all":
        return tuple(choices)
    names = tuple(value.split(","))
    if not set(names) <= set(choices) or len(names) != len(set(names)):
        raise ValueError("unknown, duplicate or unselected case")
    return names


def options(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--binary", type=Path, help="tools/mg_server_probe, or warpgrid with --smoke")
    p.add_argument("--dflash2", type=Path, help="assistant model directory, omit for plain")
    p.add_argument("--draft-k", type=int, default=15)
    p.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--cxx", default="c++")
    p.add_argument("--max-seq-len", type=int, default=65536)
    p.add_argument("--max-chunk", type=int, default=2048)
    p.add_argument("--inplace-reuse", choices=("lcp", "aligned", "tiled", "exact", "exact+tiled"),
                   help="reuse complete chunks by default, or select compatible tiles, exact replay, or diagnostic lcp")
    p.add_argument("--repeat-length", type=int, help="tokenized input length for the repeat case")
    p.add_argument("--repeat-count", type=int, default=1, help="follow-up requests in the repeat case")
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--out", type=Path, help="fresh hash-only JSONL file")
    p.add_argument("--plan", action="store_true", help="CPU tokenizer checks only")
    p.add_argument("--smoke", action="store_true", help="baseline B without probes, no rewind certification")
    p.add_argument("--strict-logits", action="store_true", help="also fail on first-logits hash changes")
    p.add_argument("--split-cold", action="store_true", help="replay full cold prompt with a cut at the warm hit")
    p.add_argument("--prefill-cut", type=int, help="require this observed cache hit and enable --split-cold")
    p.add_argument("--numeric-logits", action="store_true", help="compare temporary first logits and retain only metrics")
    p.add_argument("--cases", default="all", help="all or comma-separated from " + ", ".join(CASES))
    p.add_argument("--cold-cases", help="all, none or comma-separated subset (default all, none with --smoke)")
    args = p.parse_args(argv)
    if args.inplace_reuse is None:
        args.inplace_reuse = "lcp" if args.smoke else "aligned"
    try:
        args.cases = selection(args.cases, CASES)
        cold = args.cold_cases or ("none" if args.smoke else "all")
        args.cold_cases = () if cold == "none" else selection(cold, args.cases)
    except ValueError as exc:
        p.error(str(exc))
    if args.repeat_length is not None and not 0 < args.repeat_length < args.max_seq_len:
        p.error("repeat length must be inside the context")
    if args.repeat_count < 1 or ("repeat" not in args.cases and
                                 (args.repeat_count != 1 or args.repeat_length is not None)):
        p.error("repeat options require the repeat case and a positive count")
    if not args.plan and (not args.binary or not args.out):
        p.error("supply --binary and --out for a loopback run")
    if args.prefill_cut is not None:
        if not 0 < args.prefill_cut < args.max_seq_len:
            p.error("cut must be inside the context")
        args.split_cold = True
    if (args.split_cold or args.numeric_logits) and (args.smoke or args.plan or not args.cold_cases):
        p.error("split and numeric comparisons need a probe run with cold comparisons")
    if args.smoke and args.strict_logits:
        p.error("--strict-logits needs the probe")
    if args.smoke and args.inplace_reuse != "lcp":
        p.error("aligned, tiled and exact reuse need the probe")
    if args.split_cold and args.inplace_reuse in ("exact", "exact+tiled"):
        p.error("a complete prompt replay has no interior cut")
    if (not 1 <= args.draft_k <= 15 or not 1 <= args.max_chunk <= SLACK or
            min(args.tokens, args.timeout, args.max_seq_len) < 1):
        p.error("invalid K, chunk, token limit, timeout or context size")
    for key in ("binary", "source_root", "model", "dflash2"):
        if getattr(args, key):
            setattr(args, key, getattr(args, key).resolve())
    return args


def main(argv=None):
    args = options(argv)
    config = json.loads((args.model / "config.json").read_text())
    window = config.get("text_config", config).get("sliding_window", 2048)
    df2_window = (json.loads((args.dflash2 / "config.json").read_text()).get("sliding_window", 2048)
                  if args.dflash2 else 0)
    if window <= 0 or (args.dflash2 and df2_window <= 0):
        raise ValueError("expected a sliding-window model")
    ring = window + (max(args.max_chunk, 16) if args.smoke else SLACK)
    geo = Geometry(window, ring, df2_window,
                   (max(2048, df2_window) + (0 if args.smoke else SLACK)) if df2_window else 0,
                   args.max_chunk if args.inplace_reuse != "lcp" else 0,
                   tiled=args.inplace_reuse in ("tiled", "exact+tiled"),
                   exact=args.inplace_reuse in ("exact", "exact+tiled"))
    tests = {}
    with tokenizer(args) as encode:
        for name in args.cases:
            # Use the same boundary seeds on B and C, except the actual ring
            # wrap tests which straddle each build's physical capacity.
            size = ring if name.startswith("wrap-") else window + SLACK
            turns = plan(name, encode, size, args.tokens, repeat_length=args.repeat_length,
                         repeat_count=args.repeat_count)
            if any(len(t.ids) + t.body["max_tokens"] > args.max_seq_len for t in turns):
                raise ValueError("context too small for test inputs")
            tests[name] = turns
    if args.plan:
        for name, turns in tests.items():
            for i, turn in enumerate(turns[1:], 1):
                old = turns[0 if name == "switch" else i-1]
                raw = common(old.ids, turn.ids)
                print(json.dumps(dict(case=name, req=i+1, prior_prompt_count=len(old.ids),
                                      prompt_count=len(turn.ids), lcp=raw, ring=ring,
                                      prompt_rewind=0 if geo.exact and name == "repeat" else
                                      len(old.ids)-min(raw, len(turn.ids)-1))))
        return 0
    flags = dict(probe=not args.smoke, dflash2=bool(args.dflash2), profile="m3_ultra",
                 draft_k_requested=args.draft_k if args.dflash2 else 0,
                 max_seq_len=args.max_seq_len, max_chunk=args.max_chunk, prefix_snaps="off",
                 tokens=args.tokens, binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                 **vars(geo))
    if not geo.tiled:
        del flags["tiled"]
    if not geo.exact:
        del flags["exact"]
    if not geo.short_tiles:
        del flags["short_tiles"]
    if not geo.append_tiles:
        del flags["append_tiles"]
    if not geo.nvfp4_tiles:
        del flags["nvfp4_tiles"]
    if not geo.fine_append:
        del flags["fine_append"]
    if not geo.direct32_append:
        del flags["direct32_append"]
    if not geo.direct64_append:
        del flags["direct64_append"]
    if not geo.first_append:
        del flags["first_append"]
    if not geo.fine_edit:
        del flags["fine_edit"]
    if not geo.branch_tiles:
        del flags["branch_tiles"]
    if not geo.partial_tiles:
        del flags["partial_tiles"]
    if args.split_cold or args.numeric_logits:
        flags.update(split_cold=args.split_cold, numeric_logits=args.numeric_logits,
                     requested_prefill_cut=args.prefill_cut)
    with args.out.open("x") as log:
        def emit(row):
            data = json.dumps(dict(row, flags=flags), allow_nan=False)
            print(data, file=log, flush=True)
            print(data, flush=True)
        failures = sum(run_case(args, name, turns, geo, emit) for name, turns in tests.items())
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
