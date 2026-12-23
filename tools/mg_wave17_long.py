"""Probe long-range retrieval and exact replay on a single local Muse Glimmer server."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
import resource
import sys
import time
from types import SimpleNamespace

if __package__:
    from . import mg_wave17_cache as cache, mg_wave17_server as server
else:
    import mg_wave17_cache as cache, mg_wave17_server as server

NAMES = ("north", "central", "south")
PROMPT = ("Read the entire C++ source below. Three special constants are defined in it. "
          "Return their decimal values in this order: north_key, central_key, south_key. "
          "Separate with commas. Output the three numbers only.\n")
SUFFIX = "\n```\n" + PROMPT.replace("below", "above")


def make_case(encode, n, tokens, seed, *, edited_first=False):
    def turn(text):
        body = dict(model="Muse-Glimmer-1.5", messages=[cache.user(text)], temperature=0,
                    max_tokens=tokens, stream=True, reasoning_effort="low")
        return cache.Turn(body, encode(body))

    numbers = [str(10000 + int(hashlib.sha256(f'{seed}-{x}'.encode()).hexdigest(), 16) % 90000)
               for x in (*NAMES, "replacement")]
    if len(set(numbers)) != len(numbers):
        raise ValueError("nonunique constants, change seed")
    defs = [f"constexpr int {k}_key = {v};\n" for k, v in zip(NAMES, numbers)]

    def lines(start, count):
        return "".join(f"unsigned calc_{i:06}(unsigned x) {{ return (x ^ {(i*313+seed)%897+100}u) "
                       f"+ {(i*7)%891+100}u; }}\n"
                       for i in range(start, start + count))

    header = PROMPT + "```cpp\n" + defs[0]

    # Use a fixed token width and measure the full encoded prompt, including template.
    def code(count):
        return (header + lines(0, count) + defs[1] + lines(count, count) +
                "//\n" + defs[2] + SUFFIX)

    base = len(turn(code(0)).ids)
    pair = len(turn(code(1)).ids) - base
    count = (n-base)//pair
    if count <= 0:
        raise ValueError("input too short")
    for _ in range(6):
        text = code(count)
        actual = len(turn(text).ids)
        if 0 <= n-actual < 2*pair:
            break
        count += (n-actual)//pair
    else:
        raise ValueError("unexpected tokenizer width")
    text = text.replace("//\n" + defs[2], "//" + " blue"*(n-actual) + "\n" + defs[2])
    first = turn(text)
    if numbers[3] in text:
        raise ValueError("ambiguous replacement, change seed")
    if len(first.ids) != n:
        raise ValueError("did not achieve requested length")
    places = []
    for key, value in zip(NAMES, numbers):
        marker = f"{key}_key = {value}"
        left, right = text.split(marker)
        if value in left or value in right:
            raise ValueError("ambiguous constant, change seed")
        # The offset of the first digit can depend on the tokenizer's
        # handling of a preceding space. Change only that digit to locate it.
        altered = ("1" if value[0] != "1" else "9") + value[1:]
        other = text.replace(marker, f"{key}_key = {altered}")
        places.append(cache.common(first.ids, turn(other).ids))
    changed = turn(text.replace(defs[2], defs[2].replace(numbers[2], numbers[3])))
    if len(changed.ids) != n or cache.common(first.ids, changed.ids) < n-256:
        raise ValueError("unexpected edit geometry")
    if not (0 < places[0] < n // 10 and abs(places[1] - n // 2) < n // 10 and
            n - 256 <= places[2] < n):
        raise ValueError("unexpected retrieval positions")
    if edited_first:
        return changed, first, places, numbers[:2] + numbers[2:][::-1]
    return first, changed, places, numbers


def score(s, expected):
    found = re.findall(r"[0-9]+", s)
    return dict(ordered=found == expected,
                matched=[v in found for v in expected],
                exact_format=re.fullmatch(r"\s*" + r"\s*,\s*".join(expected) + r"\s*", s) is not None)


class Stream:
    """Let the cache oracle verify counts and IDs from the usual loopback SSE exchange."""
    def __init__(self, expected):
        self.expected = expected
        self.stats = {}
        self.content = ""

    def __call__(self, port, timeout, body):
        reply = {}

        def capture(channels, reason, usage):
            content, reasoning, calls = channels
            if calls:
                raise ValueError("unexpected tool call")
            self.content = content
            if self.expected is not None:
                self.stats.update(score(content, self.expected))
            message = dict(content=content, reasoning_content=reasoning)
            reply.update(usage=usage, choices=[dict(message=message, finish_reason=reason)])

        conn = cache.HTTPConnection(cache.HOST, port, timeout=timeout)
        payload = json.dumps(body).encode()
        start = time.perf_counter()
        try:
            conn.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200 or not resp.getheader("Content-Type", "").startswith("text/event-stream"):
                raise RuntimeError(f"unexpected SSE response {resp.status}")
        except BaseException:
            conn.close()
            raise
        timing, _ = server.read_stream(conn, resp, start, capture=capture)
        self.stats.update(visible_ms=timing["ttft_ms"], elapsed_ms=timing["total_ms"])
        return reply


class Commands:
    """Match each observed Metal command to a contiguous interval of layers."""
    def __init__(self, limit):
        self.limit = limit
        self.loaded = []
        self.events = []

    def observe(self, line):
        if line.startswith(b"[mg-startup] prefill_layers_per_command="):
            self.loaded.append(line.strip())
        if self.limit and line.startswith(b"[mg-prefill-cb]"):
            match = re.fullmatch(rb"\[mg-prefill-cb\] pos=(\d+) rows=(\d+) first=(\d+) end=(\d+) "
                                 rb"gpu_ms=(\d+\.\d{3})", line.strip())
            self.events.append(match.groups() if match else None)

    def verify_startup(self):
        if self.limit and self.loaded != [f"[mg-startup] prefill_layers_per_command={self.limit}".encode()]:
            raise ValueError("requested layer limit is unavailable")

    def check(self, row):
        if not self.limit:
            return
        self.verify_startup()
        pos = row["cached"]
        wanted = []
        for n in row["prefill_rows"]:
            if n >= 16:
                wanted.extend((pos, n, i, min(52, i+self.limit)) for i in range(0, 52, self.limit))
            pos += n
        if pos != row["prompt_count"] or len(wanted) != len(self.events):
            raise ValueError("unexpected prefill command count")
        times = []
        for expected, event in zip(wanted, self.events):
            if event is None or tuple(map(int, event[:4])) != expected:
                raise ValueError("missing, duplicate or out-of-order layers")
            times.append(float(event[4]))
        self.events.clear()
        row["layer_commands"] = dict(count=len(times), limit=self.limit,
                                     gpu_ms=sum(times), max_gpu_ms=max(times, default=None))


class ShortTiles:
    """Require independent target and deferred assistant evidence for each short replay."""
    def __init__(self, enabled, draft, partial=False, fine=False, direct32=False, direct64=False,
                 first=0, edit=False, branch=False):
        self.enabled, self.draft = enabled, draft
        self.partial = partial
        self.fine = fine
        self.direct32, self.direct64 = direct32, direct64
        self.first, self.edit, self.branch = first, edit, branch
        self.startup, self.events = [], []

    def observe(self, line):
        if line.startswith((b"[mg-startup] short_tiled_prefill=", b"[mg-startup] partial_tiled_prefill=",
                            b"[mg-startup] fine_append=", b"[mg-startup] direct32_append=",
                            b"[mg-startup] direct64_append=", b"[mg-startup] first_append=",
                            b"[mg-startup] fine_edit=", b"[mg-startup] branch_tiles=")):
            self.startup.append(line.strip())
        if line.startswith((b"[mg-short-tile", b"[mg-short-final", b"[mg-fine-append",
                            b"[mg-direct-append", b"[mg-first-append", b"[mg-fine-edit", b"[mg-branch-tile")):
            self.events.append(line.strip())

    def check(self, row):
        startup = [b"[mg-startup] short_tiled_prefill=1 requested=1"] if self.enabled else []
        if self.partial:
            startup.append(b"[mg-startup] partial_tiled_prefill=1 requested=1")
        if self.fine:
            startup.append(b"[mg-startup] fine_append=1 requested=1")
        if self.direct32:
            startup.append(b"[mg-startup] direct32_append=1 requested=1")
        if self.direct64:
            startup.append(b"[mg-startup] direct64_append=1 requested=1")
        if self.first:
            startup.append(f"[mg-startup] first_append={self.first} requested={self.first}".encode())
        if self.edit:
            startup.append(b"[mg-startup] fine_edit=1 requested=1")
        if self.branch:
            startup.append(b"[mg-startup] branch_tiles=1 requested=1")
        if self.startup != startup:
            raise ValueError("unexpected short tile startup or fallback")
        pos = row["cached"]
        rows = row["prefill_rows"][0] if row["prefill_rows"] else 0
        expected = []
        panel = 0
        alignment = 0
        if self.branch:
            n = row["prompt_count"]
            previous = n - row["prompt_length_delta"]
            matched = min(row["lcp"], n-1)
            hit = cache.branch_tile_hit(previous, n, matched)
            row["branch_tile_rows"] = 0
            if hit is not None and pos == hit:
                if not (self.enabled and self.partial and self.draft and row["prefill_rows"] == [n-hit]):
                    raise ValueError("invalid branch tile dispatch")
                expected.append(f"[mg-branch-tile] base={hit//2048*2048} previous={previous} "
                                f"matched={matched} pos={pos} rows={rows}".encode())
                row["branch_tile_rows"] = rows
        edit_rows = 0
        if self.edit:
            n = row["prompt_count"]
            lcp = row["lcp"]
            edit = cache.fine_edit_hit(n - row["prompt_length_delta"], n, lcp)
            if edit is not None:
                if (not self.enabled or not self.partial or not self.draft or edit != pos or
                        row["prefill_rows"] != [n-edit]):
                    raise ValueError("missing or incompatible fine edit")
                edit_rows = n-edit
                expected.append(f"[mg-fine-edit] base={n-2048} end={n} lcp={lcp} pos={pos} rows={rows}".encode())
        short = 0 < rows < 385 and pos % 2048 != 0
        if short:
            fine = (self.fine and self.partial and pos + rows == row["prompt_count"] and
                    row.get("lcp") == row["prompt_count"] - row["prompt_length_delta"] and
                    cache.fine_append_hit(row["lcp"], row["prompt_count"]) == pos)
            if self.first and self.partial and pos + rows == row["prompt_count"] < 2048:
                previous = row["prompt_count"] - row["prompt_length_delta"]
                if (row.get("lcp") == previous and len(row["prefill_rows"]) == 1 and
                        cache.first_append_hit(previous, row["prompt_count"], self.first) == pos):
                    alignment = self.first
                    expected.append(f"[mg-first-append] align={alignment} previous={previous} pos={pos} "
                                    f"rows={rows} cold={row['prompt_count']}".encode())
            if (self.direct32 or self.direct64) and self.partial and pos + rows == row["prompt_count"]:
                previous = row["prompt_count"] - row["prompt_length_delta"]
                if row["lcp"] == previous:
                    direct = cache.direct_append_plan(previous, row["prompt_count"], self.direct32, self.direct64)
                    if direct and direct[0] == pos:
                        _, panel, splits = direct
                        expected.append(f"[mg-direct-append] panel={panel} previous={previous} pos={pos} "
                                        f"rows={rows} splits={splits}".encode())
            if fine:
                expected.append(f"[mg-fine-append] previous={row['lcp']} pos={pos} rows={rows}".encode())
            if not self.enabled or rows < 17 or (pos % 128 and not (fine or panel or alignment or edit_rows)):
                raise ValueError("unrequested short replay")
            cold = pos % 2048 + rows
            need = "last_greedy" if pos+rows == row["prompt_count"] else "kv_only"
            if cold == 2048:
                name, trace = "tile", f"pos={pos} rows={rows}"
            elif alignment or panel or fine or (self.partial and 513 <= cold < 2048 and pos >= 2048 and need == "last_greedy"):
                name, trace = "final", f"pos={pos} rows={rows} cold={cold}"
            else:
                raise ValueError("incompatible short prefill end")
            expected.append(f"[mg-short-{name}] {trace} need={need}".encode())
            if self.draft:
                expected.append(f"[mg-short-{name}-df2] {trace}".encode())
        if self.events != expected:
            raise ValueError("unexpected or missing short replay dispatch")
        self.events.clear()
        row["short_tile_rows"] = rows if short else 0
        if self.direct32 or self.direct64:
            row["direct_append_panel"] = panel
        if self.first:
            row["first_append_alignment"] = alignment
        if self.edit:
            row["fine_edit_rows"] = edit_rows


def verify_previous_writes(row, prior, rounds):
    """Check the previous greedy request against the next admission on this slot."""
    if prior["req"] + 1 != row["req"] or len(rounds) != prior["spec_steps"]:
        raise ValueError("missing or late verifier history")
    c = row["cache"]
    # A miss cleared the old high water. A hit, even an exact replay, preserved it.
    high = prior["cache"]["hwm"] if prior["cached"] else 0
    committed = prior["prompt_count"]
    for rd in rounds:
        high = max(high, rd["pos"] + rd["rows"])  # Includes rejected verifier inputs.
        committed = max(committed, rd["pos"] + rd["committed"])
    if c["hwm"] < max(high, c["committed"]):
        raise ValueError("lost physical verifier writes")
    # The last generated ID need not have been fed back. A trailing scalar
    # fallback can invalidate the assistant, but cannot leave a partial interval.
    end = prior["prompt_count"] + prior["generated"] - 1
    if committed < end and (c["ds_start"], c["ds_end"]) == (-1, 0):
        return  # cache.verify independently forbids reuse requiring this interval.
    if c["ds_start"] < 0 or not max(end, committed) <= c["ds_end"] <= c["committed"]:
        raise ValueError("inconsistent DF2 commit end")


class Progress:
    def __init__(self, args):
        self.cfg = dict(policy="fixed" if args.dflash2 else "plain", legacy=False,
                        requested_k=args.draft_k if args.dflash2 else None)
        self.lines = []
        self.ranges = []
        self.startup = []
        self.counts = dict.fromkeys(server.SPEC, 0)
        self.commands = Commands(args.layers_per_command)
        self.tiles = ShortTiles(getattr(args, "short_tiles", False), bool(args.dflash2),
                                getattr(args, "partial_tiles", False), getattr(args, "fine_append", False),
                                getattr(args, "direct32_append", False), getattr(args, "direct64_append", False),
                                getattr(args, "first_append", 0), getattr(args, "fine_edit", False),
                                getattr(args, "branch_tiles", False))
        self.append_tiles = getattr(args, "append_tiles", False)
        self.append_startup = []
        self.nvfp4_tiles = getattr(args, "nvfp4_tiles", False)
        self.native_startup = []
        self.resident_tiles = getattr(args, "resident_tiles", False)
        self.resident_bf16 = getattr(args, "resident_bf16", None)
        self.resident_startup = []

    def configure(self, env):
        env["WARPGRID_MG_WIDTH_TRACE"] = "1"
        if self.resident_bf16 is not None:
            env["WARPGRID_MG_RESIDENT_BF16"] = self.resident_bf16
            env["WARPGRID_MG_PREPACK"] = "off"
        if self.nvfp4_tiles:
            env["WARPGRID_MG_NVFP4_TILED_PREFILL"] = "1"
        if self.append_tiles:
            env["WARPGRID_MG_APPEND_TILED_PREFILL"] = "1"
        if self.tiles.fine:
            env["WARPGRID_MG_FINE_APPEND"] = "1"
        if self.tiles.direct32:
            env["WARPGRID_MG_DIRECT32_APPEND"] = "1"
        if self.tiles.direct64:
            env["WARPGRID_MG_DIRECT64_APPEND"] = "1"
        if self.tiles.first:
            env["WARPGRID_MG_FIRST_APPEND"] = str(self.tiles.first)
        if self.tiles.edit:
            env["WARPGRID_MG_FINE_EDIT"] = "1"
        if self.tiles.branch:
            env["WARPGRID_MG_BRANCH_TILES"] = "1"
        if self.tiles.partial:
            env["WARPGRID_MG_PARTIAL_TILED_PREFILL"] = "1"
        if self.tiles.enabled:
            env["WARPGRID_MG_SHORT_TILED_PREFILL"] = "1"
            env["WARPGRID_MG_TRACE_DISPATCH"] = "1"
        if self.commands.limit:
            env["WARPGRID_MG_PREFILL_LAYERS_PER_COMMAND"] = str(self.commands.limit)
            env["WARPGRID_MG_PREFILL_COMMAND_TRACE"] = "1"
        if self.cfg["policy"] == "fixed":
            env["WARPGRID_MG_SPEC_POLICY"] = "fixed"

    def verify_resident_startup(self):
        # The model emits this only after all load-time commands completed.
        expected = [b"[warpgrid] MuseGlimmer resident BF16 all_linear active: "
                    b"260 matrices (46.87 GiB), load_dequant_calls=260"] if self.resident_tiles else []
        if self.resident_startup != expected:
            raise ValueError("missing or unexpected resident BF16 inventory")

    def verify_native_startup(self):
        expected = ["[mg-startup] nvfp4_tiled_prefill=1 requested=1"] if self.nvfp4_tiles else []
        if self.native_startup != expected:
            raise ValueError("unexpected native NVFP4 startup or fallback")

    def diagnostics(self):
        return server.parse_lines(self.lines, self.cfg)

    def verify_request(self, row, totals, args, vocab, previous=None):
        cap, rounds, _ = self.diagnostics()
        i, n = row["req"], row["generated"]
        if (row["slot"] != 0 or row["cache"]["hwm"] > args.max_seq_len or
                (row["finish"] == "length" and n != args.tokens) or
                not math.isfinite(row["total_ms"]) or not 0 < row["ttft_ms"] <= row["total_ms"]):
            raise ValueError("inconsistent request limits or engine timing")
        mode = args.inplace_reuse
        wanted = ["[mg-startup] append_tiled_prefill=1 requested=1"] if self.append_tiles else []
        self.verify_resident_startup()
        self.verify_native_startup()
        if self.append_startup != wanted:
            raise ValueError("unexpected append startup or fallback")
        if (self.startup != [f"[mg-startup] inplace_reuse={mode} requested={mode}"] or
                len(self.ranges) != i or
                self.ranges[-1] != f"[mg-id-range] req={i} count={n} vocab={vocab} invalid=0"):
            raise ValueError("missing exact replay or valid ID range evidence")
        if cap == 7 and previous and previous[0].body.get("temperature") == 0:
            verify_previous_writes(row, previous[1], rounds[i-1])
        if any(req < 1 or req > i for req in rounds):
            raise ValueError("unexpected verification request")
        widths = dict(prompt_tokens=row["prompt_count"], completion_tokens=n, finish_reason=row["finish"])
        server.observed(widths, rounds[i], cap,
                        SimpleNamespace(tokens=args.tokens, concurrency=1, context=args.max_seq_len))
        # The first generated token comes from prefill. A full round also
        # needs room for K drafts and a bonus. EOS can stop within that round.
        if cap and n > 1 and args.tokens >= cap+2 and str(cap) not in widths["widths"]:
            raise ValueError("requested K never verified")
        if any(r["planned"] != cap or r["source"] not in ("df2", "chained", "sampled")
               for r in rounds[i]):
            raise ValueError("unexpected fixed-width route")
        if widths["steps"] != row["spec_steps"]:
            raise ValueError("round count mismatch")
        for k in server.SPEC:
            self.counts[k] += widths[k]
            if type(totals[k]) is not int or self.counts[k] != totals[k]:
                raise ValueError("verification trace disagrees with status")
        return widths

    def capture(self, lines):
        start = time.perf_counter()
        for line in lines:
            self.commands.observe(line)
            self.tiles.observe(line)
            if line.startswith(b"[warpgrid] MuseGlimmer resident BF16 "):
                self.resident_startup.append(line.strip())
            if line.startswith(b"[mg-startup] nvfp4_tiled_prefill="):
                self.native_startup.append(line.decode("ascii").strip())
            if line.startswith(b"[mg-startup] append_tiled_prefill="):
                self.append_startup.append(line.decode("ascii").strip())
            if line.startswith(b"[mg-id-range]"):
                self.ranges.append(line.decode("ascii").strip())
            if line.startswith(b"[mg-startup] inplace_reuse="):
                self.startup.append(line.decode("ascii").strip())
            if line.startswith((b"[mg-width]", b"[mg-round]", b"[mg-elastic-startup]",
                                b"[warpgrid] MuseGlimmer DFlash2 loaded:")):
                self.lines.append(line.decode("ascii").strip())
            if line.startswith(b"[mg-prefill]"):
                _, rec = cache.read_event(line.decode("ascii"))
                if rec["pos"] % 8192 == 0 or rec["pos"] + rec["rows"] == rec["prompt"]:
                    # These are observed chunk boundaries, not GPU durations.
                    print("partition", rec["req"], rec["pos"], rec["rows"],
                          round(time.perf_counter()-start, 3), file=sys.stderr, flush=True)
            yield line


@contextmanager
def probe(args, observer):
    with cache.private_logits(True) as fd:
        with cache.launch(args, 1, fd, snapshots=observer) as (port, events):
            yield port, events, fd


def layout(args):
    def config(path):
        obj = json.loads((path / "config.json").read_text())
        text = obj.get("text_config", obj)
        if text["max_position_embeddings"] < args.max_seq_len:
            raise ValueError("context exceeds model limit")
        if text.get("sliding_window") != 2048:
            raise ValueError("expected Muse 2048-token sliding window")
        return text["vocab_size"]

    vocab = config(args.model)
    if args.dflash2 and config(args.dflash2) != vocab:
        raise ValueError("incompatible vocabulary")
    ring = 2048 + cache.SLACK
    return vocab, cache.Geometry(2048, ring, 2048 if args.dflash2 else 0, ring if args.dflash2 else 0,
                                 args.max_chunk, tiled=args.inplace_reuse == "exact+tiled", exact=True,
                                 short_tiles=args.short_tiles, append_tiles=getattr(args, "append_tiles", False),
                                 partial_tiles=args.partial_tiles, nvfp4_tiles=getattr(args, "nvfp4_tiles", False),
                                 fine_append=getattr(args, "fine_append", False),
                                 direct32_append=getattr(args, "direct32_append", False),
                                 direct64_append=getattr(args, "direct64_append", False),
                                 first_append=getattr(args, "first_append", 0),
                                 fine_edit=getattr(args, "fine_edit", False),
                                 branch_tiles=getattr(args, "branch_tiles", False))


def options(argv=None, *, session=False, edits=False):
    session = session or edits
    p = argparse.ArgumentParser(description="Grow one editing session, then check the final history "
                                "in a fresh process." if session else __doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--dflash2", type=Path)
    p.add_argument("--draft-k", type=int, default=7)
    p.add_argument("--binary", type=Path, default=Path("tools/mg_server_probe"))
    p.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--cxx", default="c++")
    p.add_argument("--max-seq-len", type=int, default=32768 if edits else 135168)
    if edits:
        p.add_argument("--grow-to", dest="length", type=int, default=0,
                       help="grow a real history to this many tokens before starting the edits")
        p.add_argument("--fresh-each", action="store_true",
                       help="retain up to 32 edit requests in memory and replay each on its own cold K7 probe "
                            "with dynamic weights and context at most 32768")
        p.add_argument("--reference", type=Path,
                       help="compare every request to a complete measured edits JSONL and skip the cold process")
        p.add_argument("--reference-sha256", help="pin the reference file, required for a different probe binary")
        p.add_argument("--steps", type=int, default=32, help="number of successive C++ edits")
        p.add_argument("--lines", type=int, default=192, help="number of independent helpers in the initial file")
    else:
        p.add_argument("--length", type=int, default=16384 if session else 131072)
    p.add_argument("--layers-per-command", type=int, choices=(0, 4, 8, 16), default=0)
    p.add_argument("--max-chunk", type=int, choices=(512, 1024, 2048), default=2048)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=1760)
    p.add_argument("--timeout", type=int, default=14400)
    p.add_argument("--plan", action="store_true")
    if not session:
        p.add_argument("--nvfp4-tiles", action="store_true",
                       help="verify native K=7 NVFP4 reuse within a complete 2048-row chunk")
        p.add_argument("--edited-first", action="store_true",
                       help="cold-start with the edited value to cross-check the other process")
    p.add_argument("--inplace-reuse", choices=("exact", "exact+tiled"),
                   default="exact+tiled" if session else "exact")
    p.add_argument("--short-tiles", action="store_true",
                   help="verify 128, 256 and 384-row resumes of an original full 2048-row projection")
    weights = p.add_mutually_exclusive_group()
    weights.add_argument("--resident-control", action="store_true",
                         help="explicitly disable residency and prepack for a paired control")
    weights.add_argument("--resident-tiles", action="store_true",
                         help="require all 260 resident INT4 BF16 projections and exact+tiled reuse")
    p.add_argument("--partial-tiles", action="store_true",
                   help="verify short resumes of eligible partial final chunks")
    if session:
        p.add_argument("--fine-edit", action="store_true",
                       help="verify late INT4 same-length final edits with 1..64 changed suffix rows")
        p.add_argument("--first-append", type=int, choices=(128, 32), default=0,
                       help="resume strict INT4 appends below 2048 rows at this query boundary")
        p.add_argument("--direct32-append", action="store_true",
                       help="check direct INT4 append for original widths 129..256 with four attention splits")
        p.add_argument("--direct64-append", action="store_true",
                       help="check direct INT4 append for original widths 257..384 with unsplit attention")
        p.add_argument("--fine-append", action="store_true",
                       help="use eligible eight-row prefix boundaries with the INT4 partial option")
        p.add_argument("--append-tiles", action="store_true",
                       help="admit eligible complete projection tiles from the previous final call")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(smoke=False, split_cold=False, numeric_logits=True)
    args = p.parse_args(argv)
    if edits:
        if args.fresh_each:
            if args.plan or args.reference or args.length or args.max_seq_len > 32768 or args.steps > 32:
                p.error("--fresh-each requires 1..32 measured edits without a history or reference, context <=32768")
            if (args.resident_tiles or args.layers_per_command or not args.dflash2 or args.draft_k != 7 or
                    args.inplace_reuse != "exact+tiled"):
                p.error("--fresh-each requires exact+tiled, K=7 DF2, dynamic weights and stock command boundaries")
            args.resident_control = True
        if args.reference and (args.plan or args.resident_tiles or args.layers_per_command):
            p.error("--reference requires a measured session with stock command boundaries and no resident tiles")
        if args.reference_sha256 is not None and (not args.reference or
                                                  not re.fullmatch("[a-f0-9]{64}", args.reference_sha256)):
            p.error("--reference-sha256 requires --reference and a lowercase SHA-256 digest")
        if (not 0 <= args.length <= 131072 or args.length % 16384 or
                args.length + args.tokens > args.max_seq_len):
            p.error("use zero or a multiple of 16384 up to 131072 and reserve output space")
        if not (1 <= args.steps <= 897 and 1 <= args.lines <= args.max_seq_len):
            p.error("use 1..897 edits and a positive helper count within the context")
        if not (1 <= args.tokens <= 2048 and args.tokens < args.max_seq_len <= 1 << 20
                and args.max_chunk <= args.max_seq_len):
            p.error("reserve 1..2048 output tokens and a full chunk inside the context")
    elif not (4096 <= args.length and 1 <= args.tokens <= 2048 and
              args.length + args.tokens <= args.max_seq_len <= 1 << 20):
        p.error("use >=4096 input tokens and reserve 1..2048 output tokens inside the context")
    if args.timeout < 1 or not 1 <= args.draft_k <= 15:
        p.error("invalid timeout or K")
    if args.inplace_reuse == "exact+tiled" and args.max_chunk != 2048:
        p.error("tiled long-prompt edits require 2048-row chunks")
    if args.short_tiles and args.inplace_reuse != "exact+tiled":
        p.error("--short-tiles requires --inplace-reuse exact+tiled")
    if not session and args.nvfp4_tiles and (args.inplace_reuse != "exact+tiled" or args.short_tiles or
                                           not args.dflash2 or args.draft_k != 7):
        p.error("--nvfp4-tiles requires exact+tiled, a K=7 assistant and no short tile override")
    if args.resident_tiles or args.resident_control:
        if (args.inplace_reuse != "exact+tiled" or args.layers_per_command or
                getattr(args, "nvfp4_tiles", False) or (args.dflash2 and args.draft_k != 7)):
            p.error("resident checks require exact+tiled, INT4, plain or K=7, and stock command boundaries")
        args.resident_bf16 = "all_linear" if args.resident_tiles else "off"
        args.prepack = "off"
    else:
        args.resident_bf16 = args.prepack = None
    if args.partial_tiles and not args.short_tiles:
        p.error("--partial-tiles requires --short-tiles")
    if session and args.fine_edit:
        if (not args.dflash2 or args.draft_k != 7 or not args.append_tiles or not args.partial_tiles or
                args.layers_per_command or args.resident_tiles):
            p.error("--fine-edit requires K=7 DF2, --append-tiles --partial-tiles and dynamic weights")
        args.resident_bf16, args.prepack = "off", "off"
    if session and (args.fine_append or args.direct32_append or args.direct64_append or args.first_append):
        if (not args.append_tiles or not args.partial_tiles or args.layers_per_command or
                args.resident_tiles or (args.dflash2 and args.draft_k != 7)):
            p.error("fine, direct and first modes require --append-tiles --partial-tiles, plain or K=7, and dynamic weights")
        args.resident_bf16, args.prepack = "off", "off"
    if session and args.append_tiles and args.inplace_reuse != "exact+tiled":
        p.error("--append-tiles requires --inplace-reuse exact+tiled")
    if session and not edits and (args.length % 16384 or args.length > 131072):
        p.error("choose a multiple of 16384 up to 131072 for an editing session")
    args.binary = args.binary.resolve()
    args.model = args.model.resolve()
    if args.dflash2:
        args.dflash2 = args.dflash2.resolve()
    return args


def expected_edit_hit(length, changed, geo):
    # Both requests have the same length. Never cross a chunk boundary on
    # the first step. A partial initial call can use legacy attention.
    start = changed // geo.aligned_chunk * geo.aligned_chunk
    if not geo.tiled or length < 2048:
        return start
    hit = geo.edit_hit(length, length, changed)
    if hit is not None:
        return hit
    stop = min(length, start + 2048)
    return max(start, min(changed, stop - geo.tile_floor(stop-start)) // 128 * 128)


def request_sequence(cold, edit, changed, geo):
    n = len(cold.ids)
    yield "cold", cold, 0
    yield "repeat", cold, n
    yield "edit", edit, expected_edit_hit(n, changed, geo)
    if geo.tiled:
        # The first ID from the previous replay must have been invalidated
        # and replaced after finishing the partial final chunk.
        yield "edit_repeat", edit, n


@contextmanager
def measured(args, emit, vocab, geo, *, growing=False, label="server"):
    """Check each request against the live server and this process's previous prompt."""
    observer = Progress(args)
    with probe(args, observer) as session:
        state = cache.http(session[0], args.timeout)
        observer.verify_resident_startup()
        observer.commands.verify_startup()
        rp = state["runtime_profile"]
        cap, _, _ = observer.diagnostics()
        if (state["backend"] != "metal" or not rp["available"] or rp["ssd_cache_enabled"] or
                rp["prefix_snapshots"] or (args.dflash2 and cap != args.draft_k)):
            raise ValueError("unexpected backend, K or prefix cache")
        emit(phase=label, configured_k=cap, binary_sha256=server.sha(args.binary), kv_mib=rp["kv_total_mib"])
        steps, previous, i = 0, None, 0

        def send(turn, expected):
            nonlocal steps, previous, i
            i += 1
            transport = Stream(expected)
            totals = {}
            row = cache.request(session, args, turn, i, steps, transport=transport, spec_counts=totals)
            if row["logits"]["count"] != vocab:
                raise ValueError("unexpected logits geometry")
            values = cache.read_logits(session, row)
            cache.verify(row, turn, previous, geo, allow_reply_prefix=growing)
            observer.commands.check(row)
            observer.tiles.check(row)
            widths = observer.verify_request(row, totals, args, vocab, previous)
            row.update(transport.stats, verification=widths, id_range_valid=True)
            steps += row["spec_steps"]
            previous = turn, row
            return row, values, transport.content

        yield send


def run(args, emit):
    vocab, geo = layout(args)
    with cache.tokenizer(args) as encode:
        cold, edit, positions, numbers = make_case(encode, args.length, args.tokens, args.seed,
                                                   edited_first=args.edited_first)
    changed = cache.common(cold.ids, edit.ids)
    emit(phase="plan", length=args.length, context=args.max_seq_len, positions=positions,
         changed_at=changed, digest=cold.digest, edited_digest=edit.digest, layers_per_command=args.layers_per_command,
         seed=args.seed, chunk=args.max_chunk, max_tokens=args.tokens, edited_first=args.edited_first,
         inplace_reuse=args.inplace_reuse, short_tiles=args.short_tiles, partial_tiles=args.partial_tiles,
         resident_tiles=args.resident_tiles, resident_bf16=args.resident_bf16, prepack=args.prepack,
         nvfp4_tiles=args.nvfp4_tiles,
         expected_edit_hit=expected_edit_hit(args.length, changed, geo),
         k=args.draft_k if args.dflash2 else None, tokenizer_sha256=server.sha(args.model / "tokenizer.json"),
         target_config_sha256=server.sha(args.model / "config.json"),
         draft_config_sha256=server.sha(args.dflash2 / "config.json") if args.dflash2 else None)
    if args.plan:
        return
    with server.exclusive():
        server.check_idle()
        with measured(args, emit, vocab, geo) as send:
            rows = []
            for phase, turn, expected in request_sequence(cold, edit, changed, geo):
                row, _, _ = send(turn, numbers[:3] if turn is cold else numbers[:2]+numbers[3:])
                emit(phase=phase, **row)
                if row["cached"] != expected:
                    raise ValueError("unexpected prefix hit for selected reuse mode")
                rows.append(row)
        same = cache.compare_outputs(rows[0], rows[1])
        if geo.tiled:
            same.update({"edit_" + key: value for key, value in cache.compare_outputs(rows[2], rows[3]).items()})
        ok = all(x["ordered"] and x["visible_ms"] is not None for x in rows)
        exact = all(x["exact_format"] for x in rows)
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        emit(phase="summary", all_ordered=ok, all_exact_format=exact, **same,
             max_child_rss_bytes=usage.ru_maxrss if sys.platform == "darwin" else None)
        if not ok or not exact or not all(same.values()):
            raise ValueError("retrieval, answer format or replay mismatch")


def main(argv=None):
    args = options(argv)
    with args.out.open("x", encoding="utf8") as log:
        def emit(**data):
            print(json.dumps(data, allow_nan=False), file=log, flush=True)
            print(data["phase"], flush=True)

        run(args, emit)


if __name__ == "__main__":
    main()
