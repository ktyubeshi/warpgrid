#!/usr/bin/env python3
"""Wave 17.3 Muse API smoke tests. Start a local server separately for each DF2 mode.

python3 tools/mg_wave17_api.py --port 8080 --df2 off --output /tmp/off.json
When testing another revision, pass its directory via --source-root. The local
C++ renderer must match the running server. Reports contain no prompt, response,
reasoning, call ID, or token text. Exit 1 indicates at least one failed check.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import subprocess
import tempfile
from pathlib import Path

# B and C do not expose a template endpoint. Use the selected source tree's
# renderer without loading weights or saving rendered prompts to disk.
RENDERER = r"""
#include <iostream>
#include "tokenizer.hpp"
int main() {
    std::string line;
    if (!std::getline(std::cin, line)) return 1;
    auto req = json::parse(line);
    for (const auto& seg : ink::Tokenizer::render_muse_glimmer_segments(req))
        std::cout << seg.text;
}
"""

TOOLS = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Look up the current temperature for a city.",
    "parameters": {"type": "object", "properties": {"location": {"type": "string"}},
                   "required": ["location"], "additionalProperties": False},
}}]
FORMAT = {"type": "json_schema", "json_schema": {
    "name": "status_report", "strict": True,
    "schema": {"type": "object", "properties": {"status": {"type": "string"},
                                                 "count": {"type": "integer"}},
               "required": ["status", "count"], "additionalProperties": False},
}}
CASES = ("required", "continuation", "schema", "disabled", "none", "off", "budget", "low", "default")
PREFILLED = {"disabled", "none", "off", "schema", "continuation"}


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compile_renderer(source_root, binary):
    subprocess.run(["c++", "-std=c++20", "-I", str(source_root / "src"), "-x", "c++", "-",
                    "-o", str(binary)], input=RENDERER.encode(), check=True)


def render(binary, request):
    return subprocess.run([str(binary)], input=encoded(request), stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, check=True, timeout=10).stdout


def fixture(case, model, stream, call=None):
    req = {"model": model, "stream": stream, "temperature": 0.0, "max_tokens": 64}
    user = "Reply with the single word ready."
    if case in ("required", "continuation"):
        user = ("Call get_weather exactly once for Melbourne. Set location to Melbourne. "
                "Once you have the result, reply with only the temperature in degrees Celsius.")
        req.update(tools=TOOLS, tool_choice="required", max_tokens=256,
                   thinking_budget=32, reasoning_effort="low")
    elif case == "schema":
        user = "Return a JSON object with status equal to 'ok' and count equal to 3."
        req.update(response_format=FORMAT, max_tokens=96)
    elif case == "disabled":
        req["chat_template_kwargs"] = {"enable_thinking": False}
    elif case in ("none", "off"):
        req["reasoning_effort"] = case
    elif case in ("budget", "low", "default"):
        user = "Calculate 17 * 23. Reply with just the final integer."
        req["max_tokens"] = 512
        if case == "budget":
            req.update(chat_template_kwargs={"enable_thinking": True}, thinking_budget=32)
        elif case == "low":
            req["reasoning_effort"] = "low"
    else:
        raise ValueError("unknown fixture")
    req["messages"] = [{"role": "user", "content": user}]
    if case == "continuation":
        req.update(tool_choice="none", max_tokens=64, chat_template_kwargs={"enable_thinking": False})
        del req["thinking_budget"], req["reasoning_effort"]
        req["messages"].extend([
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "name": "get_weather",
             "content": '{"location":"Melbourne","temp_c":27}'},
        ])
    return req


def template_checks(case, prompt):
    strength = re.findall(rb"Reasoning strength: (\d+)\.", prompt)
    expected = b"32" if case == "default" else b"8"
    suffix = b"<|start|>assistant to=user<|message|>" if case in PREFILLED else b"<|start|>assistant"
    checks = {"strength_ok": strength == [expected], "suffix_ok": prompt.endswith(suffix)}
    if case == "schema":
        checks["schema_prompt_ok"] = b"following json schema:" in prompt and b'"count"' in prompt
    if case == "required":
        checks["tool_example_ok"] = b'<atem:invoke name="example_tool_name_1.example_function_name_1">' in prompt
    if case == "continuation":
        checks["history_ok"] = (b'<atem:invoke name="get_weather">' in prompt and
                                b'<tool_output name="get_weather">' in prompt and b'"temp_c":27' in prompt)
    return checks


def request(port, timeout, payload=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if payload is None:
            connection.request("GET", "/v1/models")
        else:
            connection.request("POST", "/v1/chat/completions", encoded(payload),
                               {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


class InvalidReply(ValueError):
    """Only fixed diagnostic codes may be included in reports."""


def load_json(data):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise InvalidReply("duplicate_key")
        return obj

    def reject(_):
        raise InvalidReply("invalid_number")

    return json.loads(data, object_pairs_hook=unique, parse_constant=reject)


def single_choice(frame):
    choices = frame["choices"]
    if len(choices) != 1 or choices[0].get("index") != 0:
        raise InvalidReply("choice_count_or_index")
    return choices[0]


def parse_response(raw, stream):
    """Reconstruct one native OpenAI response, retaining fragment boundaries for duplicate checks."""
    if not stream:
        frame = load_json(raw)
        choice = single_choice(frame)
        return choice["message"], choice["finish_reason"], frame.get("usage", {}), False

    data = [line[5:].strip() for line in raw.splitlines() if line.startswith(b"data:")]
    if not data or data[-1] != b"[DONE]" or data.count(b"[DONE]") != 1:
        raise InvalidReply("missing_or_duplicate_done")
    parts, reasoning, calls, usage = [], [], {}, {}
    finish = None
    for item in data[:-1]:
        frame = load_json(item)
        if "usage" in frame and frame["usage"] is not None:
            usage = frame["usage"]
            if frame.get("choices") == []:
                continue
        if finish is not None:
            raise InvalidReply("duplicate_finish_or_late_delta")
        choice = single_choice(frame)
        delta = choice["delta"]
        if delta.get("content"):
            parts.append(delta["content"])
        reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
        for tc in delta.get("tool_calls") or []:
            index = tc["index"]
            if type(index) is not int or index < 0:
                raise InvalidReply("tool_index")
            dst = calls.setdefault(index, {"function": {"name": "", "arguments": ""}})
            for key in ("id", "type"):
                if tc.get(key):
                    if key in dst:
                        raise InvalidReply("duplicate_tool_header")
                    dst[key] = tc[key]
            for key in ("name", "arguments"):
                dst["function"][key] += tc.get("function", {}).get(key) or ""
        finish = choice.get("finish_reason")
    if finish is None:
        raise InvalidReply("missing_finish")
    if sorted(calls) != list(range(len(calls))):
        raise InvalidReply("tool_index")
    content = "".join(parts)
    # The deterministic fixtures never require adjacent repeated words.
    # Ignore whitespace/punctuation token repeats such as adjacent JSON braces.
    duplicate = any(a == b and re.search(r"\w", a) for a, b in zip(parts, parts[1:]))
    duplicate |= bool(content.strip() and len(content) % 2 == 0 and
                      content[:len(content)//2] == content[len(content)//2:])
    msg = {"content": content, "reasoning": "".join(reasoning), "tool_calls": list(calls.values())}
    return msg, finish, usage, duplicate


def schema_checks(text):
    try:
        obj = load_json(text)
    except ValueError:
        return {"json_syntax_ok": False, "schema_ok": None, "answer_ok": None}
    matches = (isinstance(obj, dict) and set(obj) == {"status", "count"}
               and isinstance(obj["status"], str) and type(obj["count"]) is int)
    return {"json_syntax_ok": True, "schema_ok": matches,
            "answer_ok": matches and obj == {"status": "ok", "count": 3}}


def tool_checks(calls):
    tc = calls[0] if len(calls) == 1 else {}
    fn = tc.get("function", {})
    try:
        args = load_json(fn.get("arguments", ""))
        syntax = True
    except (ValueError, TypeError):
        args, syntax = None, False
    return {"one_tool_ok": len(calls) == 1, "tool_type_ok": tc.get("type") == "function",
            "tool_id_ok": isinstance(tc.get("id"), str) and bool(tc["id"].strip()),
            "tool_name_ok": fn.get("name") == "get_weather", "arguments_json_ok": syntax,
            "arguments_ok": args == {"location": "Melbourne"}}


def inspect_message(case, message, finish, duplicate):
    text = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    calls = message.get("tool_calls") or []
    if not isinstance(text, str) or not isinstance(reasoning, str) or not isinstance(calls, list):
        raise InvalidReply("message_shape")
    checks = {"finish_ok": finish == ("tool_calls" if case == "required" else "stop"),
              "content_ok": bool(text.strip()) or (case == "required" and bool(calls)),
              "no_duplicates": not duplicate, "no_tool_markup": "<atem:" not in text}
    if case in PREFILLED:
        checks["thinking_off_ok"] = not reasoning.strip() and not re.search(
            r"</?think>|\[/?THINK\]|<\|(?:start|message)\|>|assistant to=self", text, re.I)
    if case == "required":
        checks.update(tool_checks(calls))
    else:
        checks["no_extra_tool"] = not calls
        if case == "schema":
            checks.update(schema_checks(text))
        elif case == "continuation":
            checks["answer_ok"] = bool(re.search(r"(?<![\d-])27(?!\d)", text))
        elif case in ("budget", "low", "default"):
            checks["answer_ok"] = bool(re.search(r"\b391\b", text))
        else:
            checks["answer_ok"] = text.strip().rstrip(".!").lower() == "ready"
    # Compare visible outputs across modes while ignoring run-specific call IDs.
    visible = encoded([text, [tc.get("function") for tc in calls]])
    stats = {"visible_sha256": sha(visible), "content_bytes": len(text.encode()),
             "reasoning_bytes": len(reasoning.encode()), "tool_count": len(calls),
             "finish_reason": finish if finish in ("stop", "length", "tool_calls") else "other"}
    return checks, stats


def probe(case, payload, render_prompt, post):
    row = {"case": case, "stream": payload["stream"], "max_tokens": payload["max_tokens"],
           "thinking_budget": payload.get("thinking_budget"), "failures": []}
    errors = row["failures"]
    try:
        prompt = render_prompt(payload)
        row.update(prompt_sha256=sha(prompt), prompt_bytes=len(prompt),
                   template=template_checks(case, prompt))
        if not all(row["template"].values()):
            errors.append("template")
    except (OSError, subprocess.SubprocessError):
        errors.append("template_render")
    try:
        status, raw = post(payload)
        row.update(http_status=status, response_sha256=sha(raw), response_bytes=len(raw))
    except (OSError, http.client.HTTPException):
        errors.append("transport")
        return row, None
    if status != 200:
        errors.append("http")
        return row, None
    try:
        msg, finish, usage, duplicate = parse_response(raw, payload["stream"])
        checks, stats = inspect_message(case, msg, finish, duplicate)
        row.update(stats, checks=checks)
        for key in ("prompt_tokens", "completion_tokens"):
            count = usage.get(key)
            if type(count) is not int or count < 0:
                raise InvalidReply("usage")
            row[key] = count
        if finish == "length":
            errors.append("generation_budget")
        elif not all(checks.values()):
            errors.append("public_response")
        # A B template mismatch should not suppress a valid second turn.
        if case == "required" and all(checks.values()):
            return row, msg["tool_calls"][0]
    except InvalidReply as exc:
        errors.append("parser:" + str(exc))
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, RecursionError):
        errors.append("parser:invalid_message")
    return row, None


def run_suite(model, df2, render_prompt, post, streams=(False, True)):
    rows = []
    for stream in streams:
        call = None
        for case in CASES:
            if case == "continuation" and call is None:
                rows.append({"case": case, "stream": stream, "failures": ["required_call_missing"]})
                continue
            payload = fixture(case, model, stream, call)
            row, call = probe(case, payload, render_prompt, post)
            rows.append(row)
    pairs = {}
    if len(streams) == 2:
        for case in CASES:
            a, b = [r for r in rows if r["case"] == case]
            pairs[case] = {key: a[key] == b[key] if key in a and key in b else None
                           for key in ("prompt_sha256", "visible_sha256", "finish_reason")}
    return {"version": 1, "df2": df2, "total": len(rows),
            "passed": sum(not r["failures"] for r in rows), "rows": rows, "stream_matches": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", help="Defaults to the first model from /v1/models")
    parser.add_argument("--df2", choices=["on", "off"], required=True,
                        help="Run label only. Start the server with this setting first.")
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Source revision of the running server, for local template checks")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--stream", choices=["both", "on", "off"], default="both")
    parser.add_argument("--output", type=Path, help="Print the report to stdout if omitted")
    args = parser.parse_args()
    if not 0 < args.port <= 65535 or args.timeout <= 0:
        parser.error("invalid port or timeout")
    if not args.model:
        try:
            status, body = request(args.port, args.timeout)
            args.model = load_json(body)["data"][0]["id"]
            if status != 200 or not isinstance(args.model, str) or not args.model:
                raise ValueError
        except (OSError, http.client.HTTPException, KeyError, IndexError, ValueError, TypeError):
            parser.error("model discovery failed, check the port or supply --model")
    streams = (False, True) if args.stream == "both" else (args.stream == "on",)
    with tempfile.TemporaryDirectory(prefix="mg-wave17-api-") as temp:
        binary = Path(temp) / "render"
        compile_renderer(args.source_root, binary)
        report = run_suite(args.model, args.df2, lambda req: render(binary, req),
                           lambda req: request(args.port, args.timeout, req), streams)
    result = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
        print(f"{report['passed']}/{report['total']} passed")
    else:
        print(result, end="")
    return int(report["passed"] != report["total"])


if __name__ == "__main__":
    raise SystemExit(main())
