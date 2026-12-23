import json
import unittest

from tools import mg_wave17_api as api


CALL = {"id": "private-call-id", "type": "function", "function": {
    "name": "get_weather", "arguments": '{"location":"Melbourne"}'}}
USAGE = {"prompt_tokens": 50, "completion_tokens": 7}


def event(delta, finish=None):
    frame = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if finish:
        frame["usage"] = USAGE
    return b"data: " + api.encoded(frame) + b"\n\n"


DONE = b"data: [DONE]\n\n"


def reply(msg, stream=False, finish="stop"):
    if stream:
        if msg.get("tool_calls"):
            fn = CALL["function"]
            return (event({"tool_calls": [{"index": 0, "id": CALL["id"], "type": "function",
                                          "function": {"name": fn["name"], "arguments": '{"location":'}}]})
                    + event({"tool_calls": [{"index": 0, "function": {"arguments": '"Melbourne"}'}}]})
                    + event({}, finish) + DONE)
        return event(msg) + event({}, finish) + DONE
    return api.encoded({"choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                        "usage": USAGE})


def answer(req):
    stream = req["stream"]
    if req.get("tool_choice") == "required":
        return 200, reply({"content": None, "tool_calls": [CALL]}, stream, "tool_calls")
    if req.get("tool_choice") == "none":
        return 200, reply({"content": "27"}, stream)
    if "response_format" in req:
        return 200, reply({"content": '{"status":"ok","count":3}'}, stream)
    if req["max_tokens"] == 512:
        return 200, reply({"content": "391", "reasoning": "private-reasoning"}, stream)
    return 200, reply({"content": "ready"}, stream)


def prompt(req):
    # Synthetic template text only. The C++ renderer has separate host tests.
    text = "private-prompt"
    if req.get("tools"):
        text += ('<atem:invoke name="example_tool_name_1.example_function_name_1">'
                 '<atem:invoke name="get_weather"><tool_output name="get_weather">"temp_c":27')
    if "response_format" in req:
        text += 'following json schema: "count"'
    text += "Reasoning strength: 32." if req["max_tokens"] == 512 and len(req) == 5 else "Reasoning strength: 8."
    text += "<|start|>assistant"
    if req["max_tokens"] <= 128:
        text += " to=user<|message|>"
    return text.encode()


class Wave17ApiTests(unittest.TestCase):
    def test_matrix_and_privacy(self):
        sent = []

        def post(req):
            sent.append(req)
            return answer(req)

        report = api.run_suite("private-model", "off", prompt, post)
        self.assertEqual(report["passed"], 18)
        self.assertEqual(len(sent), 18)
        for req in (sent[1], sent[10]):
            self.assertEqual(req["messages"][1]["tool_calls"], [CALL])
            self.assertEqual(req["messages"][2]["tool_call_id"], CALL["id"])
        self.assertTrue(all(all(pair.values()) for pair in report["stream_matches"].values()))
        for secret in ("private-", "Melbourne", "get_weather", "ready", "17 * 23"):
            self.assertNotIn(secret, json.dumps(report))

    def test_invalid_call_blocks_only_its_continuation(self):
        def bad(req):
            if req.get("tool_choice") == "required":
                return 200, reply({"tool_calls": [dict(CALL, id="")]}, finish="tool_calls")
            return answer(req)

        results = api.run_suite("m", "on", prompt, bad, (False,))
        self.assertEqual(results["passed"], 7)
        self.assertFalse(results["rows"][0]["checks"]["tool_id_ok"])
        self.assertEqual(results["rows"][1]["failures"], ["required_call_missing"])
        for calls in ([], [CALL, CALL], [dict(CALL, function={"name": "other", "arguments": "{}"})],
                      [dict(CALL, function={"name": "get_weather", "arguments": "{"})]):
            self.assertFalse(all(api.tool_checks(calls).values()))

    def test_json_syntax_and_schema_are_distinct(self):
        for invalid in ("{", '{"count":NaN}', '{"count":1,"count":2}'):
            self.assertFalse(api.schema_checks(invalid)["json_syntax_ok"])
        for wrong in ('{}', '{"status":"ok","count":true}', '{"status":"ok","count":3,"x":0}'):
            checks = api.schema_checks(wrong)
            self.assertTrue(checks["json_syntax_ok"])
            self.assertFalse(checks["schema_ok"])
        checks = api.schema_checks('{"status":"ok","count":4}')
        self.assertTrue(checks["schema_ok"])
        self.assertFalse(checks["answer_ok"])

    def test_sse_protocol_and_duplicates(self):
        delta = event({"content": "ready"})
        finish = event({}, "stop")
        for broken in (delta + finish, delta + DONE, delta + finish + finish + DONE,
                       delta + finish + delta + DONE, delta + finish + DONE + DONE):
            with self.assertRaises(api.InvalidReply):
                api.parse_response(broken, True)
        _, _, _, duplicate = api.parse_response(delta + delta + finish + DONE, True)
        self.assertTrue(duplicate)
        _, _, _, duplicate = api.parse_response((event({"content": "re"}) + event({"content": "ady"}))
                                                * 2 + finish + DONE, True)
        self.assertTrue(duplicate)

    def test_disabled_reasoning_and_nonempty_visible_content(self):
        for msg in ({"content": " "}, {"content": "ready", "reasoning_content": "private"},
                    {"content": "<think>private</think>ready"}, {"content": "ready", "tool_calls": [CALL]}):
            checks, _ = api.inspect_message("off", msg, "stop", False)
            self.assertFalse(all(checks.values()))

    def test_error_stages_and_redaction(self):
        req = api.fixture("disabled", "m", False)
        for status, raw, code in ((200, b"private-body", "parser:invalid_message"),
                                  (503, b"private-body", "http"),
                                  (200, reply({"content": "private-output"}, finish="length"), "generation_budget")):
            row, _ = api.probe("disabled", req, lambda _: b"bad", lambda _: (status, raw))
            self.assertEqual(row["failures"], ["template", code])
            self.assertNotIn("private", json.dumps(row))
