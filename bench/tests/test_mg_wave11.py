import json
import unittest
from unittest.mock import patch

from tools.mg_wave11 import digest, source, stream, validate


class TestWave11(unittest.TestCase):
    def test_edit_and_cache_checks(self):
        self.assertEqual(source(610, 0).replace("7259;", "7260;"), source(610, 1))
        row = dict(case="edit", prompt_sha=digest(source(610, 1)), output_sha=digest("7260"),
                   tokens=7422, cached=4224, generated=64, stop="stop")
        validate(row, 610, 1, dict(row, cached=128))
        for change in (dict(case="cold"), dict(cached=65), dict(cached=True), dict(cached=-64),
                       dict(cached=7424), dict(output_sha=digest("7259")), dict(stop="length")):
            with self.assertRaises(ValueError):
                validate(dict(row, **change), 610, 1)
        with self.assertRaises(ValueError):
            validate(row, 610, 1, dict(row, generated=63))

    @patch("tools.mg_wave11.http.client.HTTPConnection")
    def test_stream_requires_visible_content_and_done(self, http):
        response = http.return_value.getresponse.return_value
        response.status = 200

        def event(delta, **extra):
            return b"data: " + json.dumps(dict(choices=[dict(delta=delta)], **extra)).encode()

        first = event({"reasoning": "skip"})
        last = b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":' \
               b'{"prompt_tokens":100,"completion_tokens":12,"prompt_tokens_details":{"cached_tokens":64}}}'
        done = b"data: [DONE]"
        for rows in ([first, last, done], [event({"content": "1"}), last]):
            response.__iter__.return_value = rows
            with self.assertRaises(ValueError):
                stream(1234, "prompt")
        response.__iter__.return_value = [first, event({"content": "1"}), event({"content": "2"}), last, done]
        row = stream(1234, "prompt")
        self.assertEqual(row["output_sha"], digest("12"))
        self.assertEqual(row["cached"], 64)
        self.assertLessEqual(row["ttft"], row["total"])
