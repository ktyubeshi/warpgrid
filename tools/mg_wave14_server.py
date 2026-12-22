"""Run the Wave 14 B6 smoke test against a local single-slot Adaptive server."""
import argparse
import hashlib
import http.client
import json

if __package__:
    from .mg_wave9 import prompt
else:
    from mg_wave9 import prompt


def request(port, case, temperature=0, cancel=False):
    body = json.dumps(dict(model="Muse-Glimmer-1.5", temperature=temperature, max_tokens=128,
                           messages=[dict(role="user", content=prompt(case))],
                           stream=True, reasoning_effort="low"))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.status)
        parts = []
        usage = None
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line[6:].strip() == b"[DONE]":
                break
            event = json.loads(line[6:])
            if cancel:
                print(json.dumps(dict(case=case, disconnected=True)))
                return
            choice = event["choices"][0]
            parts.extend(choice["delta"].get(k) or "" for k in ("reasoning_content", "content"))
            if event.get("usage"):
                usage = event["usage"]
        else:
            raise ValueError("truncated stream")
        if not usage or not any(parts) or cancel:
            raise ValueError("missing content, usage or cancellation")
        digest = hashlib.sha256("".join(parts).encode()).hexdigest()
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        print(json.dumps(dict(case=case, temperature=temperature, cached=cached,
                              generated=usage["completion_tokens"], digest=digest)))
        return digest, cached
    finally:
        conn.close()


def run(port):
    cold, miss = request(port, "copy")
    warm, hit = request(port, "copy")
    request(port, "edit", 0.35)
    request(port, "story", cancel=True)
    reused, _ = request(port, "copy")
    if not cold == warm == reused or hit <= miss:
        raise ValueError("output changed or cache hit not demonstrated, start with an empty server")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18761)
    run(parser.parse_args().port)
