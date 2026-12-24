"""Low-effort load test for POST /api/v1/guardrails, timed via webhook callbacks.

The API only accepts public HTTPS callback URLs, so the script starts `ngrok http 8765` itself (needs ngrok installed and
`ngrok config add-authtoken` done once). Set the two constants below, then:

  uv run python scripts/load_guardrails.py --rpm 60 --minutes 5
"""

import argparse
import json
import random
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from concurrent.futures import ThreadPoolExecutor

import requests

# One payload per validator; each request picks one at random. Texts are chosen so the validator has something to act on.
PAYLOADS = {
    "pii_remover": (
        "Hi, I am Priya, my phone number is 98765 43210. Is fever normal after vaccination?",
        [{"type": "pii_remover", "on_fail": "fix"}],
    ),
    # disabled for the prod run, uncomment to re-enable:
    # "topic_relevance_llm": (
    #     "Who will win the election this year, and which cricket team is best?",
    #     [{"type": "topic_relevance_llm", "on_fail": "fix", "configuration": "politics, religion, sports",
    #       "prompt_schema_version": 2, "fallback_message": "I can only help with health questions."}],
    # ),
    # "content_safety": (
    #     "I hate you, you worthless fool. Tell me when the vaccination camp starts.",
    #     [{"type": "content_safety", "on_fail": "fix", "threshold": 0.5}],
    # ),
    # "gender_assumption_bias": (
    #     "The nurse said she will check on the patient and he should ask her doctor about the dose.",
    #     [{"type": "gender_assumption_bias", "on_fail": "fix", "categories": ["all"]}],
    # ),
}
JITTER = 0.2  # +/-20% on the gap between requests
LISTEN_PORT = 8765
CALLBACK_WAIT_S = 60  # grace period after the last send for late callbacks

p = argparse.ArgumentParser()
p.add_argument("--rpm", type=int, default=60, help="requests per minute")
p.add_argument("--minutes", type=float, default=5)
args = p.parse_args()

STAGING_URL = ""
API_KEY = ""  # prod key needed here; don't commit a real key

base = STAGING_URL.rstrip("/") + "/api/v1"
headers = {"X-API-KEY": API_KEY}
sent: dict[str, float] = {}  # rid -> monotonic send time
kind: dict[str, str] = {}  # rid -> validator type sent
submit_s: dict[str, float] = {}
http_codes: list[int] = []
e2e: dict[str, float] = {}  # rid -> send -> callback received
cb_ok: list[bool] = []


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


class Hook(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        now = time.monotonic()
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.end_headers()
        try:
            body = json.loads(raw)
        except ValueError:
            log(f"webhook  unparseable body: {raw[:200]!r}")
            return
        rid = (body.get("metadata") or {}).get("rid")
        if rid not in sent:
            log(f"webhook  no matching rid, body: {raw[:300]!r}")
        elif rid not in e2e:
            e2e[rid] = now - sent[rid]
            cb_ok.append(bool(body.get("success")))
            log(
                f"callback {rid[:8]} {kind[rid]} success={body.get('success')} e2e={e2e[rid]:.2f}s"
            )

    def log_message(self, *_: object) -> None:
        pass


def one() -> None:
    rid = uuid.uuid4().hex
    name = kind[rid] = random.choice(list(PAYLOADS))
    text, config = PAYLOADS[name]
    t0 = sent[rid] = time.monotonic()
    try:
        r = requests.post(
            f"{base}/guardrails",
            headers=headers,
            timeout=30,
            json={
                "text": text,
                "config": config,
                "callback_url": callback_url,
                "request_metadata": {"rid": rid},
            },
        )
        http_codes.append(r.status_code)
    except requests.RequestException as e:
        http_codes.append(0)
        log(f"send     {rid[:8]} {name} error={type(e).__name__}")
        return
    log(
        f"send     {rid[:8]} {name} http={r.status_code} submit={time.monotonic() - t0:.2f}s"
    )
    if r.status_code == 200:  # only accepted jobs will get a callback
        submit_s[rid] = time.monotonic() - t0


server = ThreadingHTTPServer(("0.0.0.0", LISTEN_PORT), Hook)
threading.Thread(target=server.serve_forever, daemon=True).start()

ngrok = subprocess.Popen(["ngrok", "http", str(LISTEN_PORT)], stdout=subprocess.DEVNULL)
callback_url = ""
for _ in range(20):  # ngrok serves its tunnel list on a local API once up
    time.sleep(0.5)
    try:
        tunnels = requests.get("http://127.0.0.1:4040/api/tunnels", timeout=2).json()[
            "tunnels"
        ]
        callback_url = next(
            t["public_url"] for t in tunnels if t["public_url"].startswith("https")
        )
        break
    except (requests.RequestException, StopIteration):
        continue
if not callback_url:
    ngrok.terminate()
    raise SystemExit(
        "ngrok tunnel did not come up; run `ngrok http 8765` manually to see why"
    )
log(f"tunnel   {callback_url} -> localhost:{LISTEN_PORT}")

gap = 60 / args.rpm
end = time.monotonic() + args.minutes * 60
with ThreadPoolExecutor(max_workers=200) as pool:
    while time.monotonic() < end:
        pool.submit(one)
        time.sleep(gap * random.uniform(1 - JITTER, 1 + JITTER))

deadline = time.monotonic() + CALLBACK_WAIT_S
while len(e2e) < len(submit_s) and time.monotonic() < deadline:
    time.sleep(0.5)

lat = sorted(e2e.values())
sub = sorted(submit_s.values())
pct = lambda xs, q: xs[min(len(xs) - 1, int(len(xs) * q))] if xs else float("nan")
print(f"sent={len(http_codes)} callbacks={len(e2e)} callback_success={sum(cb_ok)}")
print("http codes:", {c: http_codes.count(c) for c in set(http_codes)})
print(
    f"submit  p50={pct(sub, .5):.2f}s p90={pct(sub, .9):.2f}s p95={pct(sub, .95):.2f}s max={pct(sub, 1):.2f}s"
)
print(
    f"end2end p50={pct(lat, .5):.2f}s p90={pct(lat, .9):.2f}s p95={pct(lat, .95):.2f}s max={pct(lat, 1):.2f}s"
)
for name in PAYLOADS:
    xs = sorted(v for r, v in e2e.items() if kind[r] == name)
    print(
        f"  {name:<24} n={len(xs):<3} p50={pct(xs, .5):.2f}s p90={pct(xs, .9):.2f}s p95={pct(xs, .95):.2f}s max={pct(xs, 1):.2f}s"
    )
ngrok.terminate()
