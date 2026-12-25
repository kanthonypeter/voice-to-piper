"""Drive one own-recordings voice through a running voice-to-piper app with its web API, as the page does:
create (tick box), upload the zip, start, pause, resume, wait, download. Standard library only.

    python3 tools/drive_own_recordings.py ZIP TIER OUT_DIR [--url http://127.0.0.1:3920] [--pause-after 300]

Writes OUT_DIR/drive.log (one line per step, with times) and OUT_DIR/voice.zip. Exit 0 only if the zip holds the
.onnx, .onnx.json, MODEL_CARD.md, README.txt and test-sentence.wav.
"""
import argparse
import json
import time
import urllib.request
import uuid
import zipfile
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("zip"); p.add_argument("tier"); p.add_argument("out")
p.add_argument("--url", default="http://127.0.0.1:3920")
p.add_argument("--pause-after", type=float, default=300, help="seconds of training before pressing Pause (0: no pause)")
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
logf = (out / "drive.log").open("a")
t0 = time.time()


def log(msg):
    line = "%7.1fs  %s" % (time.time() - t0, msg)
    print(line, flush=True); logf.write(line + "\n"); logf.flush()


def call(method, path, body=None, raw=None, ctype="application/json"):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(a.url + path, data=data, method=method,
                                 headers={"Content-Type": ctype} if data is not None else {})
    with urllib.request.urlopen(req, timeout=600) as r:
        payload = r.read()
        return json.loads(payload) if r.headers.get("content-type", "").startswith("application/json") else payload


def wait(job_id, until, limit):
    last = None
    deadline = time.time() + limit
    while time.time() < deadline:
        t = call("GET", "/api/jobs/" + job_id).get("train") or {}
        now = (t.get("status"), t.get("step"), t.get("done"), t.get("total"))
        if now != last:
            log("train %s" % json.dumps({k: t.get(k) for k in ("status", "step", "done", "total", "eta_seconds", "message")}))
            last = now
        if t.get("status") in until:
            return t
        time.sleep(10)
    raise SystemExit("timed out waiting for %s" % (until,))


for _ in range(120):
    try:
        log("health %s" % json.dumps(call("GET", "/api/health"))); break
    except OSError:
        time.sleep(2)
job = call("POST", "/api/jobs", {"mode": "own", "acknowledged": True, "name": "Sandbox voice (%s)" % a.tier})
jid = job["id"]; log("created %s acknowledged=%s" % (jid, job.get("acknowledged")))
boundary = uuid.uuid4().hex
body = (b"--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"recordings.zip\"\r\n"
        b"Content-Type: application/zip\r\n\r\n" % boundary.encode()) + Path(a.zip).read_bytes() + b"\r\n--%s--\r\n" % boundary.encode()
job = call("POST", "/api/jobs/%s/dataset" % jid, raw=body, ctype="multipart/form-data; boundary=" + boundary)
log("uploaded: dataset=%s approved=%s" % (json.dumps(job.get("dataset")), job.get("approved")))
log("estimate %s" % json.dumps(call("GET", "/api/estimate")))
call("POST", "/api/jobs/%s/train" % jid, {"tier": a.tier}); log("Start pressed (tier %s)" % a.tier)
if a.pause_after:
    wait(jid, ("training",), 7200)
    time.sleep(a.pause_after)
    call("POST", "/api/jobs/%s/cancel" % jid); log("Pause pressed")
    wait(jid, ("cancelled", "error", "done"), 1800)
    call("POST", "/api/jobs/%s/train" % jid, {"tier": a.tier}); log("Resume pressed")
t = wait(jid, ("done", "error"), 6 * 3600)
if t.get("status") != "done":
    raise SystemExit("training failed: %s" % t.get("message"))
zpath = out / "voice.zip"
zpath.write_bytes(call("GET", "/api/jobs/%s/download" % jid))
names = zipfile.ZipFile(zpath).namelist()
for n in names:
    log("zip %s %d" % (n, zipfile.ZipFile(zpath).getinfo(n).file_size))
wanted = (".onnx", ".onnx.json", "MODEL_CARD.md", "README.txt", "test-sentence.wav")
missing = [w for w in wanted if not any(n.endswith(w) for n in names)]
log("download %s" % ("complete" if not missing else "MISSING " + ", ".join(missing)))
raise SystemExit(1 if missing else 0)
