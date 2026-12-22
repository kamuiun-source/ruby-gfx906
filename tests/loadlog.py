#!/usr/bin/env python3
"""tests/loadlog.py SERVERLOG MODELPATH TUNEDIR NAME: layer F, what the server said while it loaded and ran."""
import os, re, sys

log, model, tunedir, name = sys.argv[1:5]


def say(ok, check, detail=""):
    print(("PASS" if ok else "FAIL"), f"F.{name}.{check}", str(detail)[:160], flush=True)


try:
    t = open(log, errors="replace").read()
except OSError:
    say(False, "log", "no server log"); sys.exit()
stem = os.path.basename(model)
stem = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", stem)
stem = re.sub(r"\.gguf$", "", stem)
want = os.path.exists(os.path.join(tunedir, stem + ".tune"))
m = re.search(r"g9: tune (\S+): (\d+) entries", t)
if want:
    say(bool(m) and int(m.group(2)) > 0, "tune-loaded", m.group(0) if m else f"tune/{stem}.tune exists but the server loaded no table")
else:
    say(not m, "tune-none", m.group(0) if m else "no table for this model, none loaded")
say(re.search(r"g9-server: .* on http://", t) is not None, "ready-line", "")
bad = [l for l in t.splitlines() if re.search(r"HIP error|terminate called|Segmentation|Aborted|core dumped|out of memory|std::|exception", l, re.I)]
say(not bad, "no-errors", bad[0] if bad else "")
warn = [l for l in t.splitlines() if re.search(r"warning", l, re.I) and "no --api-key" not in l]
say(not warn, "no-warnings", warn[0] if warn else "")
