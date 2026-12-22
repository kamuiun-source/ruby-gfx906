# tools_same.py CHECK NEW.json RECORDED.json: the replies of a tools.py run against the recorded ones of the last release, request by
# request (same case, temperature, seed, thinking, streaming): calls, text and finish reason equal, and no more failures.
import json, sys
c, A, B = sys.argv[1], json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
K = lambda r: (r["kind"], r["case"], r["temp"], r["seed"], r["think"], r["stream"])
P = {}
for r in B: P.setdefault(K(r), r)
S = [(r, P[K(r)]) for r in A if K(r) in P]
diff = [K(r) for r, p in S if (r["calls"], r["content"], r["finish"]) != (p["calls"], p["content"], p["finish"])]
fa, fb = sum(bool(r["probs"]) for r, _ in S), sum(bool(p["probs"]) for _, p in S)
print("%s %s.same %d of %d replies equal to the previous release's%s" % ("PASS" if S and len(S) > 80 and not diff else "FAIL", c, len(S) - len(diff), len(S), "; first: %s" % (diff[0],) if diff else ""))
print("%s %s.failed %d failed, the previous release %d on the same %d requests" % ("PASS" if S and fa <= fb else "FAIL", c, fa, fb, len(S)))
