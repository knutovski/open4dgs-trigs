"""Choose camera pairs by measured overlap from the log of diag_epipolar.py (not by distance).
Usage: python select_pairs.py <log> <out.json> [max_bad_share=40] [best_per_camera=4]
A pair stays if >= 400 matches are below 2.5 px, at most max_bad_share percent are above, and it is among the best of
one of its two cameras. Cameras with fewer than 3 pairs get their next best ones (>= 150 good matches).
Pass the result to prep-roma-trigs-memory.py as --camera-pairs (comma-separated)."""
import collections, json, re, sys
log, out = sys.argv[1:3]; bad = int(sys.argv[3]) if len(sys.argv) > 3 else 40; top = int(sys.argv[4]) if len(sys.argv) > 4 else 4
P, cams = {}, set()
for l in open(log):
    m = re.match(r"(\w+)-(\w+): ", l)
    if m: cams |= {m[1], m[2]}
    m = re.match(r"(\w+)-(\w+): (\d+) matches .*share >2.5px (\d+)%", l)
    if m: P[m[1], m[2]] = (int(m[3]) * (100 - int(m[4])) / 100, int(m[4]))
ok = {k: v[0] for k, v in P.items() if v[0] >= 400 and v[1] <= bad}; keep = set()
for c in cams: keep |= set(sorted((k for k in ok if c in k), key=ok.get, reverse=True)[:top])
for c in sorted(cams):
    have = [k for k in keep if c in k]
    more = sorted((k for k, v in P.items() if c in k and k not in keep and v[0] >= 150 and v[1] <= 80), key=lambda k: P[k][0], reverse=True)
    keep |= set(more[:max(0, 3 - len(have))])
deg = collections.Counter(c for k in keep for c in k)
json.dump([f"{a}-{b}" for a, b in sorted(keep)], open(out, "w"), indent=0)
print(f"{len(keep)} pairs -> {out}"); print("Pairs per camera:", {c: deg[c] for c in sorted(cams)})
