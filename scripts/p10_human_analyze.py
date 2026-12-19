"""Analyse the P10 human ratings. Usage: python3 p10_human_analyze.py <dir with ratings_*.csv> <KEY_p10_human.json> <out csv>
Endpoint fixed in docs/research/latentsync-p10-human-study-plan.md before any rating was seen. For each configuration, among non-tie votes,
the share preferring the 20-step default, separately for lip sync and for picture quality; 95% bootstrap interval over raters (5000, seed 0).
Controls: the no-difference rate on identical pairs, and agreement on repeated pairs."""
import sys, glob, csv, json, random, statistics as st
d, kf, out = sys.argv[1:4]; random.seed(0)
K = json.load(open(kf))["pairs"]; key = {k["id"]: k for k in K}
R = {}   # rater -> list of (pair, question, choice in {'default','config','tie'}, config)
for f in glob.glob(f"{d}/ratings_*.csv"):
    for r in csv.DictReader(open(f)):
        k = key[r["pair"]]; a = r["answer"]
        if a == "no difference": c = "tie"
        else:
            shown = k["clip1"] if a == "clip 1" else k["clip2"]; c = "default" if shown == "base20" else "config"
        cfg = k["clip2"] if k["clip1"] == "base20" else k["clip1"]
        R.setdefault(r["rater"], []).append((r["pair"], r["question"], c, cfg, k["control"], k["repeat"]))
raters = sorted(R); print(len(raters), "raters")
SMALL = len(raters) < 8   # too few raters to bootstrap over them: report counts and a Wilson interval over pooled votes (votes are not independent)
def wilson(w, n):
    if not n: return None, None
    z = 1.96; p = w / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** .5)
    return round((c - h) / d, 3), round((c + h) / d, 3)
def share(rs, q, cfg):
    n = w = 0
    for r in rs:
        for (_, qq, c, cc, ctl, rep) in R[r]:
            if qq == q and cc == cfg and not ctl and c != "tie": n += 1; w += c == "default"
    return (w / n if n else None), n
rows = []
for q in ("sync", "quality"):
    for cfg in ["s7", "s5", "s3", "combo", "crop20", "ctxcrop20", "crop24"]:
        m, n = share(raters, q, cfg); bs = []
        for _ in range(5000):
            b, nn = share(random.choices(raters, k=len(raters)), q, cfg)
            if b is not None: bs.append(b)
        if SMALL:
            wv = round((m or 0) * n); lo, hi = wilson(wv, n); rows.append(dict(question=q, config=cfg, nontie_votes=n, ties=sum(1 for r in raters for (_, qq, c, cc, ctl, rep) in R[r] if qq == q and cc == cfg and not ctl and c == 'tie'), share_default=None if m is None else round(m, 3), lo=lo, hi=hi)); continue
        bs.sort(); ties = sum(1 for r in raters for (_, qq, c, cc, ctl, rep) in R[r] if qq == q and cc == cfg and not ctl and c == "tie")
        rows.append(dict(question=q, config=cfg, nontie_votes=n, ties=ties, share_default=None if m is None else round(m, 3), lo=round(bs[125], 3) if bs else None, hi=round(bs[4874], 3) if bs else None))
for q in ("sync", "quality"):
    t = [c == "tie" for r in raters for (_, qq, c, cc, ctl, rep) in R[r] if qq == q and ctl]
    rows.append(dict(question=q, config="identical_pairs_tie_rate", nontie_votes=len(t), share_default=round(sum(t) / len(t), 3) if t else None))
w = csv.DictWriter(open(out, "w", newline=""), ["question", "config", "nontie_votes", "ties", "share_default", "lo", "hi"]); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
