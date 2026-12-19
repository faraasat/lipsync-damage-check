"""Paired bootstrap (5000 resamples over clips, seed 0) for the P10.1 stage-2 evaluation.
Reference: base20 rows of results/latentsync/p10_1_stage1_chunk1_eval.csv (same 8 held-out clips)."""
import csv, random, statistics as st, collections
def load(p):
    d = collections.defaultdict(dict)
    for x in csv.DictReader(open(p)):
        if x.get('ok') == 'True':
            d[x['config']][x['clip']] = x
    return d
a = load('results/latentsync/p10_1_stage1_chunk1_eval.csv')
b = load('results/latentsync/p10_1_stage2_sd_eval.csv')
random.seed(0)
def boot(d):
    n = len(d); m = sorted(st.mean(random.choices(d, k=n)) for _ in range(5000))
    return st.mean(d), m[125], m[4875]
def rep(name, rows, ref):
    cl = [c for c in rows if c in ref]
    d = [float(rows[c]['sync_conf']) - float(ref[c]['sync_conf']) for c in cl]
    mm, lo, hi = boot(d)
    f = lambda k: st.mean(float(rows[c][k]) for c in cl)
    print(f"{name:20s} n={len(cl)} dLSE-C {mm:+.2f} [{lo:+.2f},{hi:+.2f}] lower {sum(x<0 for x in d)}/{len(cl)} "
          f"sec {f('sec'):.0f} PSNR {f('psnr_src'):.2f} LPIPS {f('lpips_src'):.4f} peakGB {f('peak_gb'):.1f}")
base = a['base20']
for k in ['base5', 'sd5', 'sd5_combo', 'qual', 'qual_recipe']:
    rep(k, b[k], base)
rep('sd5 vs base5', b['sd5'], b['base5'])
rep('sd5_combo vs base5', b['sd5_combo'], b['base5'])
