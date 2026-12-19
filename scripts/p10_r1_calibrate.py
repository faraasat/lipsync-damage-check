"""Calibrate how much lower-face damage a sync score (SyncNet LSE-C) leaves unseen.
Usage: python p10_r1_calibrate.py r1_scores.csv out.csv
For each model/damage level: mean PSNR loss vs source, mean LSE-C change, and the share of
clips whose LSE-C stays within TOL of the undamaged output while PSNR loss is >= MIN_DB."""
import sys, numpy as np, pandas as pd
TOL, MIN_DB = 0.5, 4.0
d = pd.read_csv(sys.argv[1]); rng = np.random.default_rng(0)
rows = []
for m, s in d.groupby('model'):
    base = s[s.family == 'identity'].set_index('clip')
    for (f, l), g in s[s.family != 'identity'].groupby(['family', 'level']):
        g = g.set_index('clip').join(base[['conf', 'psnr_vs_source']], rsuffix='_b')
        dp = g.psnr_vs_source - g.psnr_vs_source_b; dc = g.conf - g.conf_b
        hit = ((dp <= -MIN_DB) & (dc >= -TOL)).values.astype(float)
        bs = [rng.choice(hit, len(hit)).mean() for _ in range(3000)]
        rows.append(dict(model=m, family=f, level=l, d_psnr=dp.mean(), d_lsec=dc.mean(),
                         missed=hit.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
r = pd.DataFrame(rows).round(3); r.to_csv(sys.argv[2], index=False); print(r.to_string(index=False))
