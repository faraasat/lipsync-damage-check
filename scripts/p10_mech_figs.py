"""R5 figures for P10 from the Kaggle outputs. Usage: .venv/bin/python p10_mech_figs.py <dir with p10_mech_*.csv/.npz> <out dir>"""
import sys, csv, collections, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d, out = sys.argv[1:3]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
by = collections.defaultdict(dict)
for r in csv.DictReader(open(f"{d}/p10_mech_psnr.csv")): by[r["config"]][r["clip"]] = float(r["psnr_src"])
P = np.load(f"{d}/p10_mech_profiles.npz")
cfgs = [("s7", "7 steps", "#1f6f8b"), ("s5", "5 steps", "#1f6f8b"), ("combo", "recipe (crop 16)", "#6a994e"), ("crop20", "crop 20", "#b5482a"), ("ctxcrop20", "delayed 20", "#8a6bbe"), ("crop24", "crop 24", "#b5482a")]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7))
for i, (k, l, c) in enumerate(cfgs):
    v = np.array([by[k][cl] - by["base20"][cl] for cl in by[k]]); x = i + np.random.RandomState(0).uniform(-.18, .18, len(v))
    a.scatter(x, v, s=5, color=c, alpha=.6); a.hlines(v.mean(), i - .3, i + .3, color="k", lw=1)
a.axhline(0, color="#999", lw=.6); a.set_xticks(range(len(cfgs))); a.set_xticklabels([l for _, l, _ in cfgs], rotation=35, ha="right", fontsize=7); a.set_ylabel("PSNR change vs 20 steps (dB)")
for k, l, c in [("base20", "20 steps", "#444"), ("combo", "crop 16", "#6a994e"), ("crop20", "crop 20", "#b5482a"), ("crop24", "crop 24", "#7a2a10")]:
    b.plot(range(64), P[f"rowmse_{k}"], color=c, label=l, lw=1.2)
b.set_yscale("log"); b.set_xlabel("frame row band (64 bands of the 640-pixel frame)"); b.set_ylabel("mean squared error vs source"); b.legend(fontsize=6.5, frameon=False)
fig.tight_layout(); fig.savefig(f"{out}/fig_mech.png", dpi=200); 
for k in ("base20", "combo", "crop20", "crop24", "ctxcrop20"):
    r = P[f"rowmse_{k}"]; print(k, "rows<16 %.1f  16-19 %.1f  20-23 %.1f  >=24 %.1f" % (r[:16].mean(), r[16:20].mean(), r[20:24].mean(), r[24:].mean()))
