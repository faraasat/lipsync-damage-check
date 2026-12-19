"""R5 for P10: per-clip PSNR against the source, error by latent row band and vertical-gradient error profile, for the saved HDTF-48 videos.
Runs as a Kaggle CPU notebook with the dataset p10-extra-data mounted (vids/, in/). Writes CSV and NPZ to /kaggle/working."""
import os, glob, csv, numpy as np, cv2
hits = glob.glob("/kaggle/input/**/src_*.mp4", recursive=True)
print("found", len(hits), flush=True)
if not hits: print(os.popen("ls -R /kaggle/input | head -30").read()); raise SystemExit(1)
V = os.path.dirname(hits[0])
CFG = ["base20", "combo", "crop20", "crop24", "ctxcrop20", "ctxcrop24", "s3", "s4", "s5", "s7"]
clips = sorted(os.path.basename(p)[len("src_"):-4] for p in glob.glob(f"{V}/src_*.mp4"))
def frames(p):
    c = cv2.VideoCapture(p); out = []
    while True:
        ok, f = c.read()
        if not ok: break
        out.append(f)
    return np.stack(out).astype(np.float32)
rows = []; prof = {c: [] for c in CFG}; grad = {c: [] for c in CFG}
for i, cl in enumerate(clips):
    src = frames(f"{V}/src_{cl}.mp4")
    for cfg in CFG:
        p = f"{V}/out_{cfg}_{cl}.mp4"
        if not os.path.exists(p): continue
        o = frames(p); n = min(len(o), len(src)); o, s = o[:n], src[:n]
        if o.shape[1:] != s.shape[1:]: continue
        d = o - s; mse = (d ** 2).mean(axis=(1, 2, 3))
        psnr = float(np.mean(10 * np.log10(255 ** 2 / np.maximum(mse, 1e-9))))
        rows.append((cl, cfg, psnr))
        h = d.shape[1]; band = h // 64
        prof[cfg].append((d[:, :band * 64] ** 2).mean(axis=(0, 2, 3)).reshape(64, band).mean(1))
        gd = np.abs(np.diff(o, axis=1) - np.diff(s, axis=1)).mean(axis=(0, 2, 3)); grad[cfg].append(gd)
    print(i + 1, cl, flush=True)
with open("/kaggle/working/p10_mech_psnr.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["clip", "config", "psnr_src"]); w.writerows(rows)
np.savez("/kaggle/working/p10_mech_profiles.npz", **{f"rowmse_{c}": np.mean(prof[c], 0) for c in CFG if prof[c]}, **{f"graderr_{c}": np.mean(grad[c], 0) for c in CFG if grad[c]})
import collections
by = collections.defaultdict(dict)
for cl, cfg, ps in rows: by[cfg][cl] = ps
for cfg in CFG:
    if cfg == "base20" or cfg not in by: continue
    dd = [by[cfg][c] - by["base20"][c] for c in by[cfg] if c in by["base20"]]
    print(cfg, "n", len(dd), "mean dPSNR vs base20", round(float(np.mean(dd)), 3))
