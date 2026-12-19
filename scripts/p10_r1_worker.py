"""R1 worker: inject controlled lower-face damage into the default outputs of two models (LatentSync 20 steps, MuseTalk 1.5) and score SyncNet LSE-C/D plus PSNR against the undamaged output.
Runs inside /LatentSync on Modal. Resumable CSV on the volume."""
import os, glob, csv, subprocess, shutil, time, threading
import numpy as np, cv2
from statistics import fmean
os.chdir("/LatentSync")
from eval.syncnet import SyncNetEval
from eval.syncnet_detect import SyncNetDetector
VOL = "/vol/r1"; os.makedirs(VOL, exist_ok=True); WORK = "/tmp/r1"; os.makedirs(WORK, exist_ok=True)
CSV = f"{VOL}/r1_scores.csv"
sn = SyncNetEval(device="cuda"); sn.loadParameters("checkpoints/auxiliary/syncnet_v2.model")
det = SyncNetDetector(device="cuda", detect_results_dir="detect_results")
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True)
CONDS = [("identity", 0), ("lowerblur", 2), ("lowerblur", 4), ("lowerblur", 8), ("lowerblur", 16), ("lowerpix", 2), ("lowerpix", 4), ("lowerpix", 8), ("lowerpix", 16)]
def make(src, fam, lvl, out):
    c = cv2.VideoCapture(src); W = int(c.get(3)); H = int(c.get(4)); c.release(); h2 = (H // 2) // 2 * 2; y = H - h2
    if fam == "identity": fc = "[0:v]null[v]"
    elif fam == "lowerblur": fc = f"[0:v]split[a][b];[b]crop={W}:{h2}:0:{y},gblur=sigma={lvl}[c];[a][c]overlay=0:{y}[v]"
    else: fc = f"[0:v]split[a][b];[b]crop={W}:{h2}:0:{y},scale={W//lvl//2*2}:{h2//lvl//2*2}:flags=bicubic,scale={W}:{h2}:flags=neighbor[c];[a][c]overlay=0:{y}[v]"
    sh(f"ffmpeg -y -loglevel error -i {src} -filter_complex '{fc}' -map '[v]' -map 0:a -c:v libx264 -crf 18 -pix_fmt yuv420p -c:a copy {out}")
def frames(p):
    c = cv2.VideoCapture(p); o = []
    while True:
        ok, f = c.read()
        if not ok: break
        o.append(f)
    return np.stack(o).astype(np.float32)
def psnr(a, b):
    n = min(len(a), len(b)); m = ((a[:n] - b[:n]) ** 2).mean(axis=(1, 2, 3)); return float(np.mean(10 * np.log10(255 ** 2 / np.maximum(m, 1e-9))))
def score(p):
    shutil.rmtree("detect_results", ignore_errors=True)
    try:
        det(video_path=p, min_track=50); cs = []; ds = []
        for v in os.listdir("detect_results/crop"):
            off, dist, conf = sn.evaluate(video_path=os.path.join("detect_results/crop", v), temp_dir="temp"); cs.append(conf); ds.append(dist)
        return fmean(cs), fmean(ds)
    except Exception as e:
        return None, None
ls = {os.path.basename(p)[len("out_base20_"):-4]: p for p in sorted(glob.glob("/ls_set/out_base20_*.mp4"))}
mt = sorted(glob.glob("/mt/v15/*.mp4"))
pairs = []
for cl, p in ls.items():
    m = [q for q in mt if os.path.basename(q).startswith(cl + "_")]
    pairs.append((cl, p, m[0] if m else None))
N = int(os.environ.get("NCLIPS", "48")); done = set()
if os.path.exists(CSV):
    for r in csv.DictReader(open(CSV)): done.add((r["clip"], r["model"], r["family"], r["level"]))
new = not os.path.exists(CSV); fh = open(CSV, "a", newline=""); w = csv.writer(fh)
if new: w.writerow(["clip", "model", "family", "level", "conf", "dist", "psnr_vs_undamaged", "psnr_vs_source"]); fh.flush()
t0 = time.time()
for i, (cl, lp, mp) in enumerate(pairs[:N]):
    for model, src in (("latentsync", lp), ("musetalk", mp)):
        if not src: continue
        ref = frames(f"/ls_set/src_{cl}.mp4") if model == "latentsync" else frames(f"/in/{os.path.basename(src)}")
        ident = None
        for fam, lvl in CONDS:
            if (cl, model, fam, str(lvl)) in done: continue
            out = f"{WORK}/{model}_{fam}_{lvl}.mp4"; make(src, fam, lvl, out)
            if fam == "identity": ident = frames(out) if ident is None else ident
            elif ident is None: ident = frames(src)
            ps = None if fam == "identity" else psnr(frames(out), ident)
            conf, dist = score(out); w.writerow([cl, model, fam, lvl, conf, dist, ps, psnr(frames(out), ref)]); fh.flush(); os.remove(out)
    print("CLIP", i + 1, cl, int(time.time() - t0), flush=True)
    shutil.copy(CSV, CSV + ".bak")
print("R1_DONE", flush=True)
