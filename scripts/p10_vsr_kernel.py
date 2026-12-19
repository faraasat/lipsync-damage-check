"""R3 for P10: lip-reading (Auto-AVSR VSR) transcripts of source and generated HDTF-48 videos; WER of each configuration against the source transcript.
Mouth crop is a fixed box from the non-black face region of the source frame (same box for every configuration of a clip). Kaggle CPU, internet on."""
import os, sys, glob, csv, subprocess, numpy as np, cv2, torch, collections
os.chdir("/kaggle/working")
def sh(c): print(c, flush=True); subprocess.run(c, shell=True, check=True)
sh("pip -q install gdown pytorch_lightning sentencepiece 2>&1 | tail -1")
if not os.path.isdir("auto_avsr"): sh("git clone -q https://github.com/mpc001/auto_avsr")
if not os.path.exists("vsr.pth"): sh("gdown -q 1shcWXUK2iauRhW9NbwCc25FjU1CoMm8i -O vsr.pth")
sys.path.insert(0, "/kaggle/working/auto_avsr"); os.chdir("/kaggle/working/auto_avsr")
import argparse
from lightning import ModelModule
from datamodule.transforms import VideoTransform
torch.set_num_threads(4)
args = argparse.Namespace(modality="video", ctc_weight=0.1)
mm = ModelModule(args); mm.model.load_state_dict(torch.load("/kaggle/working/vsr.pth", map_location="cpu")); mm.eval()
tt = mm.text_transform; vt = VideoTransform("test")
hits = glob.glob("/kaggle/input/**/src_*.mp4", recursive=True); V = os.path.dirname(hits[0])
CFG = ["src", "base20", "s7", "s5", "combo", "crop20", "ctxcrop20", "crop24"]
def frames(p):
    c = cv2.VideoCapture(p); out = []
    while True:
        ok, f = c.read()
        if not ok: break
        out.append(f[:, :, ::-1])
    return np.stack(out)
@torch.no_grad()
def read(path, box):
    f = frames(path); x0, y0, x1, y1 = box
    crops = np.stack([cv2.resize(fr[y0:y1, x0:x1], (96, 96), interpolation=cv2.INTER_AREA) for fr in f])
    v = vt(torch.tensor(crops).permute(0, 3, 1, 2).float())
    enc = mm.model.frontend(v.unsqueeze(0)); enc = mm.model.proj_encoder(enc); enc, _ = mm.model.encoder(enc, None)
    ids = mm.model.ctc.argmax(enc).squeeze(0).tolist(); out = []; prev = -1
    for i in ids:
        if i != prev and i != 0: out.append(i)
        prev = i
    return tt.post_process(torch.tensor(out)).lower() if out else ""
def wer(ref, hyp):
    import torchaudio; r = ref.split(); h = hyp.split()
    return torchaudio.functional.edit_distance(r, h) / max(len(r), 1)
clips = sorted(os.path.basename(p)[4:-4] for p in glob.glob(f"{V}/src_*.mp4"))
N = int(os.environ.get("NCLIPS", "48")); rows = []
for i, cl in enumerate(clips[:N]):
    s = frames(f"{V}/src_{cl}.mp4")[20]; ys, xs = np.where(s.max(2) > 15)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); h = y1 - y0
    cx, cy, half = (x0 + x1) // 2, int(y0 + 0.59 * h), 75
    box = (cx - half, cy - half, cx + half, cy + half)
    for cfg in CFG:
        p = f"{V}/src_{cl}.mp4" if cfg == "src" else f"{V}/out_{cfg}_{cl}.mp4"
        if os.path.exists(p): rows.append((cl, cfg, read(p, box)))
    print(i + 1, cl, flush=True)
    with open("/kaggle/working/p10_vsr_text.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["clip", "config", "text"]); w.writerows(rows)
T = collections.defaultdict(dict)
for cl, cfg, t in rows: T[cfg][cl] = t
for cfg in CFG[1:]:
    ws = [wer(T["src"][c], T[cfg][c]) for c in T[cfg] if c in T["src"]]; wb = [wer(T["base20"][c], T[cfg][c]) for c in T[cfg] if c in T["base20"]]
    print(cfg, "n", len(ws), "WER vs src %.3f  vs base20 %.3f" % (np.mean(ws), np.mean(wb)))
