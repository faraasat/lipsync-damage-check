"""R1 scoring on Modal (T4). Needs the MuseTalk outputs in volume p10-mt-out (from p10_musetalk_modal.py).
  modal run --profile second scripts/latentsync/p10_r1_modal.py --n 2     # smoke test
  modal run --profile second scripts/latentsync/p10_r1_modal.py --n 48
Fetch: modal volume get --profile second p10-r1-out r1/r1_scores.csv <dest>"""
import modal, os
here = os.path.dirname(os.path.abspath(__file__))
LS = os.path.expanduser("~/research-store/latentsync/p10_extra/ls_set")
IN = os.path.expanduser("~/research-store/latentsync/p10_extra/data/in")
def prep():
    from huggingface_hub import snapshot_download
    snapshot_download("ByteDance/LatentSync-1.6", local_dir="/LatentSync/checkpoints", allow_patterns=["auxiliary/*"])
img = (modal.Image.debian_slim(python_version="3.10").apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", index_url="https://download.pytorch.org/whl/cu121")
    .pip_install("numpy==1.26.4", "opencv-python==4.9.0.80", "einops==0.7.0", "eva-decord", "matplotlib", "imageio==2.31.1", "imageio-ffmpeg==0.5.1", "scenedetect==0.6.1", "python_speech_features==0.6", "scipy", "huggingface_hub==0.30.2", "ffmpeg-python==0.2.0", "librosa==0.10.1")
    .run_commands("git clone -q --depth 1 https://github.com/bytedance/LatentSync /LatentSync")
    .run_function(prep)
    .add_local_file(os.path.join(here, "p10_r1_worker.py"), "/root/worker.py")
    .add_local_dir(LS, "/ls_set").add_local_dir(IN, "/in"))
app = modal.App("p10-r1-score")
mtv = modal.Volume.from_name("p10-mt-out"); outv = modal.Volume.from_name("p10-r1-out", create_if_missing=True)
@app.function(image=img, gpu="T4", timeout=9000, volumes={"/mt": mtv, "/vol": outv})
def run(n: int):
    import subprocess, threading
    stop = threading.Event()
    def saver():
        while not stop.wait(120):
            try: outv.commit()
            except Exception: pass
    threading.Thread(target=saver, daemon=True).start()
    r = subprocess.run(["python", "/root/worker.py"], env={**os.environ, "NCLIPS": str(n), "PYTHONPATH": "/LatentSync"}, capture_output=True, text=True)
    stop.set(); outv.commit(); print(r.stdout[-2000:], r.stderr[-2500:])
    p = "/vol/r1/r1_scores.csv"; return open(p).read() if os.path.exists(p) else ""
@app.local_entrypoint()
def main(n: int = 2):
    t = run.remote(n); print(t.count("\n") - 1, "rows"); print("\n".join(t.splitlines()[:6]))
