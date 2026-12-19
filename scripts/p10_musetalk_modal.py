"""R1 generation on Modal: MuseTalk 1.5 on the HDTF-48 source clips (video and audio from the same clip). T4, hard timeout.
Run: modal run --profile second scripts/latentsync/p10_musetalk_modal.py --n 2
Outputs are written to the Modal volume p10-mt-out and fetched with `modal volume get`."""
import modal, os
app = modal.App("p10-musetalk")
vol = modal.Volume.from_name("p10-mt-out", create_if_missing=True)
CLIPS = os.path.expanduser("~/research-store/latentsync/p10_extra/data/in")
def weights():
    import subprocess, os
    os.chdir("/MuseTalk"); os.makedirs("models/face-parse-bisent", exist_ok=True)
    from huggingface_hub import snapshot_download, hf_hub_download
    snapshot_download("TMElyralab/MuseTalk", local_dir="models", allow_patterns=["musetalkV15/*", "musetalk/*"])
    snapshot_download("stabilityai/sd-vae-ft-mse", local_dir="models/sd-vae", allow_patterns=["config.json", "diffusion_pytorch_model.bin"])
    snapshot_download("openai/whisper-tiny", local_dir="models/whisper", allow_patterns=["config.json", "pytorch_model.bin", "preprocessor_config.json"])
    snapshot_download("yzd-v/DWPose", local_dir="models/dwpose", allow_patterns=["dw-ll_ucoco_384.pth"])
    snapshot_download("ByteDance/LatentSync", local_dir="models/syncnet", allow_patterns=["latentsync_syncnet.pt"])
    import gdown; gdown.download(id="154JgKpzCPW82qINcVieuPH3fZ2e0P812", output="models/face-parse-bisent/79999_iter.pth", quiet=True)
    subprocess.run("curl -sL https://download.pytorch.org/models/resnet18-5c106cde.pth -o models/face-parse-bisent/resnet18-5c106cde.pth", shell=True, check=True)
img = (modal.Image.debian_slim(python_version="3.10").apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "curl")
    .pip_install("torch==2.0.1", "torchvision==0.15.2", "torchaudio==2.0.2", index_url="https://download.pytorch.org/whl/cu118")
    .run_commands("git clone -q https://github.com/TMElyralab/MuseTalk /MuseTalk")
    .pip_install("numpy<2", "diffusers==0.30.2", "accelerate==0.28.0", "opencv-python==4.9.0.80", "soundfile==0.12.1", "transformers==4.39.2", "huggingface_hub==0.25.2", "librosa==0.11.0", "einops==0.8.1", "gdown", "requests", "imageio[ffmpeg]", "omegaconf", "ffmpeg-python", "moviepy", "openmim", "setuptools", "wheel", "mmengine")
    .pip_install("mmcv==2.0.1", find_links="https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/index.html")
    .pip_install("mmdet==3.1.0", "mmpose==1.1.0")
    .run_function(weights)
    .add_local_dir(CLIPS, "/clips"))
@app.function(image=img, gpu="T4", timeout=6000, volumes={"/out": vol})
def gen(names):
    import subprocess, os, time
    os.chdir("/MuseTalk"); t0 = time.time(); done = []
    for nm in names:
        v = f"/clips/{nm}.mp4"; os.makedirs("data", exist_ok=True)
        open("data/cfg.yaml", "w").write(f'task_0:\n  video_path: "{v}"\n  audio_path: "{v}"\n  result_name: "{nm}.mp4"\n')
        r = subprocess.run(f"python -m scripts.inference --inference_config data/cfg.yaml --result_dir /out --unet_model_path models/musetalkV15/unet.pth --unet_config models/musetalkV15/musetalk.json --version v15 --whisper_dir models/whisper", shell=True, text=True, capture_output=True)
        print(nm, "rc", r.returncode, int(time.time() - t0), (r.stdout + r.stderr)[-600:] if r.returncode else "", flush=True)
        if r.returncode == 0: done.append(nm)
        vol.commit()
    return done
@app.local_entrypoint()
def main(n: int = 2):
    names = sorted(f[:-4] for f in os.listdir(CLIPS) if f.endswith(".mp4"))[:n]
    print(gen.remote(names))
