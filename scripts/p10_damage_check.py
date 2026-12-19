"""Flag lower-face damage that a sync score would not show.
Usage: python p10_damage_check.py output.mp4 reference.mp4 [--min-db 4]
Reports lower-half PSNR against the reference video and a sharpness ratio (Laplacian variance,
output / reference). Needs ffmpeg and numpy. A clip is flagged when the lower-half PSNR is low
or the sharpness ratio is below 0.7. Pair it with LSE-C: results/latentsync/p10x/p10_r1_calibration.csv
shows damage of 4-10 dB often leaves LSE-C within 0.5 of the undamaged output."""
import sys, subprocess, numpy as np
def frames(p, size=256):
    c = ['ffmpeg', '-v', 'error', '-i', p, '-vf', f'scale={size}:{size}', '-f', 'rawvideo', '-pix_fmt', 'gray', '-']
    a = np.frombuffer(subprocess.run(c, capture_output=True, check=True).stdout, np.uint8)
    return a.reshape(-1, size, size).astype(np.float64)
def lap_var(x):
    l = x[:, 1:-1, 1:-1] * -4 + x[:, :-2, 1:-1] + x[:, 2:, 1:-1] + x[:, 1:-1, :-2] + x[:, 1:-1, 2:]
    return l.var()
def check(out, ref, min_db=4.0):
    a, b = frames(out), frames(ref); n = min(len(a), len(b)); a, b = a[:n, 128:], b[:n, 128:]
    mse = ((a - b) ** 2).mean(); psnr = 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    sharp = lap_var(a) / lap_var(b)
    return psnr, sharp, bool(sharp < 0.7 or psnr < 20)
if __name__ == '__main__':
    p, s, f = check(sys.argv[1], sys.argv[2])
    print(f'lower-half PSNR {p:.1f} dB, sharpness ratio {s:.2f}, flag={"DAMAGE" if f else "ok"}')
