# Lip-sync damage check

Code and small result files for a study of training-free speed-ups of LatentSync, and of what lip-sync scores (SyncNet LSE-C) miss.

## Quick use
`scripts/p10_damage_check.py output.mp4 reference.mp4` reports lower-half PSNR and a sharpness ratio and flags lower-face damage. It needs ffmpeg and numpy only. The thresholds are simple choices and are not validated against human ratings.

## Contents
| Path | What it is |
|---|---|
| `scripts/p10_damage_check.py` | the check above |
| `scripts/p10_r1_worker.py`, `p10_r1_modal.py`, `p10_musetalk_modal.py` | inject lower-face blur or pixelation into LatentSync and MuseTalk outputs and score SyncNet (runs on Modal, T4) |
| `scripts/p10_r1_calibrate.py` | share of damaged clips that stay within 0.5 LSE-C of the undamaged output |
| `scripts/p10_mech_*.py`, `p10_vsr_kernel.py` | per-clip PSNR and error by band; lip-reading check (Auto-AVSR) |
| `scripts/p10_1_stage2_analyze.py`, `p10_human_analyze.py` | paired analysis and the rater pilot summary |
| `results/p10_r1_scores.csv` | 864 rows: 48 clips x 2 models x 9 conditions |
| `results/p10_r1_calibration.csv` | calibration table |
| `results/p10_mech_psnr.csv`, `results/p10_vsr_text.csv` | per-clip PSNR and lip-reading outputs |

## Not included
The HDTF video clips and rater data are not shared. HDTF has its own terms; get it from its authors. Scripts expect LatentSync, MuseTalk and Auto-AVSR to be installed from their own repositories, under their own licences (the Auto-AVSR weights are research and non-commercial).

## Licence
MIT for the code here.
