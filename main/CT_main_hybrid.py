"""
CT_main_hybrid.py
-----------------
Stage 2 of the hybrid pipeline for CT images.
Takes the anisotropic-filtered CT images from CT_Filtered_Images/
and applies DnCNN to sharpen and remove residual noise.

Pipeline:
    INPUT_CT/<level>/  →  [Anisotropic, CT_anisotropic_combined.py]
                       →  CT_Filtered_Images/<level>/
                       →  [DnCNN, this script]
                       →  CT_Enhanced_Images/<level>/

Key differences from PET:
  - Uses CT-specific weights (dncnn_CT_best.pth)
  - TTA (test-time augmentation) enabled for better sharpness
  - Metrics computed at every stage: noisy → filtered → enhanced
"""

import sys
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import pandas as pd

# ── Project root ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "dncnn"))

from CT_dncnn_model import DnCNN, get_device

# ── Paths ─────────────────────────────────────────────────────────────────────
class_name = "squamouscellcarcinoma"   # update if your CT subfolder differs

FILTERED_ROOT  = PROJECT_ROOT / "OUTPUT" / "CT_Filtered_Images"   # Stage 1 output
ENHANCED_ROOT  = PROJECT_ROOT / "OUTPUT" / "CT_Enhanced_Images"   # Stage 2 output
ORIGINAL_ROOT  = PROJECT_ROOT / "Noise_Model" / "Images" / "CT" / "CT" / class_name
WEIGHTS_PATH   = PROJECT_ROOT / "Noise_Model" / "weights" / "dncnn_CT_best.pth"

ENHANCED_ROOT.mkdir(parents=True, exist_ok=True)

NOISE_LEVELS = ["5%", "10%", "15%", "20%", "25%", "30%"]
IMG_EXTS     = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def collect_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)

def find_original(filename: str) -> Path | None:
    matches = [p for p in ORIGINAL_ROOT.rglob(filename) if p.is_file()]
    return matches[0] if matches else None

def compute_metrics(ref: np.ndarray, test: np.ndarray):
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    if ref.shape != test.shape:
        test = cv2.resize(test, (ref.shape[1], ref.shape[0]))
    psnr = peak_signal_noise_ratio(ref, test, data_range=255)
    ssim = structural_similarity(ref, test, data_range=255)
    return round(psnr, 4), round(ssim, 4)


# ── Load model ────────────────────────────────────────────────────────────────

device = get_device()
print(f"Device       : {device}")
print(f"Weights      : {WEIGHTS_PATH}")
print(f"Filtered in  : {FILTERED_ROOT}")
print(f"Enhanced out : {ENHANCED_ROOT}\n")

if not WEIGHTS_PATH.exists():
    raise FileNotFoundError(
        f"Weights not found: {WEIGHTS_PATH}\n"
        f"Run dncnn_train.py --modality CT first."
    )

model = DnCNN()
model.load_state_dict(torch.load(str(WEIGHTS_PATH), map_location=device))
model.to(device).eval()
print(f"Model loaded  ({sum(p.numel() for p in model.parameters()):,} params)\n")


# ── Process ───────────────────────────────────────────────────────────────────

all_results: list[dict] = []

for level in NOISE_LEVELS:
    filtered_dir = FILTERED_ROOT / level
    enhanced_dir = ENHANCED_ROOT / level
    enhanced_dir.mkdir(parents=True, exist_ok=True)

    if not filtered_dir.exists():
        print(f"[SKIP] {level}: {filtered_dir} not found — run CT_anisotropic_combined.py first")
        continue

    images = collect_images(filtered_dir)[:50]
    if not images:
        print(f"[SKIP] {level}: no images in {filtered_dir}")
        continue

    print(f"── Level {level}  ({len(images)}/50 images) ──────────────────────")

    level_results: list[dict] = []

    for idx, img_path in enumerate(images, 1):

        # Load anisotropic-filtered image
        filtered_img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if filtered_img is None:
            print(f"  [WARN] Cannot read {img_path.name}")
            continue

        # ── DnCNN with TTA ────────────────────────────────────────────────────
        enhanced_raw = model.enhance_numpy(filtered_img, device=device, use_tta=True)

        # ── Adaptive blend: less DnCNN at low noise, more at high noise ──────
        # Estimate noise level from filtered image std in flat regions
        filtered_f = filtered_img.astype(np.float32)
        enhanced_f = enhanced_raw.astype(np.float32)

        # Noise proxy: std of laplacian (high = noisy, low = clean)
        lap = cv2.Laplacian(filtered_img, cv2.CV_32F)
        noise_proxy = float(np.std(lap))

        # Map noise_proxy → DnCNN blend weight
        # proxy < 15  (very clean, 5%)  → weight ≈ 0.2  (barely apply DnCNN)
        # proxy > 60  (very noisy, 30%) → weight ≈ 0.95 (full DnCNN)
        dncnn_weight = float(np.clip((noise_proxy - 15) / (60 - 15), 0.0, 1.0))
        dncnn_weight = 0.2 + 0.75 * dncnn_weight  # range [0.20, 0.95]

        blended = (1.0 - dncnn_weight) * filtered_f + dncnn_weight * enhanced_f

        # Gentle unsharp mask only when noisy enough to benefit
        if noise_proxy > 30:
            blurred = cv2.GaussianBlur(blended, (0, 0), sigmaX=1.5)
            blended = blended + 0.25 * (blended - blurred)

        enhanced_img = np.clip(blended, 0, 255).astype(np.uint8)
        print(f"      noise_proxy={noise_proxy:.1f}  dncnn_weight={dncnn_weight:.2f}")

        # Save
        rel_path     = img_path.relative_to(filtered_dir)
        save_path    = enhanced_dir / rel_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), enhanced_img)

        # Metrics
        orig_path = find_original(img_path.name)
        row = {
            "noise_level":           level,
            "filename":              img_path.name,
            "psnr_filtered":         "",
            "ssim_filtered":         "",
            "psnr_enhanced":         "",
            "ssim_enhanced":         "",
            "psnr_improvement":      "",
            "ssim_improvement":      "",
        }

        if orig_path is not None:
            orig_img = cv2.imread(str(orig_path), cv2.IMREAD_GRAYSCALE)
            if orig_img is not None:
                psnr_f, ssim_f = compute_metrics(orig_img, filtered_img)
                psnr_e, ssim_e = compute_metrics(orig_img, enhanced_img)
                row.update({
                    "psnr_filtered":    psnr_f,
                    "ssim_filtered":    ssim_f,
                    "psnr_enhanced":    psnr_e,
                    "ssim_enhanced":    ssim_e,
                    "psnr_improvement": round(psnr_e - psnr_f, 4),
                    "ssim_improvement": round(ssim_e - ssim_f, 4),
                })
                print(f"  [{idx:>3}] {img_path.name:<35s} "
                      f"PSNR {psnr_f:.2f}→{psnr_e:.2f} dB  "
                      f"SSIM {ssim_f:.4f}→{ssim_e:.4f}")
        else:
            print(f"  [{idx:>3}] {img_path.name:<35s} saved (no reference)")

        level_results.append(row)
        all_results.append(row)

    # Per-level CSV
    csv_path = enhanced_dir / f"metrics_{level.replace('%','pct')}.csv"
    pd.DataFrame(level_results).to_csv(csv_path, index=False)

    # Per-level averages
    numeric = [r for r in level_results if r["psnr_filtered"] != ""]
    if numeric:
        avg_pf = np.mean([r["psnr_filtered"] for r in numeric])
        avg_sf = np.mean([r["ssim_filtered"] for r in numeric])
        avg_pe = np.mean([r["psnr_enhanced"] for r in numeric])
        avg_se = np.mean([r["ssim_enhanced"] for r in numeric])
        print(f"\n  Average {level}: "
              f"Filtered PSNR {avg_pf:.2f} dB / SSIM {avg_sf:.4f}  →  "
              f"Enhanced PSNR {avg_pe:.2f} dB / SSIM {avg_se:.4f}\n")

# ── Global summary ────────────────────────────────────────────────────────────
summary_path = ENHANCED_ROOT / "metrics_all_levels.csv"
pd.DataFrame(all_results).to_csv(summary_path, index=False)

print(f"\nAll done.")
print(f"Enhanced images → {ENHANCED_ROOT}")
print(f"Summary CSV     → {summary_path}")