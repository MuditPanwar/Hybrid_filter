"""
CT_anisotropic_combined.py
--------------------------
Stage 1 of the hybrid pipeline for CT images.
Applies Perona-Malik anisotropic diffusion tuned specifically for CT scans.

CT images differ from PET in two key ways:
  - Much higher spatial resolution and fine structural detail (bone edges,
    tissue boundaries) that must be preserved
  - Large uniform dark background regions that inflate noise metrics if
    over-smoothed

Parameters are therefore gentler than PET:
  - Fewer iterations        (10 vs 15)
  - Lower kappa             (30 vs 65) — tighter edge preservation
  - Lighter median blend    (0.15 vs 0.30)

Output layout (mirrors INPUT_CT structure):
    CT_Filtered_Images/
        5%/   10%/   15%/   20%/   25%/   30%/
            <filename>.png
            metrics_<level>.csv
"""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# ── Project root (2 levels up from Hybrid_filter/CT/Anisotropic/) ────────────
project_root = Path(__file__).resolve().parents[2]

# ── Paths ─────────────────────────────────────────────────────────────────────
# Update class_name to match your actual CT subfolder name if needed
class_name = "squamouscellcarcinoma"

original_root = project_root / "Noise_Model" / "Images" / "CT" / "CT" / class_name
noisy_root    = project_root / "Noise_Model" / "INPUT_CT"
output_root   = project_root / "OUTPUT" / "CT_Filtered_Images"
output_root.mkdir(parents=True, exist_ok=True)

noise_levels  = ["5%", "10%", "15%", "20%", "25%", "30%"]

# ── CT-tuned anisotropic diffusion parameters ─────────────────────────────────
#
#  kappa      : 30  — lower than PET (65) to preserve CT's fine edges tightly
#  iterations : 10  — fewer steps to avoid over-smoothing dense tissue regions
#  gamma      : 0.08 — slightly higher step to still remove meaningful noise
#
#  Why these values?
#  CT has high-contrast bone/tissue boundaries. A high kappa lets diffusion
#  cross edges, destroying fine detail. Keeping kappa low (≈30) means only
#  truly flat regions get smoothed while edges are frozen.
CT_KAPPA      = 25
CT_ITERATIONS = 8
CT_GAMMA      = 0.07
CT_MEDIAN_W   = 0.10    # very light median blend — just kills salt-and-pepper


# ── Helpers ───────────────────────────────────────────────────────────────────

def is_image_file(p: Path) -> bool:
    return p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def collect_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and is_image_file(p))

def load_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")
    return img

def save_gray(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)

def find_original(filename: str) -> Path | None:
    matches = [p for p in original_root.rglob(filename) if p.is_file() and is_image_file(p)]
    return matches[0] if matches else None

def find_level_dir(root: Path, level: str) -> Path | None:
    candidates = [p for p in root.rglob(level) if p.is_dir() and p.name == level]
    return candidates[0] if candidates else None


# ── Anisotropic diffusion (CT-tuned) ─────────────────────────────────────────

def anisotropic_diffusion_ct(
    img: np.ndarray,
    iterations: int   = CT_ITERATIONS,
    kappa: float      = CT_KAPPA,
    gamma: float      = CT_GAMMA,
) -> np.ndarray:
    """
    Perona-Malik diffusion with CT-appropriate parameters.
    Preserves fine bone/tissue edges while smoothing flat noise regions.
    """
    out = img.astype(np.float32).copy()

    for _ in range(iterations):
        N = np.roll(out, -1, axis=0) - out
        S = np.roll(out,  1, axis=0) - out
        E = np.roll(out, -1, axis=1) - out
        W = np.roll(out,  1, axis=1) - out

        out += gamma * (
            np.exp(-(N / kappa) ** 2) * N +
            np.exp(-(S / kappa) ** 2) * S +
            np.exp(-(E / kappa) ** 2) * E +
            np.exp(-(W / kappa) ** 2) * W
        )

    return out


def filter_ct_image(noisy_img: np.ndarray) -> np.ndarray:
    """
    Full CT filtering stage:
      1. Gentle anisotropic diffusion
      2. Very light median blend (removes salt-and-pepper without blurring edges)
    """
    filtered = anisotropic_diffusion_ct(noisy_img)

    # Light median blend — 15% median, 85% diffusion result
    median   = cv2.medianBlur(
        np.clip(filtered, 0, 255).astype(np.uint8), 3
    ).astype(np.float32)
    filtered = (1.0 - CT_MEDIAN_W) * filtered + CT_MEDIAN_W * median

    return np.clip(filtered, 0, 255).astype(np.uint8)


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(reference: np.ndarray, test: np.ndarray):
    if reference.shape != test.shape:
        test = cv2.resize(test, (reference.shape[1], reference.shape[0]))
    psnr = peak_signal_noise_ratio(reference, test, data_range=255)
    ssim = structural_similarity(reference, test, data_range=255)
    return psnr, ssim


# ── Validate paths ────────────────────────────────────────────────────────────

if not original_root.exists():
    raise FileNotFoundError(f"Original folder not found: {original_root}")

original_images = collect_images(original_root)
if not original_images:
    raise ValueError(f"No images found in: {original_root}")

print(f"Found {len(original_images)} original CT images in {original_root}\n")


# ── Process each noise level ──────────────────────────────────────────────────

all_results: list[dict] = []

for level in noise_levels:
    level_input = find_level_dir(noisy_root, level)
    if level_input is None:
        print(f"[SKIP] {level}: folder not found under {noisy_root}")
        continue

    level_output = output_root / level
    level_output.mkdir(parents=True, exist_ok=True)

    noisy_images = collect_images(level_input)
    if not noisy_images:
        print(f"[SKIP] {level}: no images found")
        continue

    print(f"── Noise level {level}  ({len(noisy_images)} images) ──────────────")

    level_results: list[dict] = []

    noisy_images = noisy_images[:50]
    print(f"  Processing first 50 of {len(collect_images(level_input))} images")
    for noisy_path in noisy_images:
        noisy_img    = load_gray(noisy_path)
        filtered_img = filter_ct_image(noisy_img)

        # Save — preserve subfolder structure under the level directory
        rel_path  = noisy_path.relative_to(level_input)
        save_path = level_output / rel_path
        save_gray(save_path, filtered_img)

        # Metrics
        orig_path = find_original(noisy_path.name)
        row = {
            "noise_level":          level,
            "filename":             noisy_path.name,
            "psnr_noisy":           "",
            "ssim_noisy":           "",
            "psnr_filtered":        "",
            "ssim_filtered":        "",
            "psnr_improvement":     "",
            "ssim_improvement":     "",
        }

        if orig_path is not None:
            orig_img = load_gray(orig_path)
            psnr_n, ssim_n = compute_metrics(orig_img, noisy_img)
            psnr_f, ssim_f = compute_metrics(orig_img, filtered_img)
            row.update({
                "psnr_noisy":       round(psnr_n, 4),
                "ssim_noisy":       round(ssim_n, 4),
                "psnr_filtered":    round(psnr_f, 4),
                "ssim_filtered":    round(ssim_f, 4),
                "psnr_improvement": round(psnr_f - psnr_n, 4),
                "ssim_improvement": round(ssim_f - ssim_n, 4),
            })
            print(f"  {noisy_path.name:<35s} "
                  f"PSNR {psnr_n:.2f}→{psnr_f:.2f} dB  "
                  f"SSIM {ssim_n:.4f}→{ssim_f:.4f}")
        else:
            print(f"  {noisy_path.name:<35s} saved (no reference for metrics)")

        level_results.append(row)
        all_results.append(row)

    # Per-level CSV
    csv_path = level_output / f"metrics_{level.replace('%','pct')}.csv"
    pd.DataFrame(level_results).to_csv(csv_path, index=False)

    # Per-level averages
    numeric = [r for r in level_results if r["psnr_noisy"] != ""]
    if numeric:
        avg_psnr_n = np.mean([r["psnr_noisy"]    for r in numeric])
        avg_ssim_n = np.mean([r["ssim_noisy"]    for r in numeric])
        avg_psnr_f = np.mean([r["psnr_filtered"] for r in numeric])
        avg_ssim_f = np.mean([r["ssim_filtered"] for r in numeric])
        print(f"\n  Average {level}: "
              f"PSNR {avg_psnr_n:.2f}→{avg_psnr_f:.2f} dB  "
              f"SSIM {avg_ssim_n:.4f}→{avg_ssim_f:.4f}\n")

# ── Global summary CSV ────────────────────────────────────────────────────────
summary_csv = output_root / "metrics_all_levels.csv"
pd.DataFrame(all_results).to_csv(summary_csv, index=False)

print(f"\nAll done.")
print(f"Filtered images → {output_root}")
print(f"Summary CSV     → {summary_csv}")