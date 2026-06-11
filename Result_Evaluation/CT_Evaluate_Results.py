"""
CT_Evaluate_Results.py
----------------------
Evaluates the full CT hybrid denoising pipeline by comparing:
    Original  vs  Noisy  vs  Anisotropic-Filtered  vs  DnCNN-Enhanced

Reads from:
    Noise_Model/Images/CT/CT/<class>/     ← clean originals
    Noise_Model/INPUT_CT/<level>/         ← noisy inputs
    OUTPUT/CT_Filtered_Images/<level>/    ← after Stage 1 (anisotropic)
    OUTPUT/CT_Enhanced_Images/<level>/    ← after Stage 2 (DnCNN)

Outputs per noise level (first 50 images each):
    CT_Combined_Result_Comparison/<level>/
        comparison_<N>_<filename>.png     ← 4-panel figure
        metrics_<level>.csv               ← per-image metrics

Global summary:
    CT_Combined_Result_Comparison/
        metrics_summary_all_levels.csv    ← averages per noise level
        metrics_all_images.csv            ← every image, every level
"""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]

class_name     = "squamouscellcarcinoma"   # update if your CT subfolder differs

ORIGINAL_ROOT  = PROJECT_ROOT / "Noise_Model" / "Images" / "CT" / "CT" / class_name
NOISY_ROOT     = PROJECT_ROOT / "Noise_Model" / "INPUT_CT"
FILTERED_ROOT  = PROJECT_ROOT / "OUTPUT" / "CT_Filtered_Images"   # Stage 1 output
ENHANCED_ROOT  = PROJECT_ROOT / "OUTPUT" / "CT_Enhanced_Images"   # Stage 2 output
OUTPUT_DIR     = PROJECT_ROOT / "OUTPUT" / "CT_Combined_Result_Comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NOISE_LEVELS   = ["5%", "10%", "15%", "20%", "25%", "30%"]
IMG_EXTS       = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MAX_IMAGES     = 50


# ── Helpers ───────────────────────────────────────────────────────────────────

def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXTS

def collect_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and is_image(p))

def load_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read: {path}")
    return img

def find_match(filename: str, search_root: Path) -> Path | None:
    """Find image by filename anywhere under search_root."""
    matches = [p for p in search_root.rglob(filename) if p.is_file() and is_image(p)]
    return matches[0] if matches else None

def compute_metrics(ref: np.ndarray, test: np.ndarray):
    if ref.shape != test.shape:
        test = cv2.resize(test, (ref.shape[1], ref.shape[0]))

    # ── Mask out black background before computing metrics ────────────────
    # Background threshold: pixels below 10 in the original are background
    mask = ref > 10

    if mask.sum() < 100:
        # Fallback to full image if mask is too small
        psnr = peak_signal_noise_ratio(ref, test, data_range=255)
        ssim = structural_similarity(ref, test, data_range=255)
        return round(psnr, 4), round(ssim, 4), test

    # Crop to bounding box of the foreground for SSIM
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    ref_crop  = ref[rmin:rmax+1,  cmin:cmax+1]
    test_crop = test[rmin:rmax+1, cmin:cmax+1]

    psnr = peak_signal_noise_ratio(ref_crop, test_crop, data_range=255)
    ssim = structural_similarity(ref_crop, test_crop, data_range=255)
    return round(psnr, 4), round(ssim, 4), test


# ── Validate ──────────────────────────────────────────────────────────────────

if not ORIGINAL_ROOT.exists():
    raise FileNotFoundError(f"Original folder not found: {ORIGINAL_ROOT}")

original_images = collect_images(ORIGINAL_ROOT)
if not original_images:
    raise ValueError(f"No images in: {ORIGINAL_ROOT}")

print(f"Original images : {len(original_images)}  in  {ORIGINAL_ROOT}")
print(f"Processing first {MAX_IMAGES} per noise level\n")


# ── 4-panel comparison figure ─────────────────────────────────────────────────

def save_comparison(
    orig, noisy, filtered, enhanced,
    psnr_n, ssim_n,
    psnr_f, ssim_f,
    psnr_e, ssim_e,
    level: str,
    save_path: Path,
):
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f"CT Hybrid Denoising — Noise Level {level}", fontsize=13, y=1.01)

    def show(ax, img, title, psnr=None, ssim=None):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
        if psnr is not None:
            ax.text(
                0.02, 0.98,
                f"PSNR: {psnr:.2f} dB\nSSIM: {ssim:.4f}",
                transform=ax.transAxes,
                va="top", ha="left", fontsize=9, color="white",
                bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=3),
            )

    show(axes[0], orig,     "Original")
    show(axes[1], noisy,    f"Noisy ({level})",              psnr_n, ssim_n)
    show(axes[2], filtered, "Anisotropic Filtered",          psnr_f, ssim_f)
    show(axes[3], enhanced, "Hybrid Enhanced\n(Aniso+DnCNN)", psnr_e, ssim_e)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ── Main loop ─────────────────────────────────────────────────────────────────

all_results:     list[dict] = []
level_summaries: list[dict] = []

for level in NOISE_LEVELS:
    noisy_dir    = NOISY_ROOT    / level
    filtered_dir = FILTERED_ROOT / level
    enhanced_dir = ENHANCED_ROOT / level
    level_dir    = OUTPUT_DIR    / level
    level_dir.mkdir(parents=True, exist_ok=True)

    # Check all three pipeline stages exist
    missing = [d for d in [noisy_dir, filtered_dir, enhanced_dir] if not d.exists()]
    if missing:
        for m in missing:
            print(f"[SKIP] {level}: folder not found — {m}")
        continue

    print(f"── {level} ────────────────────────────────────────────────────────")

    level_results: list[dict] = []
    count = 0

    for orig_path in original_images[:MAX_IMAGES]:
        fname = orig_path.name

        noisy_path    = find_match(fname, noisy_dir)
        filtered_path = find_match(fname, filtered_dir)
        enhanced_path = find_match(fname, enhanced_dir)

        if not noisy_path:
            print(f"  [SKIP] {fname}: noisy image not found")
            continue
        if not filtered_path:
            print(f"  [SKIP] {fname}: filtered image not found — run CT_anisotropic_combined.py")
            continue
        if not enhanced_path:
            print(f"  [SKIP] {fname}: enhanced image not found — run CT_main_hybrid.py")
            continue

        orig     = load_gray(orig_path)
        noisy    = load_gray(noisy_path)
        filtered = load_gray(filtered_path)
        enhanced = load_gray(enhanced_path)

        psnr_n, ssim_n, noisy_r    = compute_metrics(orig, noisy)
        psnr_f, ssim_f, filtered_r = compute_metrics(orig, filtered)
        psnr_e, ssim_e, enhanced_r = compute_metrics(orig, enhanced)

        # Console output
        print(f"  {fname:<35s}  "
              f"Noisy {psnr_n:.2f}/{ssim_n:.4f}  "
              f"Aniso {psnr_f:.2f}/{ssim_f:.4f}  "
              f"Hybrid {psnr_e:.2f}/{ssim_e:.4f}")

        # Save 4-panel comparison
        fig_name  = f"comparison_{count+1}_{fname}"
        fig_path  = level_dir / fig_name
        save_comparison(
            orig, noisy_r, filtered_r, enhanced_r,
            psnr_n, ssim_n,
            psnr_f, ssim_f,
            psnr_e, ssim_e,
            level, fig_path,
        )

        row = {
            "noise_level":       level,
            "filename":          fname,
            "psnr_noisy":        psnr_n,
            "ssim_noisy":        ssim_n,
            "psnr_aniso":        psnr_f,
            "ssim_aniso":        ssim_f,
            "psnr_hybrid":       psnr_e,
            "ssim_hybrid":       ssim_e,
            "psnr_gain_aniso":   round(psnr_f - psnr_n, 4),
            "ssim_gain_aniso":   round(ssim_f - ssim_n, 4),
            "psnr_gain_hybrid":  round(psnr_e - psnr_n, 4),
            "ssim_gain_hybrid":  round(ssim_e - ssim_n, 4),
        }
        level_results.append(row)
        all_results.append(row)
        count += 1

    # Per-level CSV
    if level_results:
        csv_path = level_dir / f"metrics_{level.replace('%','pct')}.csv"
        pd.DataFrame(level_results).to_csv(csv_path, index=False)
        print(f"  CSV → {csv_path}")

    # Per-level averages
    if level_results:
        avg = {k: round(np.mean([r[k] for r in level_results]), 4)
               for k in ("psnr_noisy","ssim_noisy",
                         "psnr_aniso","ssim_aniso",
                         "psnr_hybrid","ssim_hybrid",
                         "psnr_gain_aniso","ssim_gain_aniso",
                         "psnr_gain_hybrid","ssim_gain_hybrid")}
        level_summaries.append({"noise_level": level, "n_images": count, **avg})

        print(f"\n  ── {level} Averages ───────────────────────────────────────")
        print(f"     Noisy   PSNR {avg['psnr_noisy']:.2f} dB  SSIM {avg['ssim_noisy']:.4f}")
        print(f"     Aniso   PSNR {avg['psnr_aniso']:.2f} dB  SSIM {avg['ssim_aniso']:.4f}  "
              f"(+{avg['psnr_gain_aniso']:.2f} dB / +{avg['ssim_gain_aniso']:.4f})")
        print(f"     Hybrid  PSNR {avg['psnr_hybrid']:.2f} dB  SSIM {avg['ssim_hybrid']:.4f}  "
              f"(+{avg['psnr_gain_hybrid']:.2f} dB / +{avg['ssim_gain_hybrid']:.4f})\n")


# ── Global summary CSV ────────────────────────────────────────────────────────

all_csv = OUTPUT_DIR / "metrics_all_images.csv"
pd.DataFrame(all_results).to_csv(all_csv, index=False)

summary_csv = OUTPUT_DIR / "metrics_summary_all_levels.csv"
pd.DataFrame(level_summaries).to_csv(summary_csv, index=False)

print(f"\nAll done.")
print(f"Comparison images → {OUTPUT_DIR}")
print(f"Per-image CSV     → {all_csv}")
print(f"Summary CSV       → {summary_csv}")


# ── Summary bar chart across noise levels ────────────────────────────────────

if level_summaries:
    df = pd.DataFrame(level_summaries)
    levels = df["noise_level"].tolist()
    x = np.arange(len(levels))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("CT Hybrid Denoising — Average Metrics by Noise Level", fontsize=13)

    # PSNR chart
    ax1.bar(x - width, df["psnr_noisy"],  width, label="Noisy",          color="#e74c3c")
    ax1.bar(x,         df["psnr_aniso"],  width, label="Anisotropic",     color="#3498db")
    ax1.bar(x + width, df["psnr_hybrid"], width, label="Hybrid (Aniso+DnCNN)", color="#2ecc71")
    ax1.set_xticks(x); ax1.set_xticklabels(levels)
    ax1.set_ylabel("PSNR (dB)"); ax1.set_title("PSNR Comparison")
    ax1.legend(); ax1.grid(axis="y", alpha=0.3)

    # SSIM chart
    ax2.bar(x - width, df["ssim_noisy"],  width, label="Noisy",          color="#e74c3c")
    ax2.bar(x,         df["ssim_aniso"],  width, label="Anisotropic",     color="#3498db")
    ax2.bar(x + width, df["ssim_hybrid"], width, label="Hybrid (Aniso+DnCNN)", color="#2ecc71")
    ax2.set_xticks(x); ax2.set_xticklabels(levels)
    ax2.set_ylabel("SSIM"); ax2.set_title("SSIM Comparison")
    ax2.legend(); ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    chart_path = OUTPUT_DIR / "metrics_chart.png"
    plt.savefig(str(chart_path), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Summary chart     → {chart_path}")