from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# =========================================================
# PROJECT ROOT
# =========================================================
# This file is inside: Hybrid_filter/PET/Anisotropic_PDE/
# So the project root is 2 levels up from PET/Anisotropic_PDE -> Hybrid_filter
project_root = Path(__file__).resolve().parents[2]

# =========================================================
# PATHS
# =========================================================
class_name = "squamouscellcarcinoma"

original_root = project_root / "Noise_Model" / "Images" / "PT" / "PT" / class_name
noisy_root = project_root / "Noise_Model" / "INPUT_PT"
output_root = project_root / "Filtered_Images"
output_root.mkdir(parents=True, exist_ok=True)

noise_levels = ["5%", "10%", "15%", "20%", "25%", "30%"]

# =========================================================
# HELPERS
# =========================================================
def is_image_file(p: Path):
    return p.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]

def collect_images(root: Path):
    return sorted([p for p in root.rglob("*") if p.is_file() and is_image_file(p)])

def load_gray(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found or unreadable: {path}")
    return img

def save_gray(path: Path, img_uint8):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img_uint8)

def anisotropic_diffusion(img, iterations=15, kappa=65, gamma=0.075):
    img = img.astype(np.float32).copy()

    for _ in range(iterations):
        north = np.roll(img, -1, axis=0) - img
        south = np.roll(img, 1, axis=0) - img
        east  = np.roll(img, -1, axis=1) - img
        west  = np.roll(img, 1, axis=1) - img

        c_n = np.exp(-(north / kappa) ** 2)
        c_s = np.exp(-(south / kappa) ** 2)
        c_e = np.exp(-(east  / kappa) ** 2)
        c_w = np.exp(-(west  / kappa) ** 2)

        img += gamma * (c_n * north + c_s * south + c_e * east + c_w * west)

    return img

def filter_image(noisy_img):
    filtered = anisotropic_diffusion(noisy_img, iterations=15, kappa=65, gamma=0.075)
    median = cv2.medianBlur(np.clip(filtered, 0, 255).astype(np.uint8), 3).astype(np.float32)
    filtered = 0.7 * filtered + 0.3 * median
    return np.clip(filtered, 0, 255).astype(np.uint8)

def find_original_by_name(filename):
    matches = [p for p in original_root.rglob(filename) if p.is_file() and is_image_file(p)]
    return matches[0] if matches else None

def find_level_dir(root: Path, level: str):
    """
    Finds the first directory named exactly like the noise level (e.g. '5%')
    anywhere under the given root.
    """
    candidates = [p for p in root.rglob(level) if p.is_dir() and p.name == level]
    return candidates[0] if candidates else None

def metrics(reference, test):
    if reference.shape != test.shape:
        test = cv2.resize(test, (reference.shape[1], reference.shape[0]))
    psnr = peak_signal_noise_ratio(reference, test, data_range=255)
    ssim = structural_similarity(reference, test, data_range=255)
    return psnr, ssim, test

# =========================================================
# CHECK ORIGINAL FOLDER
# =========================================================
if not original_root.exists():
    raise FileNotFoundError(f"Original folder not found: {original_root}")

original_images = collect_images(original_root)
if not original_images:
    raise ValueError(f"No original images found in: {original_root}")

print(f"Found {len(original_images)} original images in {original_root}")

# =========================================================
# PROCESS EACH NOISE LEVEL
# =========================================================
for level in noise_levels:
    level_input_root = find_level_dir(noisy_root, level)

    if level_input_root is None:
        print(f"Skipping {level}: folder not found under {noisy_root}")
        continue

    level_output_root = output_root / level
    level_output_root.mkdir(parents=True, exist_ok=True)

    noisy_images = collect_images(level_input_root)
    if not noisy_images:
        print(f"Skipping {level}: no images found in {level_input_root}")
        continue

    print(f"\nProcessing noise level: {level}")
    print(f"Input folder: {level_input_root}")
    print(f"Found {len(noisy_images)} images. Processing first 50.")

    results = []
    processed_count = 0

    for noisy_path in noisy_images[:50]:
        noisy_img = load_gray(noisy_path)
        filtered_img = filter_image(noisy_img)

        # Save filtered image preserving relative structure under the level folder
        rel_path = noisy_path.relative_to(level_input_root)
        save_path = level_output_root / rel_path
        save_gray(save_path, filtered_img)

        # Metrics against original if matching original file exists
        orig_path = find_original_by_name(noisy_path.name)

        if orig_path is not None:
            original_img = load_gray(orig_path)
            psnr_noisy, ssim_noisy, _ = metrics(original_img, noisy_img)
            psnr_filt, ssim_filt, _ = metrics(original_img, filtered_img)

            results.append({
                "noise_level": level,
                "filename": noisy_path.name,
                "relative_input_path": str(rel_path),
                "original_path": str(orig_path),
                "saved_filtered_path": str(save_path),
                "psnr_noisy": psnr_noisy,
                "ssim_noisy": ssim_noisy,
                "psnr_filtered": psnr_filt,
                "ssim_filtered": ssim_filt
            })
        else:
            results.append({
                "noise_level": level,
                "filename": noisy_path.name,
                "relative_input_path": str(rel_path),
                "original_path": "",
                "saved_filtered_path": str(save_path),
                "psnr_noisy": "",
                "ssim_noisy": "",
                "psnr_filtered": "",
                "ssim_filtered": ""
            })

        processed_count += 1
        print(f"[{level}] Saved: {save_path}")

    # Save CSV for this level
    csv_path = level_output_root / f"metrics_{level}.csv"
    pd.DataFrame(results).to_csv(csv_path, index=False)
    print(f"Saved CSV: {csv_path}")
    print(f"Done for {level}. Processed {processed_count} images.")

print("\nAll done. Filtered images saved in 'Filtered_Images'.")