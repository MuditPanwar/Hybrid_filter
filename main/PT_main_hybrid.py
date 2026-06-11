import sys
from pathlib import Path

import cv2
import numpy as np
import torch

# =========================================================
# PROJECT ROOT
# =========================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "dncnn"))

from dncnn_model import DnCNN, get_device

# =========================================================
# PATHS
# =========================================================
INPUT_ROOT = PROJECT_ROOT / "Filtered_Images"

OUTPUT_ROOT = PROJECT_ROOT / "Enhanced_Images"
OUTPUT_ROOT.mkdir(exist_ok=True)

WEIGHTS_PATH = (
    PROJECT_ROOT
    / "Noise_Model"
    / "weights"
    / "dncnn_PT_best.pth"
)

NOISE_LEVELS = ["5%", "10%", "15%", "20%", "25%", "30%"]

# =========================================================
# LOAD MODEL
# =========================================================
device = get_device()

print(f"Using device: {device}")

model = DnCNN()

model.load_state_dict(
    torch.load(
        str(WEIGHTS_PATH),
        map_location=device
    )
)

model.to(device)
model.eval()

print(f"Loaded: {WEIGHTS_PATH}")

# =========================================================
# IMAGE EXTENSIONS
# =========================================================
IMG_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
}

# =========================================================
# DNCNN ENHANCE
# =========================================================
def dncnn_enhance(img):

    img = img.astype(np.float32)

    lo = float(img.min())
    hi = float(img.max())

    scale = hi - lo

    if scale == 0:
        return img

    norm = (img - lo) / scale

    tensor = (
        torch.from_numpy(norm)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device)
    )

    with torch.no_grad():
        output = model(tensor)

    output = (
        output.squeeze()
        .cpu()
        .numpy()
    )

    output = output * scale + lo

    return np.clip(
        output,
        0,
        255
    ).astype(np.uint8)

# =========================================================
# PROCESS ALL LEVELS
# =========================================================
for level in NOISE_LEVELS:

    input_folder = INPUT_ROOT / level

    output_folder = OUTPUT_ROOT / level
    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    if not input_folder.exists():

        print(
            f"Skipping {level}: "
            f"{input_folder} not found"
        )

        continue

    images = sorted([
        p for p in input_folder.rglob("*")
        if p.suffix.lower() in IMG_EXTS
    ])

    images = images[:50]

    print(
        f"\nProcessing {level}"
        f" ({len(images)} images)"
    )

    for idx, img_path in enumerate(images, start=1):

        img = cv2.imread(
            str(img_path),
            cv2.IMREAD_GRAYSCALE
        )

        if img is None:
            continue

        enhanced = dncnn_enhance(img)

        relative = img_path.relative_to(input_folder)

        save_path = output_folder / relative

        save_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cv2.imwrite(
            str(save_path),
            enhanced
        )

        print(
            f"[{level}] "
            f"{idx:02d}/50 -> "
            f"{save_path.name}"
        )

print("\nDone.")
print(
    f"Enhanced images saved in:\n"
    f"{OUTPUT_ROOT}"
)