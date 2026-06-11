import numpy as np
import torch
import torch.nn as nn


class DnCNN(nn.Module):
    def __init__(self, depth: int = 17, n_filters: int = 64, kernel_size: int = 3):
        super().__init__()

        padding = kernel_size // 2
        layers: list[nn.Module] = []

        # First layer: Conv + ReLU
        layers += [
            nn.Conv2d(1, n_filters, kernel_size, padding=padding, bias=False),
            nn.ReLU(inplace=True),
        ]

        # Middle layers: Conv + BN + ReLU
        for _ in range(depth - 2):
            layers += [
                nn.Conv2d(n_filters, n_filters, kernel_size, padding=padding, bias=False),
                nn.BatchNorm2d(n_filters),
                nn.ReLU(inplace=True),
            ]

        # Last layer: predict residual noise
        layers.append(
            nn.Conv2d(n_filters, 1, kernel_size, padding=padding, bias=False)
        )

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def predict_residual(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Standard DnCNN inference:
        returns denoised image = input - predicted residual
        """
        residual = self.predict_residual(x)
        return torch.clamp(x - residual, 0.0, 1.0)

    @staticmethod
    def _tta_transforms(x: torch.Tensor):
        """
        8-way flip/rotation test-time augmentation.
        Returns list of (augmented_tensor, inverse_fn).
        """
        return [
            (x, lambda t: t),
            (torch.flip(x, dims=[3]), lambda t: torch.flip(t, dims=[3])),
            (torch.flip(x, dims=[2]), lambda t: torch.flip(t, dims=[2])),
            (torch.flip(x, dims=[2, 3]), lambda t: torch.flip(t, dims=[2, 3])),
            (torch.rot90(x, k=1, dims=[2, 3]), lambda t: torch.rot90(t, k=3, dims=[2, 3])),
            (torch.rot90(x, k=2, dims=[2, 3]), lambda t: torch.rot90(t, k=2, dims=[2, 3])),
            (torch.rot90(x, k=3, dims=[2, 3]), lambda t: torch.rot90(t, k=1, dims=[2, 3])),
            (torch.flip(torch.rot90(x, k=1, dims=[2, 3]), dims=[3]),
             lambda t: torch.rot90(torch.flip(t, dims=[3]), k=3, dims=[2, 3])),
        ]

    @torch.inference_mode()
    def denoise_tta(self, x: torch.Tensor) -> torch.Tensor:
        """
        TTA-based denoising.
        Works with the existing trained weights.
        """
        preds = []
        for aug, inverse in self._tta_transforms(x):
            out = self.forward(aug)
            out = inverse(out)
            preds.append(out)

        return torch.clamp(torch.stack(preds, dim=0).mean(dim=0), 0.0, 1.0)

    @torch.inference_mode()
    def enhance_numpy(self, img: np.ndarray, device: torch.device, use_tta: bool = True) -> np.ndarray:
        """
        Convenience helper for single grayscale image enhancement.
        Input: 2D numpy array in range [0,255] or arbitrary float scale
        Output: uint8 image in range [0,255]
        """
        img = img.astype(np.float32)

        lo = float(img.min())
        hi = float(img.max())
        scale = hi - lo

        if scale == 0:
            return np.clip(img, 0, 255).astype(np.uint8)

        norm = (img - lo) / scale
        tensor = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0).to(device)

        if use_tta:
            out = self.denoise_tta(tensor)
        else:
            out = self.forward(tensor)

        out = out.squeeze().cpu().numpy()
        out = out * scale + lo
        return np.clip(out, 0, 255).astype(np.uint8)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")