
from pathlib import Path
from typing import Tuple
import numpy as np
import torch
from PIL import Image
from torchvision.models.segmentation import deeplabv3_resnet101, DeepLabV3_ResNet101_Weights

# Use official weights & transforms for correct normalization
_weights = DeepLabV3_ResNet101_Weights.DEFAULT
_model = deeplabv3_resnet101(weights=_weights).eval()
_preprocess = _weights.transforms()

def _colorize_mask(mask: np.ndarray) -> Image.Image:
    """
    Given HxW int64 mask (class indices), return a colorized PIL image using a fixed palette.
    """
    # Build a small deterministic palette (tab20-like) for up to 256 classes
    # Colors are simple bit tricks (PASCAL-style) to avoid dependencies
    def bitget(byteval, idx):
        return (byteval & (1 << idx)) != 0

    palette = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        r = g = b = 0
        c = i
        for j in range(8):
            r |= (bitget(c, 0) << (7 - j))
            g |= (bitget(c, 1) << (7 - j))
            b |= (bitget(c, 2) << (7 - j))
            c >>= 3
        palette[i] = [r, g, b]
    color = palette[mask % 256]
    return Image.fromarray(color, mode="RGB")

def segment_image(image_path: Path, alpha: float = 0.5) -> Tuple[Path, Path]:
    """
    Runs DeepLabV3 on the input image and saves:
      - overlay image (original + colored mask blended)
      - colored mask image
    Returns (overlay_path, mask_path)
    """
    image = Image.open(image_path).convert("RGB")
    input_tensor = _preprocess(image).unsqueeze(0)

    with torch.no_grad():
        out = _model(input_tensor)["out"][0]  # [C,H,W]
        mask = out.argmax(0).cpu().numpy().astype(np.uint8)

    # Colorize mask
    mask_img = _colorize_mask(mask)

    # Blend overlay
    image_np = np.array(image).astype(np.float32)
    mask_np = np.array(mask_img).astype(np.float32)
    overlay_np = (alpha * mask_np + (1 - alpha) * image_np).clip(0, 255).astype(np.uint8)
    overlay_img = Image.fromarray(overlay_np, mode="RGB")

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = out_dir / "seg_overlay.png"
    mask_path = out_dir / "seg_mask.png"
    overlay_img.save(overlay_path)
    mask_img.save(mask_path)
    return overlay_path, mask_path
