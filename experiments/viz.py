"""Overlay helpers shared by all steps (images go to W&B and to the user)."""
import cv2
import numpy as np

_rng = np.random.default_rng(7)
PALETTE = np.vstack([[0, 0, 0], _rng.integers(60, 255, (25, 3))]).astype(np.uint8)
# Fixed, recognisable colours for the segments we care most about.
for k, c in {3: (255, 64, 64), 8: (64, 160, 255), 16: (64, 255, 120), 7: (255, 200, 0), 6: (200, 80, 255),
             13: (0, 230, 230), 2: (255, 140, 0), 1: (255, 0, 160), 5: (255, 255, 255)}.items():
    PALETTE[k] = c


def colorize(mask):
    return PALETTE[mask]


def overlay(gray, mask, alpha=0.55):
    rgb = np.repeat(gray[..., None], 3, -1).astype(np.float32)
    col = colorize(mask).astype(np.float32)
    m = (mask > 0)[..., None]
    return np.where(m, (1 - alpha) * rgb + alpha * col, rgb).astype(np.uint8)


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def heat(x):
    """x in [0,1] -> RGB heatmap."""
    return cv2.cvtColor(cv2.applyColorMap((np.clip(x, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)


def panel(tiles):
    return np.concatenate(tiles, axis=1)
