"""Shared helpers: load the released Algorithm 4 ensemble and run it on batches of frames."""
import numpy as np
import torch

from deepcoro.hub import SEGMENTATION_FILES, resolve_models
from deepcoro.models import load_model
from deepcoro.preprocessing import process_image

# Class index -> SYNTAX segment name (ARCADE category order; index 0 is background).
CLASS_NAMES = ["background", "1 prox RCA", "2 mid RCA", "3 dist RCA", "4 PDA", "5 LM", "6 prox LAD",
               "7 mid LAD", "8 dist LAD", "9 D1", "9a D1a", "10 D2", "10a D2a", "11 prox LCX", "12 IM/AL",
               "12a OM1", "13 dist LCX", "14 LPL", "14a LPLa", "15 L-PDA", "16 RPL", "16a RPLa", "16b RPLb",
               "16c RPLc", "12b OM2", "14b LPLb"]
DISTAL = {"dist_rca": 3, "dist_lad": 8, "dist_lcx": 16}


def load_ensemble(device):
    root = resolve_models(None, local_files_only=True)
    return [load_model(root / p, device) for p in SEGMENTATION_FILES]


@torch.inference_mode()
def segment_frames(models, frames, device, batch=8):
    """frames: (N,H,W) uint8. Returns ensemble-mean softmax probs (N,26,H,W) fp16 on CPU and
    per-pixel agreement = fraction of members whose argmax equals the ensemble argmax."""
    probs_out, agree_out = [], []
    for i in range(0, len(frames), batch):
        x = torch.stack([process_image(f) for f in frames[i:i + batch]]).repeat(1, 3, 1, 1).to(device)
        h, w = x.shape[-2:]
        ph, pw = max(128, (h + 31) // 32 * 32), max(128, (w + 31) // 32 * 32)
        x = torch.nn.functional.pad(x, (0, pw - w, 0, ph - h))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            logits = torch.stack([m(x).float() for m in models])[..., :h, :w]  # (M,B,26,h,w)
        # Released inference averages raw outputs then argmaxes; keep that decision rule.
        mean_logits = logits.mean(0)
        label = mean_logits.argmax(1)
        agree = (logits.argmax(2) == label.unsqueeze(0)).float().mean(0)
        probs_out.append(mean_logits.softmax(1).half().cpu()); agree_out.append(agree.half().cpu())
    return torch.cat(probs_out), torch.cat(agree_out)
