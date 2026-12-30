"""Mask-guided pooling of fine-tuned EchoJEPA (EJ-FT ep15) tokens per SYNTAX segment.

Per video: a 16-frame clip (step 2) centred on peak opacification is encoded by the EchoJEPA ViT-L
(8x14x14 tokens). The fine-tuned DeepCoro ensemble segments the same 16 frames; each token gets the
fraction of its 2x(16x16 @224) tubelet patch covered by each SYNTAX class, and tokens are pooled per
class with those weights. Saves per video: pooled (26,1024) fp16, class mass (26,), global mean (1024,)."""
import argparse, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.append("/volume/EchoJEPA")
from extract import load_members, read_avi, to_batch
from src.models import vision_transformer as vit

torch.set_num_threads(4); cv2.setNumThreads(2)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
T, STEP, RES, P = 16, 2, 224, 16


def load_echojepa(path, device):
    # Same constructor arguments as DeepCORO_CLIP's EchoJEPABackbone (vit_large, RoPE, uniform power, SDPA).
    enc = vit.vit_large(patch_size=P, img_size=(RES, RES), num_frames=T, tubelet_size=2, use_rope=True, uniform_power=True, use_sdpa=True)
    enc.load_state_dict(torch.load(path, map_location="cpu"), strict=True)  # every tensor must load
    return enc.to(device).eval()


def clip_indices(n, centre):
    start = int(np.clip(centre - T * STEP // 2, 0, max(n - T * STEP, 0)))
    return np.minimum(start + np.arange(T) * STEP, n - 1)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True); ap.add_argument("--out", required=True); ap.add_argument("--maps", default=None,
                    help="feats_v1_* dir whose maps/ hold the opacification frames; otherwise a scout pass picks the centre")
    ap.add_argument("--ckpt-dir", default="../frozen/v1"); ap.add_argument("--members", default="0,1,2")
    ap.add_argument("--echojepa", default="../frozen/echojepa/ej_ft_ep15_encoder.pt")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reverse", action="store_true", help="walk the shard from the end (a second worker on the same shard)")
    a = ap.parse_args(); out = Path(a.out); (out / "tok").mkdir(parents=True, exist_ok=True)
    seg = load_members([int(i) for i in a.members.split(",")], a.ckpt_dir, a.device); ej = load_echojepa(a.echojepa, a.device)
    vids = pd.read_parquet(a.videos).reset_index(drop=True).iloc[a.shard::a.nshards]; t0 = time.time(); status = []
    if a.reverse: vids = vids.iloc[::-1]
    for n, r in enumerate(vids.itertuples()):
        stem = Path(r.FileName).name.replace(".dcm.avi", ""); f = out / "tok" / f"{stem}.npz"
        if f.exists(): continue
        mark = out / "tok" / f"{stem}.started"
        if mark.exists():  # a previous run died (segfault) on this video: skip it instead of crashing again
            status.append(dict(FileName=r.FileName, ok=False, error="crashed in previous run")); continue
        mark.touch()
        try:
            fr = read_avi(r.FileName)
            if fr is None or len(fr) < 4: raise ValueError("unreadable/short avi")
            mp = Path(a.maps) / "maps" / f"{stem}.npz" if a.maps else None
            if mp is not None and mp.exists():
                centre = int(np.median(np.load(mp)["frame_idx"]))
            else:
                cand = np.arange(0, len(fr), 3)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    area = np.concatenate([(seg[0](to_batch(fr[cand[i:i + 24]], a.device)).argmax(1) > 0).flatten(1).sum(1).cpu().numpy() for i in range(0, len(cand), 24)])
                centre = int(cand[np.argmax(area)])
            idx = clip_indices(len(fr), centre); clip = fr[idx]; h, w = clip.shape[-2:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lab = torch.stack([m(to_batch(clip, a.device)).float() for m in seg]).mean(0)[:, :, :h, :w].argmax(1)  # (T,H,W)
                x = torch.from_numpy(clip).float().to(a.device) / 255.0
                x = torch.nn.functional.interpolate(x[:, None], size=(RES, RES), mode="bilinear", align_corners=False)[:, 0]
                x = ((x[None, None].repeat(1, 3, 1, 1, 1) - MEAN.to(a.device)) / STD.to(a.device))  # (1,3,T,224,224)
                tok = ej(x).float()[0]  # (T/2*14*14, 1024)
            oh = torch.nn.functional.one_hot(lab, 26).permute(0, 3, 1, 2).float()  # (T,26,H,W)
            frac = torch.nn.functional.adaptive_avg_pool2d(oh, (RES // P, RES // P))  # (T,26,14,14)
            frac = frac.view(T // 2, 2, 26, RES // P, RES // P).mean(1).permute(0, 2, 3, 1).reshape(-1, 26)  # (1568,26) token order t,h,w
            mass = frac.sum(0)
            pooled = (frac.T @ tok) / mass.clamp(min=1e-6)[:, None]
            np.savez(f, pooled=pooled.half().cpu().numpy(), mass=mass.cpu().numpy(), glob=tok.mean(0).half().cpu().numpy(), clip_idx=idx)
            status.append(dict(FileName=r.FileName, ok=True)); mark.unlink()
        except Exception as e:
            status.append(dict(FileName=r.FileName, ok=False, error=str(e)[:150]))
        if n % 500 == 0:
            print(f"shard {a.shard}: {n}/{len(vids)} {(time.time()-t0)/(n+1):.2f}s/video", flush=True)
    pd.DataFrame(status).to_parquet(out / f"status_shard{a.shard}{'_rev' if a.reverse else ''}.parquet"); print("done", flush=True)


if __name__ == "__main__":
    main()
