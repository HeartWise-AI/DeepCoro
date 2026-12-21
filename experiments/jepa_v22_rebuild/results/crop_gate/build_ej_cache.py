"""v22 decoder cache: the v4-teacher mixed cache (integrated_mixed_cache_v4teacher, 3,804 samples) with its `tokens` recomputed
by the EchoJEPA fine-tuned encoder alone (ej_ft_ep15, no --encoder-init), through integrated_cache.encode_image (same 224 image,
16 repeated frames, temporal mean). image / target / teacher_prob / agreement are copied unchanged. The source cache is not
edited. Writes cache_ej_v4teacher/{samples/*.npz, manifest.json}.
Usage: python build_ej_cache.py DEVICE"""
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent; STEP3 = HERE.parent
sys.path.insert(0, str(STEP3)); sys.path.append("/volume/EchoJEPA")
from integrated_cache import encode_image, load_encoder  # noqa: E402

SRC = STEP3 / "v4teacher_prep/integrated_mixed_cache_v4teacher/manifest.json"
EJ = Path("/volume/DeepCoro/experiments/frozen/echojepa/ej_ft_ep15_encoder.pt")
OUT = HERE / "cache_ej_v4teacher"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def main():
    dev = sys.argv[1]; (OUT / "samples").mkdir(parents=True, exist_ok=True)
    m = json.loads(SRC.read_text()); enc = load_encoder(str(EJ), dev).eval()
    samples = []
    for i, s in enumerate(m["samples"]):
        src = Path(s["cache"]); src = src / f"{s['sample_id']}.npz" if src.is_dir() else src
        assert sha(src) == s["cache_sha256"], f"source cache changed: {s['sample_id']}"
        z = dict(np.load(src)); z["tokens"] = encode_image(enc, z["image"], dev)
        dst = OUT / "samples" / f"{s['sample_id']}.npz"; np.savez_compressed(dst, **z)
        samples.append({**s, "cache": str(dst), "cache_sha256": sha(dst), "v4teacher_cache": str(src), "v4teacher_cache_sha256": s["cache_sha256"]})
        if i % 500 == 0: print(i, len(m["samples"]), flush=True)
    out = {**{k: v for k, v in m.items() if k != "samples"}, "encoder_init": None, "encoder_init_sha256": None,
           "base_encoder": str(EJ), "base_encoder_sha256": sha(EJ), "derived_from_manifest": {"path": str(SRC), "sha256": sha(SRC)},
           "v22_note": "tokens recomputed by ej_ft_ep15 alone (no Run 24 / ft_all18w_c init); all else copied", "built_utc": datetime.now(timezone.utc).isoformat(),
           "samples": samples}
    (OUT / "manifest.json").write_text(json.dumps(out, indent=1)); print("CACHE_DONE", len(samples), flush=True)


if __name__ == "__main__":
    main()
