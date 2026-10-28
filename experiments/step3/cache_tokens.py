"""Aggregate per-video token npz files to one study-level cache (pooled/mass/global/max) per set."""
import sys
import numpy as np, pandas as pd
from fit_heads_v2 import load_tokens

tok_dir, videos, out = sys.argv[1], sys.argv[2], sys.argv[3]
per = load_tokens([tok_dir], pd.read_parquet(videos))
uids = list(per)
np.savez(out, uids=np.array(uids), P=np.stack([per[u][0] for u in uids]).astype(np.float16), M=np.stack([per[u][1] for u in uids]).astype(np.float32),
         G=np.stack([per[u][2] for u in uids]).astype(np.float16), X=np.stack([per[u][3] for u in uids]).astype(np.float16))
print(out, len(uids))
