import os; os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]="threads;1"
import sys, numpy as np, pandas as pd, cv2, torch, torch.nn.functional as F, time
from multiprocessing import Pool
sys.path[:0]=["/media/data1/models/DeepCoro_Integrated/code_v19/deepcoro_model"]
from integrated_data import clip_indices
X=pd.read_parquet("private/table.parquet"); N=len(X)
def one(i):
    cv2.setNumThreads(1); torch.set_num_threads(1); cap=cv2.VideoCapture(X.path[i]); fr=[]
    while True:
        ok,f=cap.read()
        if not ok: break
        fr.append(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY))
    cap.release()
    if not fr: return i,None,None
    a=np.stack(fr); e=torch.from_numpy(a[clip_indices(fr,"uniform16")]).float(); e=F.interpolate(e[:,None],(224,224),mode="bilinear",align_corners=False)[:,0].round().byte().numpy()
    ix=np.clip(np.round((np.arange(32)+.5)*len(a)/32-.5),0,len(a)-1).astype(int); t=F.interpolate(torch.from_numpy(a[ix]).float()[:,None],(256,256),mode="bilinear",align_corners=False)[:,0].round().byte().numpy()
    return i,e,t
if __name__=="__main__":
    E=np.lib.format.open_memmap("private/eval16.npy","w+",np.uint8,(N,16,224,224)); T=np.lib.format.open_memmap("private/train32.npy","w+",np.uint8,(N,32,256,256)); ok=np.zeros(N,bool); t0=time.time()
    with Pool(8) as p:
        for k,(i,e,t) in enumerate(p.imap_unordered(one,range(N),chunksize=4)):
            if e is not None: E[i]=e; T[i]=t; ok[i]=True
            if k%500==0: print(k,N,f"{(k+1)/(time.time()-t0):.1f}/s",flush=True)
    np.save("private/ok.npy",ok); print("DONE unreadable",int((~ok).sum()),flush=True)
