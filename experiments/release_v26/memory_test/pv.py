"""Classifier 2.0.0: peak memory and outputs, as released vs Linear/Conv weights stored in bf16."""
import sys,subprocess,os,cv2,numpy as np,pandas as pd,torch
sys.path.insert(0,sys.argv[1]); from models.procedure_view import ProcedureViewModel, frames_to_clip
fs=list(dict.fromkeys(pd.read_csv(sys.argv[2],dtype=str).path))[:200]
def rd(p):
    c=cv2.VideoCapture(p); r=[]
    while True:
        ok,x=c.read()
        if not ok: break
        r.append(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY))
    return frames_to_clip(r)
X=[rd(p) for p in fs]; out={}
def smi(): return subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader"],capture_output=True,text=True).stdout
pid=str(os.getpid())
for mode in ("released","bf16"):
    m=ProcedureViewModel("/media/data1/models/DeepCORO_ProcedureView_JEPA/v2/best.pt")
    if mode=="bf16":
        n=0
        for q in m.network.modules():
            if isinstance(q,(torch.nn.Linear,torch.nn.Conv3d,torch.nn.Conv2d)) and not isinstance(q,torch.nn.modules.linear.NonDynamicallyQuantizableLinear):
                q.weight.data=q.weight.data.bfloat16(); n+=1
                if q.bias is not None: q.bias.data=q.bias.data.bfloat16()
        print("layers",n)
    torch.cuda.empty_cache(); res=torch.cuda.memory_allocated()/2**20; torch.cuda.reset_peak_memory_stats()
    o=[m(x[None]) for x in X]; out[mode]={k:np.concatenate([a[k] for a in o]) for k in o[0]}
    print(mode,"resident %.0f peak alloc %.0f reserved %.0f MiB"%(res,torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20),"smi",[l for l in smi().splitlines() if l.startswith(pid)] or smi().replace("\n"," | ")[:200]); del m; torch.cuda.empty_cache()
a,b=out["released"],out["bf16"]; print("videos",len(X),{k:("max diff",float(np.abs(a[k]-b[k]).max())) for k in a}); print("top class changed",{k:int((a[k].argmax(-1)!=b[k].argmax(-1)).sum()) for k in ("phase3","main_structure","projection")})
