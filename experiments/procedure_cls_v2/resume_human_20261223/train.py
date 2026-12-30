"""python train.py ARM FOLD   ARM: BASE CTL NEW ; needs private/{table.parquet,eval16.npy,train32.npy,ok.npy}. Aggregates only in the log."""
import os, sys, json, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path[:0]=["/media/data1/models/DeepCORO_ProcedureView_JEPA/v2"]
from train_v2 import Model, HEADS, CE, BCE, targets, loss_fn, metrics
ARM, FOLD = sys.argv[1], int(sys.argv[2]); assert ARM in ("BASE","CTL","NEW"); SMOKE = os.environ.get("SMOKE"); dev="cuda"; torch.manual_seed(FOLD); torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(14e9/torch.cuda.get_device_properties(0).total_memory)
X=pd.read_parquet("private/table.parquet"); ok=np.load("private/ok.npy"); E=np.load("private/eval16.npy",mmap_mode="r"); T32=np.load("private/train32.npy",mmap_mode="r")
CK="/media/data1/models/DeepCORO_ProcedureView_JEPA/v2/best.pt"; X["StudyInstanceUID"]=X.study
rep=np.where((X.origin=="replay")&ok)[0]; val=np.where((X.origin=="val")&ok)[0]; hum=np.where(X.origin.isin(["phase","finder"])&ok)[0]
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.m=Model(6,None); s.m.load_state_dict(torch.load(CK,map_location="cpu"),strict=True); s.q=nn.Parameter(s.m.probe.q.data[:,list(HEADS).index("stent_soft")].clone()[:,None].repeat(1,2,1)); s.h=nn.ModuleList([nn.Linear(512,1),nn.Linear(512,1)])
    def forward(s,x):
        from train_v2 import normalize_clip
        t=s.m.enc(normalize_clip(x)); b=t.shape[0]; t=t.reshape(b,4,2,196,1024).mean(2).reshape(b,784,1024); p=s.m.probe
        z=(p.inp(t.float()).view(b,4,p.ns,-1)+p.pos_s+p.pos_t).flatten(1,2); q=torch.cat([p.q,s.q],1).expand(b,-1,-1)
        for blk in p.blocks: q=blk(q,z)
        q=p.norm(q); o={k:p.out[k](q[:,i]) for i,k in enumerate(HEADS)}; o["imaging"]=s.h[0](q[:,-2]); o["old_stent"]=s.h[1](q[:,-1]); return o
net=Net().to(dev); L=X
if ARM!="BASE":
    H=hum[(X.fold.values[hum]!=FOLD)&np.isin(X.role.values[hum],["train"])]
    rng=np.random.default_rng(7); order=rng.permutation(rep); steps=len(order)//8
    if SMOKE: steps=8
    hr=np.random.default_rng(100+FOLD); hs=np.concatenate([hr.permutation(H) for _ in range(2*steps//max(len(H),1)+1)])[:2*steps] if ARM!="CTL" else None
    man=pd.read_parquet("/media/data1/ravram/DeepCORO_Videos/procedure_phase_train_v1/manifest_v2_private.parquet"); W={}
    for k,n in CE.items():
        y=man[k].values[man.Split.values=="train"]; c=np.array([(y==j).sum() for j in range(n)],float); w=np.where(c>0,1/np.sqrt(np.maximum(c,1)),0); W[k]=torch.tensor(w/w[c>0].mean(),dtype=torch.float32,device=dev)
    Y,T,A,AM=targets(L,dev); Wc=torch.from_numpy(L.phase_conf.values.astype(np.float32)); IM=torch.tensor(L.imaging.values.astype(np.float32)); OS=torch.tensor(L.old_stent.values.astype(np.float32))
    pw={k:torch.tensor(float((v[H]==0).sum()/max((v[H]==1).sum(),1))**.5,device=dev) for k,v in (("imaging",IM),("old_stent",OS))}
    enc=[p for p in net.m.enc.parameters() if p.requires_grad]; prb=list(net.m.probe.parameters())+[net.q]
    opt=torch.optim.AdamW([dict(params=enc,lr=5e-6),dict(params=prb,lr=2.5e-5),dict(params=net.h.parameters(),lr=5e-4)],weight_decay=.05); sch=torch.optim.lr_scheduler.OneCycleLR(opt,[5e-6,2.5e-5,5e-4],total_steps=steps//4+1,pct_start=.1)
    ar=np.random.default_rng(1000+FOLD)
    def aug(i):
        x=torch.from_numpy(np.asarray(T32[i][np.arange(16)*2+ar.integers(0,2,16)])).to(dev).float()/255; s=np.sqrt(ar.uniform(.8,1)); c=int(256*s); y0,x0=ar.integers(0,257-c,2); x=x[:,y0:y0+c,x0:x0+c]
        x=((x-x.mean())*ar.uniform(.9,1.1)+x.mean()+ar.uniform(-.1,.1)*x.std()).clamp(0,1); return F.interpolate(x[:,None],(224,224),mode="bilinear",align_corners=False)[:,0]
    net.train(); t0=time.time(); tl=0
    for s in range(steps):
        b=order[s*8:s*8+8]
        if hs is not None: b=np.concatenate([b,hs[2*s:2*s+2]])
        x=torch.stack([aug(i) for i in b])
        with torch.autocast("cuda",dtype=torch.bfloat16): o=net(x)
        def part(ii,jj): return loss_fn({k:o[k][ii] for k in HEADS},b[ii],Y,T,A,AM,Wc,W,dev)
        loss=part(np.arange(8),None)
        if len(b)>8:
            loss=loss+.5*part(np.arange(8,len(b)),None)
            for k,v in (("imaging",IM),("old_stent",OS)):
                y=v[b].to(dev); mk=~torch.isnan(y)
                if mk.any(): loss=loss+F.binary_cross_entropy_with_logits(o[k][mk,0].float(),y[mk],pos_weight=pw[k])
        else: loss=loss+0*(o["imaging"].sum()+o["old_stent"].sum())
        assert torch.isfinite(loss); (loss/4).backward(); tl+=loss.item()
        if (s+1)%4==0: nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        if s%100==0: print(ARM,FOLD,s,steps,f"loss {tl/(s+1):.3f} {time.time()-t0:.0f}s peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB",flush=True)
@torch.no_grad()
def pred(ix):
    net.eval(); O={k:[] for k in [*HEADS,"imaging","old_stent"]}
    for i in range(0,len(ix),16):
        x=torch.from_numpy(np.asarray(E[ix[i:i+16]])).to(dev).float()/255
        with torch.autocast("cuda",dtype=torch.bfloat16): o=net(x)
        for k in O: z=o[k].float(); O[k].append((z.softmax(-1) if k in CE else z.sigmoid()[:,0] if k in BCE or k in("imaging","old_stent") else z).cpu().numpy())
    return {k:np.concatenate(v) for k,v in O.items()}
ev=hum if ARM in("BASE","CTL") else hum[X.fold.values[hum]==FOLD]
if SMOKE: ev,val=ev[:32],val[:400]
os.makedirs("private/pred",exist_ok=True); tag=f"{ARM}_{FOLD}"+("_smoke" if SMOKE else ""); np.savez(f"private/pred/{tag}.npz",ix=ev,**pred(ev))
if ARM in("BASE","CTL") or FOLD==0 or SMOKE: r=metrics(pred(val),X.iloc[val]); json.dump(r,open(f"val_{tag}.json","w"),indent=1); print("VAL",{k:r[k] for k in("phase_bacc","device_auroc","structure_acc","left_right_swap","contrast_auroc","stent_auroc","projection_acc")})
print("DONE",tag,flush=True)
