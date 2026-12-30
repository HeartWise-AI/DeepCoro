"""DeepCORO-JEPA 2.3.0: peak memory and outputs of forward on 12 runs, stage by stage, released vs bf16 Linear/Conv weights in the encoder."""
import sys
sys.argv=[sys.argv[0],sys.argv[1],sys.argv[2],"3",sys.argv[3]]
exec(open("/tmp/claude-0/s/636639300746/scratchpad/dicom_e2e.py").read().split("rows=[]")[0])
mode=sys.argv[4]; net=P.models["deepcoro_jepa"]
if mode!="released":
    n=0
    for q in net.enc.modules():
        if type(q) in (torch.nn.Linear,torch.nn.Conv3d,torch.nn.Conv2d):
            q.weight.data=q.weight.data.bfloat16(); n+=1
            if q.bias is not None: q.bias.data=q.bias.data.bfloat16()
    print("layers",n)

if mode.startswith("small"):
    K=int(mode.split("_")[1]); from models.deepcoro_model import integrated_model as IM
    for blk in net.enc.blocks:
        def grouped(x,mask=None,*ar,_f=blk.forward,**k):
            return _f(x,mask,*ar,**k) if mask is not None or len(x)<=K else torch.cat([_f(p,None,*ar,**k) for p in x.split(K)])
        blk.forward=grouped
    for d in (net.mask_decoder,net.mask_decoder_views):
        def per_run(tok,fr,grid,intermediate=None,_f=d.forward): return torch.cat([_f(tok[v:v+1],fr[v:v+1],grid,intermediate=tuple(x[v:v+1] for x in intermediate)) for v in range(len(tok))])
        d.forward=per_run
torch.cuda.empty_cache(); G=2**20; mb=lambda:(torch.cuda.memory_allocated()//G,torch.cuda.max_memory_allocated()//G)
print(mode,"resident",mb()[0]); log=[]
def wrap(o,n):
    f=getattr(o,n)
    def g(*a,**k):
        b=mb()[0]; torch.cuda.reset_peak_memory_stats(); r=f(*a,**k); log.append((n,b)+mb()); return r
    setattr(o,n,g)
PEAK=[0]
fs=list(dict.fromkeys(i.path))[:36]; OUT=[]
for prof in (False,True):
    if prof: [wrap(net,x) for x in ("encode","decode","_crop_specs","_pool_study","_occluded_inputs")]
    for j in range(3):
        q=PredictRequest(outputMode="JSON",seriesInstanceImages={k:{1:dcm(f,j+1,k)} for k,f in enumerate(fs[12*j:12*j+12])}); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); a=asyncio.run(s._handle_json_output(q))["predictions"]
        if prof: print("stages (name, before, after, peak)",log); log.clear()
        else: print("runs",a["n_videos"],"passes",a["encoder_passes"],"peak alloc",mb()[1],"reserved",torch.cuda.max_memory_reserved()//G); OUT.append({k:v for k,v in a.items() if k!="explainability"})
    if prof: break
json.dump(OUT,open(f"/tmp/claude-0/s/636639300746/scratchpad/memt/out_{mode}.json","w"),default=str,sort_keys=True)
