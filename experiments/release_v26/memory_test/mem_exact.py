"""Process peak (nvidia-smi) and outputs of the served model on exams of 12 runs. Usage: mem_exact.py CONTAINER_DIR INPUTS_CSV MODE CAP_MIB
MODE: final (container code untouched) | released | bf16 | bf16+K16 | bf16+dec ; CAP_MIB: limit on PyTorch reserved memory (0 = none)."""
import sys,os,threading,subprocess,time
mode,cap=sys.argv[3],int(sys.argv[4]); sys.argv=[sys.argv[0],sys.argv[1],sys.argv[2],"3"]
src=open("/tmp/claude-0/s/636639300746/scratchpad/dicom_e2e.py").read().split("rows=[]")[0]
src=src.replace("r=s.load_model(cfg)","import integrated_multilayer as IML; IML.reduce_inference_memory=lambda m:m; r=s.load_model(cfg)") if mode!="final" else src
exec(src); net=P.models["deepcoro_jepa"]; G=2**20
if mode not in ("released","final"):
    for q in net.enc.modules():
        if type(q) in (torch.nn.Linear,torch.nn.Conv3d,torch.nn.Conv2d): q.to(torch.bfloat16)
if "K16" in mode:
    for blk in net.enc.blocks:
        def grouped(x,mask=None,*ar,_f=blk.forward,**k): return _f(x,mask,*ar,**k) if mask is not None or len(x)<=16 else torch.cat([_f(p,None,*ar,**k) for p in x.split(16)])
        blk.forward=grouped
if "dec" in mode:
    for d in (net.mask_decoder,net.mask_decoder_views):
        def per_run(tok,fr,grid,intermediate=None,_f=d.forward): return torch.cat([_f(tok[v:v+1],fr[v:v+1],grid,intermediate=tuple(x[v:v+1] for x in intermediate)) for v in range(len(tok))])
        d.forward=per_run
torch.cuda.empty_cache()
if cap: torch.cuda.set_per_process_memory_fraction(cap*G/torch.cuda.get_device_properties(0).total_memory)
peak=[0]; stop=[False]; pid=str(os.getpid()); gpu=os.environ["CUDA_VISIBLE_DEVICES"]
def poll():
    while not stop[0]:
        o=subprocess.run(["nvidia-smi","-i",gpu,"--query-gpu=memory.used","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout
        peak[0]=max(peak[0],int(o.split()[0])); time.sleep(.05)
t=threading.Thread(target=poll); t.start()
fs=list(dict.fromkeys(i.path))[:36]; OUT=[]; torch.cuda.reset_peak_memory_stats(); T0=time.time()
try:
    for j in range(3):
        q=PredictRequest(outputMode="JSON",seriesInstanceImages={k:{1:dcm(f,j+1,k)} for k,f in enumerate(fs[12*j:12*j+12])}); a=asyncio.run(s._handle_json_output(q))["predictions"]; assert a["n_videos"]==12; OUT.append({k:v for k,v in a.items() if k!="explainability"})
finally: stop[0]=True; t.join()
f=f"/tmp/claude-0/s/636639300746/scratchpad/memt/ex_{mode}_{cap}.json"; json.dump(OUT,open(f,"w"),default=str,sort_keys=True)
print("RESULT",mode,"cap",cap,"alloc_conf",os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),"passes",OUT[0]["encoder_passes"],"allocated",torch.cuda.max_memory_allocated()//G,"reserved",torch.cuda.max_memory_reserved()//G,"nvidia-smi GPU peak (only process)",peak[0],"MiB, s",round(time.time()-T0))
