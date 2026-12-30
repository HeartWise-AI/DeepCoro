"""rule_exact.md, criterion 1: every output number of the final served code against the released code, same GPU. Usage: confirm_exact.py {diag|post} N cuda:X"""
import sys,json,numpy as np,time,contextlib,io
sys.argv,(kind,n,dev)=[sys.argv[0]],sys.argv[1:4]
import run_val_231 as R
from integrated_multilayer import reduce_inference_memory
keep=R.reduce_inference_memory; R.reduce_inference_memory=lambda m:m; ref=R.load(dev); R.reduce_inference_memory=keep; low=R.load(dev)
assert not getattr(ref,"_inference_memory_reduced",False) and low._inference_memory_reduced
d=R.rows(kind).sample(int(n),random_state=0); t=time.time(); tot=dif=bad=0; mx=0.
for i in range(0,len(d),10):
    with contextlib.redirect_stdout(io.StringIO()): a,b=(R.predict(m,d.iloc[i:i+10],dev) for m in (ref,low))
    assert list(a.columns)==list(b.columns) and list(a.index)==list(b.index); x,y=a.select_dtypes("number").to_numpy(float),b.select_dtypes("number").to_numpy(float); e=~((x==y)|(np.isnan(x)&np.isnan(y))); tot+=x.size; dif+=int(e.sum()); bad+=int(e.any(1).sum()); mx=max(mx,float(np.nanmax(abs(x-y))))
    print(kind,min(i+10,len(d)),"studies, numbers",tot,"different",dif,"studies with a difference",bad,"max",mx,round(time.time()-t),"s",flush=True)
json.dump(dict(kind=kind,studies=len(d),numbers=tot,different=dif,studies_with_difference=bad,max_difference=mx),open(f"result_exact_{kind}.json","w"))
