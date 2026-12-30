"""Container 2.3.0: example response / report (INVENTED network outputs, no patient), openapi.json, stored 2.2.14 fixture, v26 thresholds excerpt. Run once in the container folder."""
import base64, json, math, shutil, sys
from pathlib import Path
import torch
R=Path.cwd(); sys.path[:0]=[str(R),str(R/"tests")]
from logic import CustomPredictionService as S
from test_logic_units import GROUPS
V=Path("/media/data1/models/DeepCoro_Integrated/v26"); EX=R/"docs/examples"; FX=R/"tests/fixtures"
if not (FX/"stored_v19_2.2.14_response.json").exists():
    shutil.copy(EX/"predict_response_json.json",FX/"stored_v19_2.2.14_response.json"); shutil.copy(EX/"predict_report.html",FX/"stored_v19_2.2.14_report.html")
raw=json.load(open(V/"thresholds.json")); info=json.load(open(R/"data/model_info.json")); cfg=json.load(open(R/"models/config.json"))
json.dump({"source":f"thresholds.json of heartwise/DeepCORO_JEPA@{info['provenance']['modelRevision']} (tag v26.1), balanced point per segment","weights_sha256":raw["weights_sha256"],"prob_significant":{g:raw["thresholds"][f"{g}_prob_significant"]["balanced"] for g in GROUPS}},open(FX/"v26_1_thresholds_excerpt.json","w"),indent=2); open(FX/"v26_1_thresholds_excerpt.json","a").write("\n")
T=S.load_thresholds(V,cfg["Thresholds"],GROUPS,physiology=True,lesion=True,weights_sha256=raw["weights_sha256"],dominance=True,occluded=True,procedure=True)
f=lambda d,base: torch.tensor([float(d.get(g,base)) for g in GROUPS]); logit=lambda p: torch.tensor([math.log(p/(1-p))])
res=dict(encoder_passes=2,severity=f(dict(mid_lad=52,prox_lad=26,dist_lad=14,D1=33,D2=18,prox_lcx=17,mid_lcx=12,om1=29,om2=16,prox_rca=24,mid_rca=55,dist_rca=21,left_main=9,pda=13),7),
 binary_probability=f(dict(mid_lad=.82,prox_lad=.11,D1=.24,om1=.21,prox_rca=.08,mid_rca=.74,dist_rca=.05,D2=.04),.012),
 lesion_calcif_probability=f(dict(mid_lad=.44,prox_lad=.28),.02),lesion_thrombus_probability=f({},.002),lesion_cto_probability=f(dict(mid_rca=.36,dist_rca=.05),.004),
 occluded_probability=f(dict(mid_rca=.71,dist_rca=.3,mid_lad=.12),.03),stent_probability=f(dict(prox_rca=.16),.01),dominance_probability=torch.tensor([.012]),
 lesion_calcif_study_logit=logit(.52),lesion_thrombus_study_logit=logit(.006),lesion_cto_study_logit=logit(.41),physiology=dict(ffr=torch.tensor([.774]),ifr=torch.tensor([.861]),ffr_logit=logit(.71),ifr_logit=logit(.68)))
p=S.postprocess(GROUPS,res,7,T,model_version="v26",unsupported=("lvp",),severe_anchor=True,possible_state=True); p["explainability"]=[]; S.apply_side_check(p,None,[],None); S.add_final_reading(p,enabled=True)
sv=S.__new__(S); old=json.load(open(FX/"stored_v19_2.2.14_response.json")); data=json.loads(json.dumps({"predictions":S.public(p),"diagnosis":sv.diagnosis_text(p),"modelRecommendations":S.recommendations(p)}))
data={k:data[k] for k in old["data"]}
print("KEYS",set(data["predictions"])^set(old["data"]["predictions"]))
assert set(data["predictions"])==set(old["data"]["predictions"]),set(data["predictions"])^set(old["data"]["predictions"])
assert all(set(a)==set(old["data"]["predictions"]["segments"][g]) for g,a in data["predictions"]["segments"].items())
new={**{k:old[k] for k in old if k!="data"},"data":data}; txt=(EX/"predict_response_json.json").read_text(); ind=2 if txt.startswith('{\n  "') else None
(EX/"predict_response_json.json").write_text(json.dumps(new,indent=ind,ensure_ascii="\\u" in txt)+("\n" if txt.endswith("\n") else ""))
from report_input import predictions_of
html=S.report_html(predictions_of(data)); (EX/"predict_report.html").write_text(html+"\n",encoding="utf-8")
import subprocess
O=R/"docs/openapi.json"; t=subprocess.check_output(["git","show","75b5eb6:./docs/openapi.json"],text=True); d=json.loads(t); d["info"]["version"]="2.3.0"; d["info"]["description"]=d["info"]["description"].replace("(model v19)","(model v26)")
for k in ("model_info","model_facts"): d["paths"]["/inference/"+k.replace("_","-")]["get"]["responses"]["200"]["content"]["application/json"]["example"]["data"]=json.load(open(R/f"data/{k}.json",encoding="utf-8"))
e=d["paths"]["/inference/predict"]["post"]["responses"]["200"]["content"]["application/json"]["examples"]; e["JSON"]["value"]=new; e["HTML"]["value"]["data"]["htmlBase64"]=base64.b64encode(html.encode()).decode()
r=d["paths"]["/inference/render-report"]["post"]; r["responses"]["200"]["content"]["application/json"]["example"]["data"]["modelVersion"]="2.3.0"
x=d["components"]["schemas"]["RenderReportResponse"]["properties"]["reportModelVersion"]; assert "v19-cal2 for a result of this version" in x["description"]; x["description"]=x["description"].replace("v19-cal2 for a result of this version","v26-cal2 for a result of this version, v19-cal2 for 2.2.2 to 2.2.14")
O.write_text(json.dumps(d,indent=2 if t.startswith('{\n  "') else None,ensure_ascii="\\u" in t)+("\n" if t.endswith("\n") else ""),encoding="utf-8")
print("EXAMPLE_DONE",{g:(v.get("display_pct"),v.get("display_state")) for g,v in data["predictions"]["segments"].items()}); print(data["diagnosis"][:900])
import re
def left(o,q=""):
    if isinstance(o,dict): [left(v,q+"/"+k) for k,v in o.items()]
    elif isinstance(o,list): [left(v,q+f"[{i}]") for i,v in enumerate(o)]
    elif isinstance(o,str) and "/example" not in q and re.search(r"v19|0\.50\b|0\.0891|0\.40\b|ppv50-1|cir1",o): print("LEFT",q,":",[o[max(0,m.start()-70):m.end()+50] for m in re.finditer(r"v19|0\.50\b|0\.0891|0\.40\b|ppv50-1|cir1",o)][:4])
left(d)
t=O.read_text(encoding="utf-8")
for a,b in (("v19 from 2.2.0; it selects","v19 from 2.2.0, v26 from 2.3.0; it selects"),("data/stenosis_display.json for v19,","data/stenosis_display.json for v26,"),("dominance_left_threshold (0.0204 for v19)",f"dominance_left_threshold ({raw['thresholds']['dominance_left_prob']['balanced']} for v26)"),("is therefore never drawn with the v19 mapping","is therefore never drawn with the v26 mapping"),("A v13 or v15 result","A v13, v15 or v19 result"),("occluded_threshold.threshold 0.50","occluded_threshold.threshold (0.45 for v26, 0.50 for v19)")):
    assert a in t,a; t=t.replace(a,b)
O.write_text(t,encoding="utf-8")
