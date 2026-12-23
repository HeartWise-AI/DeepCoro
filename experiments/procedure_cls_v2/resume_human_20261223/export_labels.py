"""Read-only export of three Labelbox projects -> private tables. Prints aggregates only."""
import labelbox as lb, os, json, collections, pandas as pd
c=lb.Client(api_key=open(os.path.expanduser("~/.labelbox_key")).read().strip())
def flat(cl):
    r={}
    for q in cl:
        if "radio_answer" in q: r[q["value"]]=q["radio_answer"]["value"]
        elif "checklist_answers" in q: r[q["value"]]="|".join(a["value"] for a in q["checklist_answers"])
    return r
for nm,i in (("phase","cmxho3i9607co07093ijyh1lv"),("finder","cmupncdik0diw07xm0v6m05f2"),("ivus_coreg","cmwu6xm3s00y4071s325ic2ho"),("oct_coreg","cmwu6xort01sr07xv904oe8p8")):
    p=c.get_project(i); bn={b.uid:b.name for b in p.batches()}
    t=p.export(params=dict(data_row_details=True,label_details=True,project_details=True)); t.wait_till_done(timeout_seconds=600); R=[]
    for x in t.get_buffered_stream():
        j=x.json
        for q in j["projects"].values():
            for l in q["labels"]:
                a=l.get("annotations",{}); fr=a.get("frames") or {}; obj=collections.Counter(o.get("value") or o.get("name") for f in fr.values() for o in (f.get("objects") or {}).values())
                R.append(dict(gk=j["data_row"].get("global_key"),ext=j["data_row"].get("external_id"),batch=bn.get(q["project_details"].get("batch_id")),reader=l["label_details"]["created_by"].split("@")[0],created=l["label_details"]["created_at"][:19],skipped=l.get("label_details",{}).get("skipped"),objects=json.dumps(obj),**flat(a.get("classifications",[]))))
    d=pd.DataFrame(R); d.to_csv(f"private/{nm}.csv",index=False); print("==",nm,len(d))
    for k in d.columns:
        if k not in("gk","ext","created") and d[k].nunique()<30: print("  ",k,d[k].value_counts(dropna=False).head(12).to_dict())
