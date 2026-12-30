# Robert, 2026-12-23 ~15:00 ET: "yes" to closing the view classifier queues (not "yes, all": the test second reads stay).
import labelbox as lb,os,json,collections,sys
D=os.path.dirname(os.path.abspath(__file__)); c=lb.Client(api_key=open(os.path.expanduser('~/.labelbox_key')).read().strip())
P={"procedure":("cmxho3i9607co07093ijyh1lv",["phase-train-05","phase-train-03","phase-train-04","phase-train-02","phase-train-01"],"phase-train-00",1050),
   "finder":("cmupncdik0diw07xm0v6m05f2",["ivus-oct-06","ivus-oct-07-reupload","ivus-oct-01","ivus-oct-02","ivus-oct-03","ivus-oct-04","ivus-oct-05"],"ivus-oct-00",812)}
for name,(pid,dele,trim,nlab) in P.items():
    p=c.get_project(pid); lab=collections.Counter()
    for l in open(f"{D}/private/{name}_before.ndjson"):
        q=json.loads(l)["projects"][pid]; lab[q["project_details"]["batch_id"]]+=len(q["labels"])
    B={b.name:b for b in p.batches()}; assert p.get_label_count()>=nlab
    for n in dele:
        b=B.get(n)
        if b is None: print(n,"already gone"); continue
        assert lab[b.uid]==0,n
        b.delete(); k=p.get_label_count(); print("deleted",n,b.size,"labels now",k,flush=True); assert k>=nlab
    B[trim].remove_queued_data_rows(); k=p.get_label_count(); print("queue emptied",trim,"labels now",k,flush=True); assert k>=nlab
