import os,sys,base64,asyncio,json,cv2,numpy as np,pandas as pd,pydicom
from io import BytesIO
from pydicom.dataset import FileDataset,FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian
C=sys.argv[1]; os.chdir(C); sys.path.insert(0,C)
import torch, logic
from logic import CustomPredictionService as P
from utils.http_utils import PredictRequest
i=pd.read_csv(sys.argv[2],dtype=str); ref=pd.read_parquet("/volume/DeepCoro/experiments/step3/release_v26/v26_val_predictions.parquet")
def dcm(path,n,k):
    c=cv2.VideoCapture(path); fps=c.get(5) or 15; fr=[]
    while True:
        ok,x=c.read()
        if not ok: break
        fr.append(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY))
    a=np.stack(fr); m=FileMetaDataset(); m.MediaStorageSOPClassUID="1.2.840.10008.5.1.4.1.1.12.1"; m.MediaStorageSOPInstanceUID=f"1.2.3.{n}.{100+k}"; m.TransferSyntaxUID=ExplicitVRLittleEndian
    d=FileDataset(None,{},file_meta=m,preamble=b"\0"*128); d.SOPClassUID=m.MediaStorageSOPClassUID; d.StudyInstanceUID=f"1.2.3.{n}"; d.SeriesInstanceUID=f"1.2.3.{n}.{k}.1"; d.SOPInstanceUID=m.MediaStorageSOPInstanceUID
    d.SeriesNumber=k; d.InstanceNumber=1; d.SeriesTime=f"1010{k:02d}"; d.Modality="XA"; d.Rows,d.Columns=a.shape[1:]; d.NumberOfFrames=len(a); d.SamplesPerPixel=1; d.BitsAllocated=d.BitsStored=8; d.HighBit=7; d.PixelRepresentation=0; d.PhotometricInterpretation="MONOCHROME2"; d.CineRate=int(round(fps)); d.RecommendedDisplayFrameRate=int(round(fps)); d.PixelData=a.tobytes()
    b=BytesIO(); pydicom.dcmwrite(b,d); return base64.b64encode(b.getvalue()).decode()
s=P(); cfg=json.load(open("models/config.json"))
r=s.load_model(cfg)
assert P.is_initialized
rows=[]; diff=[]
for n,(u,g) in enumerate(i.groupby("study_id",sort=False)):
    if n>=int(sys.argv[3]): break
    fs=list(g.path); q=PredictRequest(outputMode="JSON",seriesInstanceImages={k:{1:dcm(f,n+1,k)} for k,f in enumerate(fs[:12])})
    torch.cuda.reset_peak_memory_stats(); a=asyncio.run(s._handle_json_output(q)); p=a["predictions"]; w=ref.loc[u]
    sg=p["segments"]; dp=[abs(v["prob_significant"]-w[f"{x}_bin"]) for x,v in sg.items()]; ds=[abs(v["stenosis_pct"]-w[f"{x}_sev"]) for x,v in sg.items()]; do=[abs(v["occluded_prob"]-w[f"{x}_occluded"]) for x,v in sg.items()]
    fl=sum(v["significant"]!=(w[f"{x}_bin"]>v["prob_threshold"]) for x,v in sg.items() if x!="lvp"); h=asyncio.run(s._handle_html_output(q))
    print(n+1,"runs",p["n_videos"],"passes",p["encoder_passes"],p["model_version"],"max diff P %.4f stenosis %.2f occl %.4f"%(max(dp),max(ds),max(do)),"calls changed",fl,"html",len(h["htmlBase64"])>1000,"explained",len(p["explainability"]),"GB %.1f"%(torch.cuda.max_memory_allocated()/1e9))
