"""Separate all18 anatomical-mask measurements and explicit Step4 coverage.

This exporter never changes the live38D physiology vector, never reads a lesion
decoder, and never asserts validated QCA/QFR/TIMI performance. It exports widths,
local-reference narrowing, contiguous lesion length and visible downstream path
length per anatomical segment. Millimetres require observed metadata and a
known mask/native pixel transform; unknown calibration stays NaN.

DICOM conventions: https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_10.7.html
Cine timing: https://dicom.nema.org/medical/dicom/2025e/output/chtml/part03/sect_C.7.6.5.html
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import pydicom
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from integrated_model import ALL_SEGMENTS, SEGMENT_CLASSES

DOMAIN={
    "prox_rca":(1,2,3),"mid_rca":(1,2,3),"dist_rca":(1,2,3),
    "prox_lad":(6,7,8),"mid_lad":(6,7,8),"dist_lad":(6,7,8),
    "prox_lcx":(13,16),"mid_lcx":(13,16),"dist_lcx":(13,16),
}
LIMITATIONS=[
    "All diameters are anatomical-mask width proxies, without manual QCA validation.",
    "2D overlap, foreshortening, segmentation/catheter errors and pixel quantization are unresolved.",
    "Reference diameter is a local80th-percentile envelope; diffuse disease can be underestimated.",
    "Downstream length covers the visible measured branch, not the entire coronary network.",
    "Mid LCX lacks a dedicated mask class and overlaps proximal/distal LCX unions.",
    "Main-vessel disconnected masks and branch unions can omit clinically relevant portions.",
    "Metadata-supported patient-plane calibration is not catheter/fiducial clinical validation.",
    "Matching native/mask dimensions assumes the AVI preserved the full field of view; export transforms are not independently validated.",
    "Cached peak-frame geometry does not identify contrast arrival or validated TIMI frame count.",
]


def branch_path(mask):
    """Double-sweep geodesic path through the dominant connected component."""
    components,n=ndimage.label(mask,np.ones((3,3)))
    if not n:return None
    sizes=np.bincount(components.ravel());sizes[0]=0
    if sizes.max()<20:return None
    dominant=components==sizes.argmax();coords=np.argwhere(skeletonize(dominant))
    if len(coords)<6:return None
    nodes=np.full(mask.shape,-1,np.int32);nodes[tuple(coords.T)]=np.arange(len(coords))
    sources=[];targets=[];weights=[]
    for dy,dx in ((0,1),(1,-1),(1,0),(1,1)):
        yy,xx=coords[:,0]+dy,coords[:,1]+dx
        ok=(yy>=0)&(yy<mask.shape[0])&(xx>=0)&(xx<mask.shape[1]);a=np.flatnonzero(ok);b=nodes[yy[ok],xx[ok]]
        ok=b>=0;a,b=a[ok],b[ok]
        sources.extend((a,b));targets.extend((b,a));weights.extend((np.full(len(a),np.hypot(dy,dx)),)*2)
    graph=coo_matrix((np.concatenate(weights),(np.concatenate(sources),np.concatenate(targets))),shape=(len(coords),len(coords))).tocsr()
    dist=dijkstra(graph,directed=False,indices=0);a=np.argmax(np.where(np.isfinite(dist),dist,-1))
    dist,previous=dijkstra(graph,directed=False,indices=a,return_predecessors=True);b=np.argmax(np.where(np.isfinite(dist),dist,-1))
    path=[b]
    while path[-1]!=a:
        predecessor=int(previous[path[-1]])
        if predecessor<0:return None
        path.append(predecessor)
    return coords[np.asarray(path[::-1])],int(n),float(sizes.max()/max(mask.sum(),1))


def distance_axis(coords,spacing=(1.,1.)):
    return np.r_[0,np.cumsum(np.linalg.norm(np.diff(coords,axis=0)*np.asarray(spacing)[None],axis=1))]


def segment_measurements(lab,spacing_mm=None,return_profiles=False):
    """Pure anatomy input; no stenosis-channel probabilities or agreement maps."""
    lab=np.asarray(lab);vessel=lab>0
    radius_px=ndimage.distance_transform_edt(vessel)
    radius_mm=ndimage.distance_transform_edt(vessel,sampling=spacing_mm) if spacing_mm is not None else None
    path_cache={};rows=[];profiles={}
    for group in ALL_SEGMENTS:
        cls=SEGMENT_CLASSES[group];domain=DOMAIN.get(group,cls)
        if domain not in path_cache:path_cache[domain]=branch_path(np.isin(lab,domain))
        result=path_cache[domain]
        if result is None:continue
        path,component_count,component_fraction=result
        classes=lab[tuple(path.T)]
        # Main-vessel classes encode proximal->distal order; branch orientation
        # otherwise remains a geometric convention and is flagged explicitly.
        oriented=group in DOMAIN
        edge=max(1,len(path)//10)
        if oriented and classes[:edge].mean()>classes[-edge:].mean():path=path[::-1].copy();classes=classes[::-1].copy()
        diam=2*radius_px[tuple(path.T)]
        diam=ndimage.gaussian_filter1d(ndimage.median_filter(diam,size=3),.6)
        trim=min(3,max(1,len(path)//20))
        if len(path)<=2*trim+3:continue
        path,classes,diam=path[trim:-trim],classes[trim:-trim],diam[trim:-trim]
        target=np.isin(classes,cls)
        if target.sum()<4:continue
        s=distance_axis(path);window=max(9,(len(path)//3)|1)
        reference=ndimage.percentile_filter(diam,80,size=window,mode="nearest")
        reference=np.maximum(ndimage.gaussian_filter1d(reference,max(1,window/8)),diam)
        narrowing=np.clip(1-diam/np.maximum(reference,1e-6),0,1)
        peak=int(np.argmax(np.where(target,narrowing,-1)))
        minimum=int(np.argmin(np.where(target,diam,np.inf)))
        local=(narrowing>=.30)&target;labels,n=ndimage.label(local)
        lesion=(labels==labels[peak]) if local[peak] else np.zeros(len(path),bool)
        ds=np.r_[np.diff(s),np.median(np.diff(s)) if len(s)>1 else 1.]
        path_mm=distance_axis(path,spacing_mm) if spacing_mm is not None else None
        if spacing_mm is not None:
            # Anisotropic physical radius is sampled independently, then filtered.
            dmm=2*radius_mm[tuple(path.T)];dmm=ndimage.gaussian_filter1d(ndimage.median_filter(dmm,3),.6)
            refmm=ndimage.percentile_filter(dmm,80,size=window,mode="nearest")
            refmm=np.maximum(ndimage.gaussian_filter1d(refmm,max(1,window/8)),dmm)
            dsm=np.r_[np.diff(path_mm),np.median(np.diff(path_mm))]
        else:dmm=refmm=dsm=None
        row=dict(segment=group,mask_classes=",".join(map(str,cls)),path_domain=",".join(map(str,domain)),
            target_path_pixels=int(target.sum()),component_count=component_count,dominant_component_fraction=component_fraction,
            minimum_mask_width_px=float(diam[minimum]),reference_at_minimum_px=float(reference[minimum]),
            diameter_at_max_narrowing_px=float(diam[peak]),reference_diameter_px=float(reference[peak]),
            diameter_narrowing_percent=float(narrowing[peak]*100),lesion30_length_px=float(ds[lesion].sum()),
            total_narrow30_length_px=float(ds[local].sum()),visible_downstream_length_px=float(s[-1]-s[peak]),
            visible_segment_length_px=float(ds[target].sum()),
            min_lumen_diameter_mm=float(dmm[minimum]) if dmm is not None else np.nan,
            reference_diameter_mm=float(refmm[peak]) if refmm is not None else np.nan,
            lesion30_length_mm=float(dsm[lesion].sum()) if dsm is not None else np.nan,
            visible_downstream_length_mm=float(path_mm[-1]-path_mm[peak]) if path_mm is not None else np.nan,
            calibrated_mm_available=spacing_mm is not None,clinical_measurement_validated=False,
            downstream_orientation="proximal_to_distal_mask_class_order" if oriented else "unverified_branch_orientation",
            segment_mapping_ambiguous=group=="mid_lcx",multi_branch_group=len(cls)>1 and group not in DOMAIN,
            downstream_scope="visible dominant branch only",measurement_type="anatomical mask width proxy")
        rows.append(row)
        if return_profiles:profiles[group]=dict(path=path,s=s,diameter=diam,reference=reference,peak=peak,target=target)
    return (rows,profiles) if return_profiles else rows


def read_native_metadata(path,mask_shape):
    info=dict(calibration_status="unknown",calibration_valid=False,mm_per_mask_y=np.nan,mm_per_mask_x=np.nan,
              calibration_clinically_validated=False,mask_native_transform_verified=False,mask_native_grid_matches=False,
              dicom_rows=None,dicom_columns=None,dicom_frames=None,dicom_frame_time_ms=None,
              dicom_clock_source="unknown",dicom_relative_seconds=None)
    try:
        ds=pydicom.dcmread(path,stop_before_pixels=True,specific_tags=["Rows","Columns","NumberOfFrames","ImagerPixelSpacing",
                "PixelSpacing","PixelSpacingCalibrationType","DistanceSourceToPatient","DistanceSourceToDetector",
                "FrameTime","FrameTimeVector","FrameIncrementPointer"])
        native=(int(ds.Rows),int(ds.Columns));info.update(dicom_rows=native[0],dicom_columns=native[1])
        info["mask_native_grid_matches"]=tuple(mask_shape)==native
        if tuple(mask_shape)!=native:
            info["calibration_status"]="unknown_export_resize_or_crop_transform"
        else:
            ctype=str(getattr(ds,"PixelSpacingCalibrationType",""))
            if ctype in ("GEOMETRY","FIDUCIAL") and hasattr(ds,"PixelSpacing"):
                y,x=map(float,ds.PixelSpacing);method="observed_"+ctype.lower()+"_pixelspacing"
            elif hasattr(ds,"ImagerPixelSpacing") and hasattr(ds,"DistanceSourceToPatient") and hasattr(ds,"DistanceSourceToDetector"):
                ratio=float(ds.DistanceSourceToPatient)/float(ds.DistanceSourceToDetector)
                y,x=[float(v)*ratio for v in ds.ImagerPixelSpacing];method="observed_metadata_patient_plane_estimate_same_grid_assumed"
                if not 0<ratio<1:y=x=np.nan
            else:y=x=np.nan;method="unknown_missing_calibration_tags"
            if np.isfinite(y) and np.isfinite(x) and 0<y<2 and 0<x<2:
                info.update(calibration_status=method,calibration_valid=True,mm_per_mask_y=y,mm_per_mask_x=x)
            else:info["calibration_status"]=method
        n=int(getattr(ds,"NumberOfFrames",1));info["dicom_frames"]=n
        raw_pointer=getattr(ds,"FrameIncrementPointer",[])
        if isinstance(raw_pointer,int):raw_pointer=[raw_pointer]
        pointer={int(x) for x in raw_pointer}
        if 0x00181065 in pointer and hasattr(ds,"FrameTimeVector"):
            vector=np.asarray(ds.FrameTimeVector,dtype=float)
            if len(vector)==n and np.isfinite(vector).all() and abs(vector[0])<1e-6 and np.all(vector[1:]>0):
                info["dicom_relative_seconds"]=np.cumsum(vector)/1000;info["dicom_clock_source"]="FrameTimeVector"
        if info["dicom_relative_seconds"] is None and 0x00181063 in pointer and hasattr(ds,"FrameTime"):
            ft=float(ds.FrameTime)
            if np.isfinite(ft) and ft>0:
                info["dicom_relative_seconds"]=np.arange(n)*ft/1000;info["dicom_clock_source"]="FrameTime"
                info["dicom_frame_time_ms"]=ft
    except Exception as exc:
        info["metadata_error"]=f"{type(exc).__name__}: {str(exc)[:120]}"
    return info


def onset_interval(area,times,min_peak=50):
    area=np.asarray(area,dtype=float)
    if area.max()<min_peak:return None
    idx=int(np.argmax(area>=.30*area.max()))
    return dict(lower=float(times[idx-1]) if idx else np.nan,upper=float(times[idx]),left_censored=idx==0,index=idx)


def filling_proxies(counts,avi_fps,metadata):
    n=len(counts);valid_fps=np.isfinite(avi_fps) and avi_fps>0
    dtime=metadata.get("dicom_relative_seconds")
    if dtime is not None and len(dtime)==n:
        times=np.asarray(dtime);basis="DICOM "+metadata["dicom_clock_source"]+"; same frame count/order assumed"
    elif valid_fps:
        times=np.arange(n)/avi_fps;basis="encoded AVI FPS; DICOM frame mapping unknown"
    else:
        return [dict(segment=g,status="unknown_frame_clock",delay_seconds=np.nan,time_basis="unknown",timi_validated=False) for g in ALL_SEGMENTS]
    rows=[]
    for group in ALL_SEGMENTS:
        cls=SEGMENT_CLASSES[group]
        reference=(1,) if group in ("prox_rca","mid_rca","dist_rca","pda","posterolateral") else (13,) if group in ("prox_lcx","mid_lcx","dist_lcx","om1","om2","lvp") else (5,6)
        proximal=onset_interval(counts[:,reference].sum(1),times);target=onset_interval(counts[:,cls].sum(1),times)
        row=dict(segment=group,source="dense per-native-AVI-frame anatomical area cache",n_frames=n,encoded_avi_fps=float(avi_fps) if valid_fps else np.nan,
                 time_basis=basis,physical_frame_mapping_verified=False,timi_validated=False,method="30% of own peak segmented area, relative to proximal onset",
                 status="unavailable_vessel_or_reference",delay_seconds=np.nan,delay_lower_seconds=np.nan,delay_upper_seconds=np.nan)
        if proximal is not None and target is not None:
            row.update(status="censored_arrival_proxy" if proximal["left_censored"] or target["left_censored"] else "sampled_arrival_proxy",
                       proximal_left_censored=proximal["left_censored"],target_left_censored=target["left_censored"],
                       delay_seconds=target["upper"]-proximal["upper"] if not (proximal["left_censored"] or target["left_censored"]) else np.nan,
                       delay_lower_seconds=target["lower"]-proximal["upper"] if np.isfinite(target["lower"]) else np.nan,
                       delay_upper_seconds=target["upper"]-proximal["lower"] if np.isfinite(proximal["lower"]) else np.nan)
        rows.append(row)
    return rows


def worker(job):
    row,map_path,filling_path=job
    try:
        with np.load(map_path) as z:labs=z["lab"];indices=z["frame_idx"]
        metadata=read_native_metadata(row["DICOMPath"],labs.shape[-2:])
        spacing=(metadata["mm_per_mask_y"],metadata["mm_per_mask_x"]) if metadata["calibration_valid"] else None
        records=[]
        public={k:v for k,v in metadata.items() if k!="dicom_relative_seconds"}
        for lab,frame in zip(labs,indices):
            records.extend(dict(StudyInstanceUID=row["StudyInstanceUID"],FileName=row["FileName"],frame=int(frame),map_file=str(map_path),
                                **public,**m) for m in segment_measurements(lab,spacing))
        filling=[]
        if filling_path is not None:
            with np.load(filling_path) as z:counts=z["counts"];fps=float(z["fps"])
            filling=[dict(StudyInstanceUID=row["StudyInstanceUID"],FileName=row["FileName"],**x) for x in filling_proxies(counts,fps,metadata)]
        status=dict(FileName=row["FileName"],ok=True,measured_segments=len({x["segment"] for x in records}),
                    calibration_status=metadata["calibration_status"],calibration_valid=metadata["calibration_valid"],
                    dense_filling_cache=filling_path is not None)
        return records,filling,status
    except Exception as exc:return [],[],dict(FileName=row["FileName"],ok=False,error=f"{type(exc).__name__}: {str(exc)[:160]}")


def synthetic_checks():
    lab=np.zeros((160,260),np.uint8);lab[70:90,20:90]=6;lab[70:90,90:170]=7;lab[70:90,170:240]=8
    uniform={x["segment"]:x for x in segment_measurements(lab,(.2,.2))}
    assert all(uniform[g]["diameter_narrowing_percent"]<5 for g in ("prox_lad","mid_lad","dist_lad"))
    narrow=lab.copy();narrow[70:75,115:145]=0;narrow[85:90,115:145]=0
    measured={x["segment"]:x for x in segment_measurements(narrow,(.2,.2))}
    assert 40<measured["mid_lad"]["diameter_narrowing_percent"]<60
    assert abs(measured["mid_lad"]["min_lumen_diameter_mm"]-2)<.4
    unknown={x["segment"]:x for x in segment_measurements(narrow)}
    assert np.isnan(unknown["mid_lad"]["min_lumen_diameter_mm"])
    counts=np.zeros((20,26));counts[4:,6]=100;counts[8:,7]=100;counts[12:,8]=100
    timing={x["segment"]:x for x in filling_proxies(counts,10,{})}
    assert abs(timing["dist_lad"]["delay_seconds"]-.8)<1e-6
    assert filling_proxies(counts,np.nan,{})[0]["status"]=="unknown_frame_clock"
    return dict(uniform_segment_boundary_false_narrowing=False,synthetic_50_percent_narrowing=measured["mid_lad"]["diameter_narrowing_percent"],
                synthetic_mld_mm=measured["mid_lad"]["min_lumen_diameter_mm"],unknown_calibration_stays_nan=True,
                synthetic_distal_arrival_delay_seconds=timing["dist_lad"]["delay_seconds"],timi_validation_claimed=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",default="physiology_canonical_geometry_v1");p.add_argument("--out",default="measurements_segment_pilot_v1")
    p.add_argument("--map-dirs",nargs="+",default=["feats_v1_phys","feats_v1_pilot","feats_v1_val","feats_v1_test"])
    p.add_argument("--filling-dir",default="filling_v1");p.add_argument("--limit",type=int,default=1000)
    p.add_argument("--workers",type=int,default=4);p.add_argument("--wandb",action="store_true");p.add_argument("--synthetic-only",action="store_true")
    a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=True);start=time.time();checks=synthetic_checks()
    (out/"measurements_export_source.py").write_bytes(Path(__file__).read_bytes())
    (out/"synthetic_checks.json").write_text(json.dumps(checks,indent=2)+"\n");print(json.dumps(checks),flush=True)
    if a.synthetic_only:return
    from fit_heads import P
    labels=pd.read_parquet(Path(a.cohort)/"strict_labels.parquet")
    source=pd.read_parquet(P,columns=["StudyInstanceUID","FileName","DICOMPath","status"])
    source=source[source.StudyInstanceUID.isin(labels.StudyInstanceUID)&source.status.eq("diagnostic")].drop_duplicates("FileName")
    lookup={p.stem:p for d in a.map_dirs for p in (Path(d)/"maps").glob("*.npz")}
    # Deterministic path-hash sampling is independent of physiology outcomes.
    source["stem"]=source.FileName.map(lambda f:Path(f).name.replace(".dcm.avi",""));source=source[source.stem.isin(lookup)].copy()
    source["sampling_hash"]=source.FileName.map(lambda f:hashlib.sha256(f.encode()).hexdigest());source=source.sort_values("sampling_hash")
    if a.limit:source=source.head(a.limit)
    jobs=[(r,lookup[r["stem"]],Path(a.filling_dir)/(r["stem"]+".npz") if (Path(a.filling_dir)/(r["stem"]+".npz")).exists() else None) for r in source.to_dict("records")]
    source[["StudyInstanceUID","FileName","DICOMPath","stem","sampling_hash"]].to_parquet(out/"input_inventory.parquet",index=False)
    run=None
    if a.wandb:
        import wandb
        run=wandb.init(entity="mhi_ai",project="deepcoro-segmentation",group="step4-measurements",name=out.name,dir=str(out),
            config=vars(a)|dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),separate_from_live_geometry=True,manual_qca_validated=False,timi_validated=False,limitations=LIMITATIONS,
                                input_inventory_sha256=hashlib.sha256((out/"input_inventory.parquet").read_bytes()).hexdigest(),
                                mask_lineage="cached external anatomical ensemble; reference exporter, not integrated deployment inference",
                                millimetres="metadata-supported patient-plane estimate; pixel-grid match assumes unverified full-field export transform"))
        (out/"wandb_url.txt").write_text(run.url+"\n")
    geometry=[];filling=[];statuses=[]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i,(g,t,s) in enumerate(pool.imap(worker,jobs,chunksize=2),1):
            geometry.extend(g);filling.extend(t);statuses.append(s)
            if i%100==0:print(f"{i}/{len(jobs)} videos; {len(geometry)} segment/frame measurements; {time.time()-start:.1f}s",flush=True)
    g=pd.DataFrame(geometry);t=pd.DataFrame(filling);s=pd.DataFrame(statuses)
    g.to_parquet(out/"per_segment_frame_measurements.parquet",index=False);t.to_parquet(out/"temporal_arrival_proxies.parquet",index=False);s.to_parquet(out/"video_status.parquet",index=False)
    coverage=g.groupby("segment").agg(profiles=("frame","size"),videos=("FileName","nunique"),studies=("StudyInstanceUID","nunique"),
                                      calibrated_profiles=("calibration_valid","sum"),narrowing_median=("diameter_narrowing_percent","median")).reindex(ALL_SEGMENTS).fillna(0)
    coverage.to_csv(out/"segment_coverage.csv")
    inventory=dict(step4_complete=False,live38d_geometry_changed=False,existing_lad_export_scope="LAD-wide path only, not all18 per-segment measurements",
                   new_export_scope="cached anatomical-mask all18 segment proxies in the explicitly sampled cohort",videos_sampled=len(jobs),profiles=len(g),
                   calibrated_profiles=int(g.calibration_valid.sum()),unknown_calibration_profiles=int((~g.calibration_valid).sum()),
                   segments_with_profiles=int(coverage.profiles.gt(0).sum()),total_segments=18,
                   geometry_manual_validation_available=False,physical_foreshortening_corrected=False,
                   metadata_supported_mm_estimates=int(g.calibration_valid.sum()),clinical_calibration_validated_profiles=0,
                   mask_native_transform_independently_verified=False,
                   input_inventory_sha256=hashlib.sha256((out/"input_inventory.parquet").read_bytes()).hexdigest(),
                   mask_lineage="cached external anatomical ensemble; reference exporter, not integrated deployment inference",
                   temporal_dense_cache_videos=int(s.dense_filling_cache.fillna(False).sum()),temporal_rows=len(t),timi_validated=False,
                   sparse_peak_masks_sufficient_for_arrival=False,limitations=LIMITATIONS,elapsed_seconds=time.time()-start)
    (out/"coverage_inventory.json").write_text(json.dumps(inventory,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,4.5));coverage[["profiles","calibrated_profiles"]].plot.bar(ax=ax)
    ax.set(title="Step4 per-segment coverage — mask proxies, not validated QCA",ylabel="Segment/frame profiles");fig.tight_layout();fig.savefig(out/"coverage.png",dpi=140);plt.close(fig)
    if run:
        import wandb
        run.log({"coverage":wandb.Image(str(out/"coverage.png")),"segments":wandb.Table(dataframe=coverage.reset_index())})
        run.summary.update(inventory);run.finish()
    print(json.dumps(inventory,indent=2),flush=True)


if __name__=="__main__":main()
