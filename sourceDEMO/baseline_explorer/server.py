"""Local architecture explorer. Run with local_demo/.venv/Scripts/python.exe."""
from __future__ import annotations
import argparse
import concurrent.futures
import json
import threading
import time
import uuid
from typing import Literal
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from runtime import Engine, SAMPLES, EXAMPLES, MAX_IMAGE_BYTES, decode_image, parse_labels, summary, detections, grid_response
from research import catalog
from proposal_runtime import ProposalEngine, sahi_replay, get_slice_bboxes
from motivation_runtime import hf_view, coord_view, residual_view, trial_plan

HERE=Path(__file__).resolve().parent
app=FastAPI(title="DroneVision · Khám phá kiến trúc", docs_url=None, redoc_url=None)
app.mount("/static",StaticFiles(directory=HERE/"static"),name="static")
engine=Engine()
proposal_engine=ProposalEngine()
pool=concurrent.futures.ThreadPoolExecutor(max_workers=1)
jobs={};guard=threading.Lock()

def fail(status,message):raise HTTPException(status_code=status,detail=message)

def cpu_busy():
    return any(j['status']=='running' or any(t['status']=='running' for t in j.get('extensions',{}).values()) for j in jobs.values())

def get_job(job_id,ready=True):
    with guard:job=jobs.get(job_id)
    if job is None:fail(404,"Phiên phân tích đã hết hạn. Hãy bấm Phân tích lại ảnh.")
    if ready and job["status"]!="done":fail(409,"Ảnh chưa phân tích xong.")
    return job

def work(job,bgr,labels):
    def progress(value,message):
        with guard:job.update(progress=value,message=message)
    try:
        data=engine.analyze(bgr,labels,progress)
        metadata=summary(data)
        with guard:job.update(status="done",progress=100,message="Đã phân tích và kiểm chứng",data=data,summary=metadata)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        with guard:job.update(status="error",message="Không phân tích được ảnh: "+str(exc),progress=0)

@app.get("/")
def index():return FileResponse(HERE/"static/index.html")

@app.get("/api/config")
def config():
    return dict(device="cpu",precision="FP32",version="8.3.235",max_upload_mb=20,
                samples=[dict(id=name,title=f"Ảnh mẫu {i+1:02d}",image=f"/api/sample-image?name={name}") for i,name in enumerate(SAMPLES)])

@app.get("/api/health")
def health():return {"ok":True,"device":"cpu"}

@app.get("/api/sample-image")
def sample_image(name:str):
    if name not in SAMPLES:fail(404,"Không tìm thấy ảnh mẫu.")
    return FileResponse(SAMPLES[name])

@app.post("/api/analyze",status_code=202)
async def analyze(sample:str|None=Form(None),image:UploadFile|None=File(None),labels:UploadFile|None=File(None)):
    if bool(sample)==bool(image):fail(400,"Chọn đúng một nguồn: ảnh mẫu hoặc ảnh tải lên.")
    if sample and labels:fail(400,"Ảnh mẫu đã có nhãn tương ứng; không thay nhãn của ảnh mẫu.")
    try:
        if sample:
            if sample not in SAMPLES:fail(404,"Không tìm thấy ảnh mẫu.")
            image_bytes=SAMPLES[sample].read_bytes()
            label_path=EXAMPLES/"labels"/(Path(sample).stem+".txt")
            ground_truth=parse_labels(label_path.read_text(encoding="utf-8-sig")) if label_path.is_file() else None
            filename=sample
        else:
            image_bytes=await image.read(MAX_IMAGE_BYTES+1)
            filename=Path(image.filename or "Ảnh tải lên").name
            label_text=(await labels.read(1_000_001)).decode("utf-8-sig") if labels else None
            ground_truth=parse_labels(label_text)
        bgr=decode_image(image_bytes)
    except (ValueError,UnicodeError) as exc:fail(400,str(exc))
    with guard:
        if cpu_busy():fail(409,"CPU đang phân tích một ảnh. Hãy chờ hoàn tất.")
        while len(jobs)>=2:
            oldest=next(iter(jobs));del jobs[oldest]
        job_id=uuid.uuid4().hex
        job=dict(id=job_id,status="running",progress=0,message="Đang chuẩn bị",filename=filename)
        jobs[job_id]=job
    pool.submit(work,job,bgr,ground_truth)
    return {"id":job_id}

@app.get("/api/jobs/{job_id}")
def status(job_id:str):
    job=get_job(job_id,False)
    return {k:job[k] for k in ["id","status","progress","message","filename"]}

@app.get("/api/jobs/{job_id}/summary")
def job_summary(job_id:str):return get_job(job_id)["summary"]

@app.get("/api/jobs/{job_id}/image")
def job_image(job_id:str,kind:str="original"):
    d=get_job(job_id)["data"]
    if kind not in ["original","input"]:fail(400,"Loại ảnh không hợp lệ.")
    pixels=d["bgr"] if kind=="original" else d["tensor_rgb"][:,:,::-1]
    ok,buf=cv2.imencode(".jpg",pixels,[cv2.IMWRITE_JPEG_QUALITY,93])
    if not ok:fail(500,"Không xuất được ảnh.")
    return Response(buf.tobytes(),media_type="image/jpeg",headers={"Cache-Control":"private, max-age=300"})

@app.get("/api/jobs/{job_id}/feature")
def feature(job_id:str,layer:int=Query(ge=0,le=27),channel:int=Query(-1,ge=-1,le=2047)):
    x=get_job(job_id)["data"]["features"][layer]
    if channel>=x.shape[0]:fail(400,"Kênh vượt số kênh của khối đang chọn.")
    values=np.abs(x).mean(0) if channel==-1 else x[channel]
    return grid_response(values,list(x.shape),"activation",layer=layer,channel=channel)

@app.get("/api/jobs/{job_id}/aifi")
def aifi(job_id:str,head:int=Query(-1,ge=-1,le=7),row:int=Query(10,ge=0,le=19),col:int=Query(10,ge=0,le=19)):
    return engine.aifi(get_job(job_id)["data"],head,row,col)

@app.get("/api/jobs/{job_id}/encoder-grid")
def encoder_grid(job_id:str,level:int=Query(3,ge=3,le=5)):
    d=get_job(job_id)["data"];lev=level-3;offset=sum(h*w for h,w in d["shapes"][:lev]);h,w=d["shapes"][lev]
    return grid_response(d["encoder_scores"][offset:offset+h*w].reshape(h,w),[256,h,w],"classification")

@app.get("/api/jobs/{job_id}/sampling")
def sampling(job_id:str,query:int=Query(0,ge=0,le=299),layer:int=Query(6,ge=1,le=6),head:int=Query(0,ge=0,le=7)):
    d=get_job(job_id)["data"];s=d["sampling"][layer-1]
    return dict(points=s["points"][query,head].astype(float).tolist(),weights=s["weights"][query,head].astype(float).tolist(),
                reference=d["decoder"][layer-1]["reference"][query].astype(float).tolist(),query=query,layer=layer,head=head)

@app.get("/api/jobs/{job_id}/detections")
def predictions(job_id:str,confidence:float=Query(.6,ge=0,le=1)):
    return detections(get_job(job_id)["data"],confidence)

@app.get("/api/jobs/{job_id}/export")
def export(job_id:str):
    data=get_job(job_id)["summary"]
    return Response(json.dumps(data,ensure_ascii=False,indent=2).encode(),media_type="application/json",
                    headers={"Content-Disposition":"attachment; filename=baseline_architecture.json"})


@app.get('/api/research')
def research_catalog():
    try:return catalog()
    except (AssertionError,ValueError,FileNotFoundError) as exc:
        fail(503,'Notebook hoặc output không khớp phiên bản đã đối chiếu. Kiểm tra cấu hình và các file nguồn: '+str(exc))


@app.get('/api/jobs/{job_id}/sahi-plan')
def sahi_plan(job_id:str,model:Literal['baseline','soep']='baseline'):
    d=get_job(job_id)['data'];h,w=d['bgr'].shape[:2]
    cfg=catalog()['studies'][model]['selection']['config']
    rects=get_slice_bboxes(h,w,slice_height=cfg['tile_size'],slice_width=cfg['tile_size'],
        overlap_height_ratio=cfg['overlap'],overlap_width_ratio=cfg['overlap'],auto_slice_resolution=False)
    return dict(rects=rects,config=cfg,width=w,height=h,calls=len(rects)+(len(rects)>1),runnable=len(rects)<=48)


def extension_task(job_id,kind,ready=True):
    job=get_job(job_id)
    task=job.get('extensions',{}).get(kind)
    if task is None:fail(404,'Chưa chạy phần này trên ảnh hiện tại.')
    if ready and task['status']!='done':fail(409,'Phần này chưa chạy xong.')
    return task


@app.post('/api/jobs/{job_id}/extensions/{kind}',status_code=202)
def start_extension(job_id:str,kind:Literal['soep','sahi_baseline','sahi_soep']):
    job=get_job(job_id)
    with guard:
        existing=job.get('extensions',{}).get(kind)
        if existing and existing['status']=='done':return {'kind':kind,'cached':True}
        if cpu_busy():fail(409,'CPU đang xử lý một tác vụ. Hãy chờ hoàn tất.')
        task=dict(status='running',progress=0,message='Đang chuẩn bị CPU')
        job.setdefault('extensions',{})[kind]=task
    def work_extension():
        def progress(value,message):
            with guard:task.update(progress=value,message=message)
        try:
            public,private=proposal_engine.soep(job['data']['bgr'],progress) if kind=='soep' else proposal_engine.sahi(job['data']['bgr'],kind.removeprefix('sahi_'),progress)
            with guard:task.update(status='done',progress=100,message='Đã chạy và kiểm chứng trên CPU',data=public,private=private)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            with guard:task.update(status='error',message=str(exc),progress=0)
    pool.submit(work_extension)
    return {'kind':kind,'cached':False}


@app.get('/api/jobs/{job_id}/extensions/{kind}')
def extension_status(job_id:str,kind:Literal['soep','sahi_baseline','sahi_soep']):
    task=extension_task(job_id,kind,False)
    return {key:task[key] for key in ['status','progress','message']}


@app.get('/api/jobs/{job_id}/extensions/{kind}/data')
def extension_data(job_id:str,kind:Literal['soep','sahi_baseline','sahi_soep']):return extension_task(job_id,kind)['data']


@app.get('/api/jobs/{job_id}/soep-gamma')
def soep_gamma(job_id:str,multiplier:float=Query(1,ge=0,le=2)):
    value=extension_task(job_id,'soep')['private']
    output=value['p3']+multiplier*value['gamma']*value['fuse']
    return grid_response(np.abs(output).mean(0),list(output.shape),'activation',
        gamma=value['gamma']*multiplier,multiplier=multiplier,replay_only=True)


@app.get('/api/jobs/{job_id}/sahi-replay')
def replay(job_id:str,model:Literal['baseline','soep']='baseline',confidence:float=Query(.6,ge=0,le=1),fi:bool=True,iou:float|None=Query(None,ge=.1,le=.9)):
    return sahi_replay(extension_task(job_id,'sahi_'+model)['private'],confidence,fi,iou)


@app.get('/api/jobs/{job_id}/motivation/hf')
def motivation_hf(job_id:str,channel:int=Query(-1,ge=-1,le=255),amount:float=Query(1,ge=0,le=2)):
    return hf_view(extension_task(job_id,'soep')['private'],channel,amount)


@app.get('/api/jobs/{job_id}/motivation/coord')
def motivation_coord(job_id:str,channel:int=Query(-1,ge=-1,le=255),gate:Literal['none','h','w','both']='both',row:int=Query(40,ge=0,le=79),col:int=Query(40,ge=0,le=79)):
    return coord_view(extension_task(job_id,'soep')['private'],channel,gate,row,col)


@app.get('/api/jobs/{job_id}/motivation/residual')
def motivation_residual(job_id:str,channel:int=Query(-1,ge=-1,le=255),multiplier:float=Query(1,ge=0,le=2)):
    return residual_view(extension_task(job_id,'soep')['private'],channel,multiplier)


@app.get('/api/jobs/{job_id}/motivation/plan')
def motivation_plan(job_id:str,model:Literal['baseline','soep']='baseline',tile_size:int=512,overlap:float=.15,merge_iou:float=.4):
    if tile_size not in [512,640,800] or overlap not in [.15,.2,.25] or merge_iou not in [.4,.5,.6]:
        fail(422,'Cấu hình phải thuộc không gian tìm kiếm đã đối chiếu notebook.')
    h,w=get_job(job_id)['data']['bgr'].shape[:2]
    return trial_plan(w,h,model,tile_size,overlap,merge_iou)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--port",type=int,default=7862);args=parser.parse_args()
    uvicorn.run(app,host="127.0.0.1",port=args.port,log_level="warning")
