"""Actual video inference with the trained ten-class baseline checkpoint."""
from pathlib import Path
import csv
import json
import threading
import time
import subprocess
import uuid
import os
import hashlib
from annotations import render as render_annotations, style_options, footer_layout

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT/'outputs/rt_detr_l/results/runs/rtdetr-l-baseline-no-mosaic/weights/best.pt'
SAHI_BUNDLE=ROOT/'outputs/rt_detr_sahi_optuna/results/baseline_sahi_full_optuna/full'
SELECTION=json.loads((SAHI_BUNDLE/'selected_sahi.json').read_text(encoding='utf-8'))
SAHI_CONFIG=SELECTION['config']
SOEP_BUNDLE=ROOT/'outputs/rtdetr_soep_sahi_optuna/results/soep_a1_sahi_full_optuna/full'
SOEP_SELECTION=json.loads((SOEP_BUNDLE/'selected_sahi.json').read_text(encoding='utf-8'))
SOEP_SAHI_CONFIG=SOEP_SELECTION['config']
if SOEP_SELECTION['settings'].get('sahi_add_full_image') is not True:
    raise ValueError('SOEP SAHI requires full-image inference.')
if SELECTION['settings'].get('sahi_add_full_image') is not True:
    raise ValueError('Demo yêu cầu cấu hình SAHI kết hợp nhánh toàn ảnh (FI).')
OUTPUT = Path(__file__).resolve().parent/'video_outputs'
OUTPUT.mkdir(exist_ok=True)
os.environ.setdefault('YOLO_CONFIG_DIR',str(OUTPUT/'ultralytics_settings'))
CLASSES = ['pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor']
JOBS = {}
LOCK = threading.Lock()
MODEL_LOCK = threading.Lock()
MODEL = None
SAHI_MODEL = None
SOEP_MODEL = None
SOEP_SAHI_MODEL = None
SOEP_CHECKPOINT=ROOT/'outputs/rt_detr_soep/results/runs/rtdetr-l-proposed-A1-SOEP-noSPD-noNWD-noMosaic/weights/best.pt'
METHOD_NAMES={'full':'Baseline','sahi':'Baseline + SAHI + FI','soep':'Baseline + SOEP A1','soep_sahi':'SOEP A1 + SAHI + FI'}

def status(job_id):
    with LOCK:
        job = JOBS.get(job_id)
        return {k:v for k,v in job.items() if not k.startswith('_')} if job else None

def update(job_id, **values):
    with LOCK:
        JOBS[job_id].update(values)

def busy():
    with LOCK:
        return any(j['state'] in ('queued','running','encoding') for j in JOBS.values())

def cancel(job_id):
    with LOCK:
        if job_id not in JOBS:
            return False
        JOBS[job_id]['_cancel'].set()
        return True

def create_job(source, modes, conf, stride, show_labels, annotation=None,tracking=True):
    job_id = uuid.uuid4().hex
    with LOCK:
        JOBS[job_id] = dict(id=job_id,state='queued',message='Đang chuẩn bị mô hình…',
                           progress=0,processed=0,total=0,results=[],
                           requested_methods=list(modes),
                           unavailable_methods=[],_cancel=threading.Event())
    threading.Thread(target=process, args=(job_id,source,modes,conf,stride,show_labels,annotation,tracking), daemon=True).start()
    return job_id

def models():
    global MODEL, SAHI_MODEL
    if MODEL is None:
        import torch
        from ultralytics import RTDETR
        torch.set_num_threads(4)
        with CHECKPOINT.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=SELECTION['checkpoint_sha256']:
                raise ValueError('Checkpoint không khớp kết quả SAHI + FI đã chọn.')
        MODEL = RTDETR(str(CHECKPOINT))
        if [MODEL.names[i] for i in range(len(MODEL.names))] != CLASSES:
            MODEL = None
            raise ValueError('Checkpoint không khớp 10 lớp VisDrone.')
        MODEL.model.float().eval()
        MODEL.to('cpu')
    if SAHI_MODEL is None:
        import numpy as np
        from sahi.models.ultralytics import UltralyticsDetectionModel
        class Adapter(UltralyticsDetectionModel):
            def perform_inference(self, image):
                result=self.model.predict(np.ascontiguousarray(image[:,:,::-1]),imgsz=640,
                    batch=1,device='cpu',half=False,conf=self.confidence_threshold,
                    max_det=300,verbose=False,save=False)[0]
                self._original_predictions=[result.boxes.data]
                self._original_shape=image.shape
        SAHI_MODEL=Adapter(model=MODEL,device='cpu',confidence_threshold=.25,image_size=640)
    return MODEL, SAHI_MODEL

def soep_model():
    global SOEP_MODEL
    if SOEP_MODEL is None:
        import soep_modules
        from ultralytics import RTDETR
        with SOEP_CHECKPOINT.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=SOEP_SELECTION['checkpoint_sha256']:
                raise ValueError('SOEP A1 checkpoint does not match selected SAHI results.')
        SOEP_MODEL=RTDETR(str(SOEP_CHECKPOINT))
        if [SOEP_MODEL.names[i] for i in range(len(SOEP_MODEL.names))]!=CLASSES:
            raise ValueError('Checkpoint SOEP không đúng 10 lớp VisDrone.')
        SOEP_MODEL.model.float().eval();SOEP_MODEL.to('cpu')
    return SOEP_MODEL

def soep_sahi_model():
    global SOEP_SAHI_MODEL
    if SOEP_SAHI_MODEL is None:
        import numpy as np
        from sahi.models.ultralytics import UltralyticsDetectionModel
        class Adapter(UltralyticsDetectionModel):
            def perform_inference(self,image):
                result=self.model.predict(np.ascontiguousarray(image[:,:,::-1]),imgsz=640,
                    batch=1,device='cpu',half=False,conf=self.confidence_threshold,
                    max_det=300,verbose=False,save=False)[0]
                self._original_predictions=[result.boxes.data]
                self._original_shape=image.shape
        SOEP_SAHI_MODEL=Adapter(model=soep_model(),device='cpu',confidence_threshold=.001,image_size=640)
    return SOEP_SAHI_MODEL

def predict(frame, mode, conf):
    import numpy as np
    if mode=='soep_sahi':
        model=soep_model();adapter=soep_sahi_model()
    elif mode=='soep':
        model=soep_model()
    else:
        model,adapter=models()
    if mode in ('full','soep'):
        result=model.predict(frame,imgsz=640,batch=1,device='cpu',half=False,
                             conf=conf,max_det=300,verbose=False,save=False)[0]
        return result.boxes.data.detach().cpu().numpy()
    from sahi.predict import get_sliced_prediction
    settings=SOEP_SAHI_CONFIG if mode=='soep_sahi' else SAHI_CONFIG
    adapter.confidence_threshold=conf
    result=get_sliced_prediction(np.ascontiguousarray(frame[:,:,::-1]),adapter,
        slice_height=settings['tile_size'],slice_width=settings['tile_size'],
        overlap_height_ratio=settings['overlap'],overlap_width_ratio=settings['overlap'],
        perform_standard_pred=True,auto_slice_resolution=False,postprocess_type='NMS',
        postprocess_match_metric='IOU',postprocess_match_threshold=settings['merge_iou'],
        postprocess_class_agnostic=False,verbose=0)
    dets=np.asarray([p.bbox.to_xyxy()+[p.score.value,p.category.id]
                     for p in result.object_prediction_list],dtype=np.float32).reshape(-1,6)
    return dets[np.argsort(-dets[:,4],kind='stable')[:300]] if len(dets) else dets

def draw(frame, detections, labels):
    return render_annotations(frame,detections,labels)

def process(job_id, source, modes, conf, stride, labels, annotation=None,tracking=True):
    cap=None; writer=None
    completed=[]
    job_dir=OUTPUT/job_id
    job_dir.mkdir(exist_ok=True)
    started=time.perf_counter()
    event=JOBS[job_id]['_cancel']
    annotation=annotation or style_options()
    try:
        import cv2
        import math
        import imageio_ffmpeg
        with MODEL_LOCK:
            update(job_id,state='running',message='Đang nạp checkpoint baseline…')
            models()
            # Loading the checkpoint is excluded from each mode's processing time.
            for mode in modes:
                if event.is_set():
                    break
                cap=cv2.VideoCapture(str(source))
                if not cap.isOpened():
                    raise ValueError('Không mở được video. Hãy dùng MP4/H.264.')
                fps=cap.get(cv2.CAP_PROP_FPS)
                if not math.isfinite(fps) or fps<=0:
                    raise ValueError('Không đọc được FPS của video.')
                total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                ok,frame=cap.read()
                if not ok:
                    raise ValueError('Video không có frame đọc được.')
                source_height,source_width=frame.shape[:2]
                scale=min(1,1920/source_width,1080/source_height)
                width,height=max(2,int(source_width*scale)),max(2,int(source_height*scale))
                if (source_height,source_width)!=(height,width):frame=cv2.resize(frame,(width,height),interpolation=cv2.INTER_AREA)
                tracker=None
                if tracking:
                    from video_tracking import VideoTracker
                    tracker=VideoTracker(fps,stride,CLASSES,conf)
                # H.264 yuv420p needs even dimensions; pad one pixel if necessary.
                footer=footer_layout(width,annotation)[3]
                render_h=height+footer
                out_w,out_h=width+(width%2),render_h+(render_h%2)
                raw_path=job_dir/f'{mode}_working.mp4'
                writer=cv2.VideoWriter(str(raw_path),cv2.VideoWriter_fourcc(*'mp4v'),fps/stride,(out_w,out_h))
                if not writer.isOpened():
                    raise RuntimeError('Không khởi tạo được bộ ghi video MP4.')
                csv_path=job_dir/f'{mode}_detections.csv'
                counts={name:0 for name in CLASSES}
                frame_index=processed=0
                elapsed_inference=0.0
                mode_started=time.perf_counter()
                with csv_path.open('w',encoding='utf-8-sig',newline='') as f:
                    table=csv.writer(f)
                    table.writerow(['frame_index','timestamp_seconds','class','confidence','x1','y1','x2','y2','track_id'])
                    while ok and not event.is_set():
                        if frame_index%stride==0:
                            if frame.shape[:2]!=(height,width):frame=cv2.resize(frame,(width,height),interpolation=cv2.INTER_AREA)
                            t=time.perf_counter()
                            dets=predict(frame,mode,min(conf,tracker.low_confidence) if tracker else conf)
                            elapsed_inference+=time.perf_counter()-t
                            ids=tracker.update(frame,dets,frame_index) if tracker else [None]*len(dets)
                            keep=dets[:,4]>=conf
                            ids=[identity for identity,visible in zip(ids,keep) if visible]
                            dets=dets[keep]
                            rendered=render_annotations(frame,dets,labels,annotation,track_ids=ids)
                            if (out_w,out_h)!=(width,render_h):
                                rendered=cv2.copyMakeBorder(rendered,0,out_h-render_h,0,out_w-width,cv2.BORDER_CONSTANT)
                            writer.write(rendered)
                            for index,(x1,y1,x2,y2,score,cls) in enumerate(dets):
                                counts[CLASSES[int(cls)]]+=1
                                table.writerow([frame_index,round(frame_index/fps,4),CLASSES[int(cls)],float(score),float(x1),float(y1),float(x2),float(y2),ids[index] if ids[index] is not None else ''])
                            processed+=1
                            part=min(1,(frame_index+1)/total) if total>0 else 0
                            progress=(len(completed)+part)/len(modes)*95
                            update(job_id,processed=processed,total=math.ceil(total/stride) if total>0 else 0,
                                   progress=round(progress,1),message=f'{METHOD_NAMES[mode]}: đã xử lý {processed} frame',
                                   elapsed_seconds=round(time.perf_counter()-started,1))
                        frame_index+=1
                        ok,frame=cap.read()
                writer.release();writer=None
                cap.release();cap=None
                if event.is_set():
                    break
                if not processed:
                    raise ValueError('Không có frame được xử lý.')
                update(job_id,state='encoding',message='Đang xuất video H.264…')
                output_path=job_dir/f'{mode}_detected.mp4'
                command=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-i',str(raw_path),'-an',
                         '-c:v','libx264','-preset','veryfast','-crf','23','-pix_fmt','yuv420p',
                         '-movflags','+faststart',str(output_path)]
                subprocess.run(command,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                raw_path.unlink(missing_ok=True)
                if event.is_set():
                    break
                summary=dict(mode=mode,frames_processed=processed,source_frames_read=frame_index,
                    source_fps=fps,output_fps=fps/stride,stride=stride,width=width,height=height,
                    counts=counts,detections=sum(counts.values()),confidence=conf,annotation=annotation,
                    method_name=METHOD_NAMES[mode],
                    sahi_add_full_image=mode in ('sahi','soep_sahi'),
                    inference_ms_per_frame=round(elapsed_inference/processed*1000,2),
                    processing_seconds=round(time.perf_counter()-mode_started,2),
                    video_url=f'/video-file/{job_id}/{output_path.name}',
                    csv_url=f'/video-file/{job_id}/{csv_path.name}')
                summary.update(tracker.summary() if tracker else dict(tracking_enabled=False,unique_tracks=None,unique_counts={}))
                completed.append(summary)
                update(job_id,results=list(completed),state='running')
        if event.is_set():
            update(job_id,state='cancelled',message='Đã dừng xử lý video.',results=completed)
        else:
            update(job_id,state='done',progress=100,message='Đã xuất video kết quả.',results=completed,
                   elapsed_seconds=round(time.perf_counter()-started,1))
        (job_dir/'summary.json').write_text(json.dumps(status(job_id),ensure_ascii=False,indent=2),encoding='utf-8')
    except Exception as exc:
        update(job_id,state='error',message=f'{type(exc).__name__}: {exc}',results=completed)
    finally:
        if cap is not None:cap.release()
        if writer is not None:writer.release()
        uploaded=Path(source).resolve()
        if uploaded.is_relative_to(OUTPUT.resolve()) and uploaded.name.endswith('_input.mp4'):
            uploaded.unlink(missing_ok=True)
