"""Checkpoint-backed inference used only by the queued Gradio GPU event."""
from pathlib import Path
import csv, hashlib, json, math, os, re, shutil, subprocess, tempfile, time, uuid
from urllib.parse import quote
import cv2
import numpy as np
import torch
import soep_modules  # Register custom checkpoint classes before torch loading.
from ultralytics import RTDETR
from sahi.models.ultralytics import UltralyticsDetectionModel
from sahi.predict import get_sliced_prediction
import imageio_ffmpeg
from annotations import NAMES, PALETTE, render, style_options
from image_labels import read_ground_truth

APP_ROOT=Path(__file__).resolve().parent
INPUTS=APP_ROOT/'inputs'
WORK=Path(os.environ.get('DRONEVISION_WORKDIR',str(Path(tempfile.gettempdir())/'dronevision_hf')))
OUTPUT=WORK/'outputs';OUTPUT.mkdir(parents=True,exist_ok=True)
UPLOADS=Path(os.environ['GRADIO_TEMP_DIR']).resolve()
DEVICE=os.environ.get('DRONEVISION_DEVICE','cuda' if os.environ.get('SPACE_ID') else 'cpu')
SELECTION=json.loads((INPUTS/'sahi_optuna/selected_sahi.json').read_text(encoding='utf-8'))
CFG=SELECTION['config']
if SELECTION['settings'].get('sahi_add_full_image') is not True:
    raise ValueError('Chỉ dùng kết quả SAHI + FI, không dùng SAHI tile-only.')
CHECKPOINT=INPUTS/'baseline/best.pt'
MODEL=None;ADAPTER=None;SOEP_MODEL=None;SOEP_ADAPTER=None
SOEP_CHECKPOINT=INPUTS/'soep/best.pt'
SOEP_SELECTION=json.loads((INPUTS/'soep/selected_sahi.json').read_text(encoding='utf8'))
SOEP_CFG=SOEP_SELECTION['config']
if SOEP_SELECTION['settings'].get('sahi_add_full_image') is not True:
    raise ValueError('SOEP A1 requires full-image inference alongside SAHI.')
METHOD_NAMES={'full':'Baseline','sahi':'Baseline + SAHI + FI','soep':'Baseline + SOEP A1','soep_sahi':'SOEP A1 + SAHI + FI'}
CHALLENGE=INPUTS/'challenge'
CHALLENGE_NAMES=sorted(path.name for path in (CHALLENGE/'images').glob('*.jpg'))
MAX_VIDEO_FRAMES=120
MAX_MODEL_CALLS=1200
MAX_PIXELS=4_500_000
MAX_FILE_BYTES=200*1024*1024
MAX_IMAGE_BYTES=50*1024*1024

def preload():
    global MODEL,ADAPTER,SOEP_MODEL,SOEP_ADAPTER
    if not CHECKPOINT.is_file():return
    digest=hashlib.sha256()
    with CHECKPOINT.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
    if digest.hexdigest()!=SELECTION['checkpoint_sha256']:
        raise ValueError('best.pt không khớp checkpoint của cấu hình SAHI + FI.')
    MODEL=RTDETR(str(CHECKPOINT))
    if [MODEL.names[i] for i in range(len(MODEL.names))]!=NAMES:
        raise ValueError('Checkpoint phải có đúng 10 lớp VisDrone theo thứ tự đã khai báo.')
    MODEL.model.float().eval();MODEL.to(DEVICE)
    soep_meta=json.loads((INPUTS/'soep/metadata.json').read_text(encoding='utf-8'))
    if soep_meta['checkpoint_sha256']!=SOEP_SELECTION['checkpoint_sha256']:
        raise ValueError('SOEP A1 metadata does not match its selected SAHI configuration.')
    with SOEP_CHECKPOINT.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=soep_meta['checkpoint_sha256']:
            raise ValueError('Checkpoint SOEP không khớp metadata.')
    SOEP_MODEL=RTDETR(str(SOEP_CHECKPOINT))
    if [SOEP_MODEL.names[i] for i in range(len(SOEP_MODEL.names))]!=NAMES:
        raise ValueError('Checkpoint SOEP không đúng 10 lớp VisDrone.')
    if not any(isinstance(module,soep_modules.SOEPFusion) for module in SOEP_MODEL.model.modules()):
        raise ValueError('Checkpoint chưa có kiến trúc SOEPFusion.')
    SOEP_MODEL.model.float().eval();SOEP_MODEL.to(DEVICE)
    if DEVICE=='cpu':torch.set_num_threads(4)
    class Adapter(UltralyticsDetectionModel):
        def perform_inference(self,image):
            output=self.model.predict(np.ascontiguousarray(image[:,:,::-1]),imgsz=640,batch=1,
                device=DEVICE,half=False,conf=self.confidence_threshold,max_det=300,
                verbose=False,save=False)[0]
            self._original_predictions=[output.boxes.data]
            self._original_shape=image.shape
            self.calls+=1
    ADAPTER=Adapter(model=MODEL,device=DEVICE,confidence_threshold=.25,image_size=640)
    ADAPTER.calls=0
    SOEP_ADAPTER=Adapter(model=SOEP_MODEL,device=DEVICE,confidence_threshold=.001,image_size=640)
    SOEP_ADAPTER.calls=0

def file_url(path):return '/gradio_api/file='+quote(str(Path(path).resolve()),safe='/')

def uploaded_path(value,max_bytes=MAX_FILE_BYTES):
    path=Path(str(value)).resolve()
    if not path.is_relative_to(UPLOADS) or not path.is_file():
        raise ValueError('Tệp không thuộc lượt upload của ứng dụng.')
    if not 0<path.stat().st_size<=max_bytes:raise ValueError(f'Tệp phải nhỏ hơn hoặc bằng {max_bytes//(1024*1024)} MB.')
    return path

def cleanup_outputs():
    # Only generated UUID directories below this app's output root are disposable.
    root=OUTPUT.resolve()
    for directory in root.iterdir():
        if not directory.is_dir() or not re.fullmatch('[0-9a-f]{32}',directory.name):continue
        resolved=directory.resolve()
        if resolved.is_relative_to(root) and time.time()-directory.stat().st_mtime>3600:
            shutil.rmtree(resolved,ignore_errors=True)

def tile_count(width,height,settings):
    from sahi.slicing import get_slice_bboxes
    return len(get_slice_bboxes(height,width,slice_height=settings['tile_size'],slice_width=settings['tile_size'],
        overlap_height_ratio=settings['overlap'],overlap_width_ratio=settings['overlap'],auto_slice_resolution=False))

def validate_size(width,height):
    if width<=0 or height<=0 or width*height>MAX_PIXELS:
        raise ValueError('Dùng ảnh/video tối đa 4,5 megapixel.')
    tiles=max(tile_count(width,height,settings) for settings in (CFG,SOEP_CFG))
    if tiles>32:raise ValueError('Ảnh tạo hơn 32 vùng cắt. Hãy giảm độ phân giải.')
    return tiles

def video_plan(width,height,total,requested_stride,modes):
    # Keep the source file intact; resize only selected frames in memory.
    scale=min(1.0,1920/width,1080/height)
    width=max(2,int(width*scale));height=max(2,int(height*scale))
    tiles=validate_size(width,height)
    per_frame=sum(tile_count(width,height,SOEP_CFG if m=='soep_sahi' else CFG)+1 if m in ('sahi','soep_sahi') else 1 for m in modes)
    max_frames=min(MAX_VIDEO_FRAMES,MAX_MODEL_CALLS//per_frame)
    stride=max(requested_stride,math.ceil(total/max_frames))
    return width,height,stride,math.ceil(total/stride)

def predict(frame,mode,conf):
    start=time.perf_counter()
    if DEVICE.startswith('cuda'):torch.cuda.synchronize()
    if mode in ('full','soep'):
        model=SOEP_MODEL if mode=='soep' else MODEL
        result=model.predict(frame,imgsz=640,batch=1,device=DEVICE,half=False,conf=conf,
                             max_det=300,save=False,verbose=False)[0]
        dets=result.boxes.data.detach().float().cpu().numpy();calls=1
    else:
        adapter=SOEP_ADAPTER if mode=='soep_sahi' else ADAPTER
        settings=SOEP_CFG if mode=='soep_sahi' else CFG
        before=adapter.calls;adapter.confidence_threshold=conf
        result=get_sliced_prediction(np.ascontiguousarray(frame[:,:,::-1]),adapter,
            slice_height=settings['tile_size'],slice_width=settings['tile_size'],
            overlap_height_ratio=settings['overlap'],overlap_width_ratio=settings['overlap'],
            perform_standard_pred=True,auto_slice_resolution=False,postprocess_type='NMS',
            postprocess_match_metric='IOU',postprocess_match_threshold=settings['merge_iou'],
            postprocess_class_agnostic=False,verbose=0)
        dets=np.asarray([p.bbox.to_xyxy()+[p.score.value,p.category.id]
                         for p in result.object_prediction_list],dtype=np.float32).reshape(-1,6)
        if len(dets):dets=dets[np.argsort(-dets[:,4],kind='stable')[:300]]
        calls=adapter.calls-before
    if DEVICE.startswith('cuda'):torch.cuda.synchronize()
    return dets,calls,(time.perf_counter()-start)*1000

def run_request(payload):
    """Yield JSON to the requesting Gradio session. No shared per-user results."""
    request_id=payload.get('id','')
    def message(state,text,**kwargs):return dict(id=request_id,state=state,message=text,**kwargs)
    cap=writer=None
    try:
        cleanup_outputs()
        if MODEL is None:raise ValueError('Chưa có checkpoint. Hãy bổ sung inputs/baseline/best.pt.')
        mode=payload.get('mode');kind=payload.get('kind')
        if mode not in (*METHOD_NAMES,'compare') or kind not in ('image','video'):
            raise ValueError('Phương pháp hoặc loại dữ liệu không được hỗ trợ.')
        conf=float(payload.get('conf',.6));stride=int(payload.get('stride',5))
        if not math.isfinite(conf) or not .05<=conf<=.9 or not 1<=stride<=120:
            raise ValueError('Confidence hoặc khoảng lấy frame không hợp lệ.')
        flags=payload.get('annotation') or {}
        style=style_options(flags.get('font',13),flags.get('line',2),flags.get('limit',0),flags.get('legend',False))
        labels=bool(payload.get('labels',True));modes=list(METHOD_NAMES) if mode=='compare' else [mode]
        tracking=kind=='video'
        sample=payload.get('sample_name')
        if sample is not None:
            if kind!='image' or sample not in CHALLENGE_NAMES:raise ValueError('Ảnh Roboflow không hợp lệ.')
            source=CHALLENGE/'images'/sample
        else:source=uploaded_path(payload.get('path'),MAX_IMAGE_BYTES if kind=='image' else MAX_FILE_BYTES)
        started=time.perf_counter()
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        yield message('running','Đang chạy mô hình…',progress=0,results=[])
        if kind=='image':
            frame=cv2.imread(str(source))
            if frame is None:raise ValueError('Không đọc được ảnh tải lên.')
            h,w=frame.shape[:2];validate_size(w,h)
            gt=dict(available=False,reason='Ảnh tải lên chưa có nhãn chuẩn.')
            if sample is not None:
                gt=read_ground_truth(CHALLENGE/'labels'/(Path(sample).stem+'.txt'),w,h)
                gt.update(pseudo=True,source='Roboflow Auto Label',reason='Nhãn Roboflow Auto Label; chưa xác minh thủ công.')
            if payload.get('label_path'):
                label=uploaded_path(payload['label_path'])
                if label.stat().st_size>2*1024*1024:raise ValueError('File nhãn quá lớn.')
                gt=read_ground_truth(label,w,h)
                if not gt['available']:raise ValueError(gt['reason'])
            predictions={}
            for i,key in enumerate(modes):
                # Return the low-threshold predictions for client-side confidence
                # changes and per-image AP, just like the local demo.
                dets,calls,latency=predict(frame,key,.001)
                predictions[key]=dict(image=source.name,width=w,height=h,tiles=calls,
                    detections=dets.tolist(),ground_truth=gt,live=True,latency_ms=latency)
                yield message('running','Đã xử lý '+METHOD_NAMES[key],progress=(i+1)/len(modes)*100,results=[])
            yield message('done','Đã phát hiện đối tượng trong ảnh.',kind='image',predictions=predictions,
                          progress=100,results=[],elapsed_seconds=time.perf_counter()-started)
            return
        cap=cv2.VideoCapture(str(source))
        if not cap.isOpened():raise ValueError('Không đọc được video. Dùng MP4/H.264.')
        fps=cap.get(cv2.CAP_PROP_FPS);total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok,first=cap.read()
        if not ok or not math.isfinite(fps) or fps<=0 or total<=0:
            raise ValueError('Không đọc được frame, FPS hoặc thời lượng video.')
        source_h,source_w=first.shape[:2];requested_stride=stride
        w,h,stride,selected=video_plan(source_w,source_h,total,stride,modes)
        cap.release();cap=None
        yield message('running',f'Xử lý {w} × {h} · N = {stride} · {selected}/{total} frame'+(' · Tự điều chỉnh N' if stride!=requested_stride else ''),
                      progress=0,results=[],effective_stride=stride,processing_width=w,processing_height=h)
        directory=OUTPUT/uuid.uuid4().hex;directory.mkdir()
        results=[]
        for mi,key in enumerate(modes):
            cap=cv2.VideoCapture(str(source));count=frame_index=0;inference_ms=0;counts=dict.fromkeys(NAMES,0)
            raw=directory/f'{key}_working.mp4';final=directory/f'{key}_detected.mp4';csv_path=directory/f'{key}_detections.csv'
            ok,frame=cap.read()
            if not ok:raise ValueError('Không đọc được video trong lượt suy luận.')
            if frame.shape[:2]!=(h,w):frame=cv2.resize(frame,(w,h),interpolation=cv2.INTER_AREA)
            tracker=None
            if tracking:
                from video_tracking import VideoTracker
                tracker=VideoTracker(fps,stride,NAMES,conf)
            preview=render(frame,np.empty((0,6)),labels,style);out_h,out_w=preview.shape[:2]
            out_w+=out_w%2;out_h+=out_h%2
            writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),fps/stride,(out_w,out_h))
            if not writer.isOpened():raise RuntimeError('Không khởi tạo được video đầu ra.')
            mode_started=time.perf_counter()
            with csv_path.open('w',encoding='utf-8-sig',newline='') as f:
                table=csv.writer(f);table.writerow(['frame_index','timestamp_seconds','class','confidence','x1','y1','x2','y2','frame_width','frame_height','track_id'])
                while ok:
                    if time.perf_counter()-started>100:
                        raise ValueError('Video chưa hoàn tất trong thời gian cấp GPU. Hãy tăng N hoặc rút ngắn video rồi chạy lại.')
                    if frame_index%stride==0:
                        if frame.shape[:2]!=(h,w):frame=cv2.resize(frame,(w,h),interpolation=cv2.INTER_AREA)
                        dets,_,ms=predict(frame,key,min(conf,tracker.low_confidence) if tracker else conf);inference_ms+=ms
                        ids=tracker.update(frame,dets,frame_index) if tracker else [None]*len(dets)
                        keep=dets[:,4]>=conf
                        ids=[identity for identity,visible in zip(ids,keep) if visible];dets=dets[keep]
                        image=render(frame,dets,labels,style,track_ids=ids)
                        if image.shape[:2]!=(out_h,out_w):image=cv2.copyMakeBorder(image,0,out_h-image.shape[0],0,out_w-image.shape[1],cv2.BORDER_CONSTANT)
                        writer.write(image);count+=1
                        for index,(x1,y1,x2,y2,score,cls) in enumerate(dets):
                            counts[NAMES[int(cls)]]+=1
                            table.writerow([frame_index,round(frame_index/fps,4),NAMES[int(cls)],float(score),float(x1),float(y1),float(x2),float(y2),w,h,ids[index] if ids[index] is not None else ''])
                        if count==1 or count%5==0:
                            yield message('running',f'{METHOD_NAMES[key]}: {count}/{selected} frame',
                                progress=(mi+count/selected)/len(modes)*95,processed=count,total=selected,results=list(results),effective_stride=stride)
                    frame_index+=1;ok,frame=cap.read()
            cap.release();cap=None;writer.release();writer=None
            yield message('encoding','Đang xuất video H.264…',progress=(mi+1)/len(modes)*95,results=list(results))
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-i',str(raw),'-an','-c:v','libx264','-preset','veryfast','-crf','23',
                '-pix_fmt','yuv420p','-movflags','+faststart',str(final)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            raw.unlink(missing_ok=True)
            summary=dict(mode=key,method_name=METHOD_NAMES[key],
                sahi_add_full_image=key in ('sahi','soep_sahi'),frames_processed=count,source_fps=fps,output_fps=fps/stride,stride=stride,
                requested_stride=requested_stride,auto_stride=stride!=requested_stride,
                source_width=source_w,source_height=source_h,processing_width=w,processing_height=h,width=w,height=h,
                counts=counts,detections=sum(counts.values()),confidence=conf,inference_ms_per_frame=inference_ms/count,
                processing_seconds=round(time.perf_counter()-mode_started,2),video_url=file_url(final),csv_url=file_url(csv_path))
            summary.update(tracker.summary() if tracker else dict(tracking_enabled=False,unique_tracks=None,unique_counts={}))
            results.append(summary)
        yield message('done','Đã xuất video kết quả.',progress=100,results=results,
            requested_methods=modes,
            unavailable_methods=[],elapsed_seconds=time.perf_counter()-started)
    except Exception as exc:
        yield message('error',str(exc),progress=0,results=[])
    finally:
        if cap is not None:cap.release()
        if writer is not None:writer.release()
