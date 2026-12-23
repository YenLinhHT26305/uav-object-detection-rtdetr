"""Local UI preview using real, saved predictions. No inference is simulated."""
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import csv
import json
import mimetypes
import threading
import uuid
import math
import video_runtime as vr
from annotations import PALETTE, style_options
from image_labels import read_ground_truth

UPLOAD_LOCK = threading.Lock()
DEMO_LOCK = threading.Lock()

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEMO = ROOT / 'outputs/roboflow_independent_10'
DEMO_NAMES = sorted(p.name for p in (DEMO/'images').glob('*.jpg'))
DEMO_CACHE = HERE/'roboflow_challenge_cache'
DEMO_CACHE.mkdir(exist_ok=True)
RESULTS = vr.SAHI_BUNDLE
IMAGES = ROOT / 'dataset/visdrone/VisDrone2019-DET-val/images'
CLASSES = ['pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor']
PREDICTIONS = {}
for mode, folder in [('full','full'), ('sahi','sahi_t512_o15_i40')]:
    with (RESULTS / 'val' / folder / 'predictions.jsonl').open(encoding='utf-8') as f:
        PREDICTIONS[mode] = {d['image']: d for d in map(json.loads, f)}
available = [name for name in PREDICTIONS['full'] if name in PREDICTIONS['sahi'] and (IMAGES/name).is_file()]
# A compact set of examples spread across the actual validation image list.
SAMPLES = available[::max(1,len(available)//8)][:8]
for mode,folder in [('soep','full'),('soep_sahi',vr.SOEP_SAHI_CONFIG['name'])]:
    with (vr.SOEP_BUNDLE/'val'/folder/'predictions.jsonl').open(encoding='utf-8') as f:
        PREDICTIONS[mode]={d['image']:d for d in map(json.loads,f)}
SAMPLES=[name for name in SAMPLES if all(name in values for values in PREDICTIONS.values())]
SPEED = list(csv.DictReader((RESULTS/'inference_speed.csv').open(encoding='utf-8')))

def experiment_summary():
    methods=[]
    for key,bundle,folder in [('full',RESULTS,'full'),('sahi',RESULTS,vr.SAHI_CONFIG['name']),
                              ('soep',vr.SOEP_BUNDLE,'full'),('soep_sahi',vr.SOEP_BUNDLE,vr.SOEP_SAHI_CONFIG['name'])]:
        metrics=json.loads((bundle/'test'/folder/'metrics.json').read_text(encoding='utf-8'))
        with (bundle/'test'/folder/'per_class.csv').open(encoding='utf-8-sig',newline='') as f:
            per_class=list(csv.DictReader(f))
        with (bundle/'inference_speed.csv').open(encoding='utf-8-sig',newline='') as f:
            speed=next(row for row in csv.DictReader(f) if row['configuration']==folder)
        methods.append(dict(key=key,name=vr.METHOD_NAMES[key],
            metrics={k:metrics[k] for k in ['precision','recall','mAP50','mAP50_95','n_images','n_boxes']},
            per_class=[dict(name=row['Class'],precision=float(row['Box-P']),recall=float(row['Box-R']),
                ap50=float(row['mAP50']),ap50_95=metrics['per_class_AP50_95'][CLASSES.index(row['Class'])]) for row in per_class],
            speed={k:float(speed[k]) for k in ['latency_ms','p50_ms','p95_ms','fps','n_images','warmup','batch','imgsz']},
            gpu=speed['gpu'],precision=speed['precision'],
            accuracy_source=str((bundle/'test'/folder/'metrics.json').relative_to(ROOT)),
            speed_source=str((bundle/'inference_speed.csv').relative_to(ROOT))))
    return dict(accuracy_split='test-dev',speed_split='validation',classes=CLASSES,methods=methods)

class Handler(BaseHTTPRequestHandler):
    def file(self, path, attachment=False):
        size=path.stat().st_size
        start,end=0,size-1
        partial=self.headers.get('Range')
        if partial:
            try:
                if not partial.startswith('bytes=') or ',' in partial:raise ValueError()
                left,right=partial[6:].split('-',1)
                if left:
                    start=int(left);end=min(int(right),end) if right else end
                else:
                    start=max(0,size-int(right))
                if start<0 or start>end or start>=size:raise ValueError()
            except ValueError:
                self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.end_headers();return
        self.send_response(206 if partial else 200)
        self.send_header('Content-Type',mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Content-Length',str(end-start+1))
        if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        if attachment:self.send_header('Content-Disposition',f'attachment; filename="{path.name}"')
        self.end_headers()
        try:
            with path.open('rb') as f:
                f.seek(start);remaining=end-start+1
                while remaining:
                    chunk=f.read(min(1024*1024,remaining))
                    if not chunk:break
                    self.wfile.write(chunk);remaining-=len(chunk)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
            pass

    def send(self, data, mime='application/json; charset=utf-8', status=200):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == '/challenge_ui.js':
            return self.send((HERE/'challenge_ui.js').read_bytes(),'text/javascript; charset=utf-8')
        if url.path == '/api/challenge':
            return self.send({'samples':DEMO_NAMES})
        if url.path == '/challenge-image':
            name=query.get('name',[''])[0]
            if name not in DEMO_NAMES:return self.send({'error':'Ảnh không hợp lệ.'},status=404)
            return self.file(DEMO/'images'/name)
        if url.path == '/api/experiment-summary':
            return self.send(experiment_summary())
        if url.path in ('/experiment_report.js','/experiment_report.css'):
            return self.send((HERE/url.path[1:]).read_bytes(),
                'text/javascript; charset=utf-8' if url.path.endswith('.js') else 'text/css; charset=utf-8')
        if url.path == '/api/video/status':
            job=vr.status(query.get('id',[''])[0])
            return self.send(job if job else {'error':'Không tìm thấy tác vụ.'},status=200 if job else 404)
        if url.path.startswith('/video-file/'):
            parts=url.path.split('/')
            if len(parts)!=4 or not vr.status(parts[2]):
                return self.send({'error':'Không tìm thấy kết quả.'},status=404)
            filename=parts[3]
            if filename not in tuple(f'{mode}_{suffix}' for mode in vr.METHOD_NAMES for suffix in ('detected.mp4','detections.csv')):
                return self.send({'error':'Tệp không hợp lệ.'},status=404)
            path=vr.OUTPUT/parts[2]/filename
            if not path.is_file():return self.send({'error':'Tệp chưa sẵn sàng.'},status=404)
            return self.file(path,attachment='download' in query)
        if url.path == '/':
            return self.send((HERE/'index.html').read_bytes(), 'text/html; charset=utf-8')
        if url.path == '/video_ui.js':
            return self.send((HERE/'video_ui.js').read_bytes(), 'text/javascript; charset=utf-8')
        if url.path == '/annotations_ui.js':
            return self.send((HERE/'annotations_ui.js').read_bytes(), 'text/javascript; charset=utf-8')
        if url.path == '/legend_ui.js':
            return self.send((HERE/'legend_ui.js').read_bytes(), 'text/javascript; charset=utf-8')
        if url.path == '/workspace.js':
            return self.send((HERE/'workspace.js').read_bytes(), 'text/javascript; charset=utf-8')
        if url.path == '/image_zoom.js':
            return self.send((HERE/'image_zoom.js').read_bytes(), 'text/javascript; charset=utf-8')
        if url.path == '/soep_ui.js':
            return self.send((HERE/'soep_ui.js').read_bytes(), 'text/javascript; charset=utf-8')
        if url.path == '/image_label_ui.js':
            return self.send((HERE/'image_label_ui.js').read_bytes(), 'text/javascript; charset=utf-8')
        if url.path == '/tracking_ui.js':
            return self.send((HERE/'tracking_ui.js').read_bytes(), 'text/javascript; charset=utf-8')
        if url.path == '/stats_preview.js':
            return self.send((HERE/'stats_preview.js').read_bytes(), 'text/javascript; charset=utf-8')
        if url.path == '/workspace.css':
            return self.send((HERE/'workspace.css').read_bytes(), 'text/css; charset=utf-8')
        if url.path == '/api/config':
            return self.send(dict(samples=SAMPLES, classes=CLASSES, speed=SPEED,palette=PALETTE))
        if url.path == '/api/predictions':
            name=query.get('image',[''])[0]
            if name not in SAMPLES:
                return self.send({'error':'Ảnh không nằm trong bộ ảnh mẫu.'},status=404)
            reference=PREDICTIONS['full'][name]
            gt=read_ground_truth(IMAGES.parent/'labels'/(Path(name).stem+'.txt'),reference['width'],reference['height'])
            return self.send({mode:{**PREDICTIONS[mode][name],'ground_truth':gt} for mode in PREDICTIONS})
        if url.path == '/result_stats.js':
            return self.send((HERE/'result_stats.js').read_bytes(),'text/javascript; charset=utf-8')
        if url.path == '/comparison_stats.js':
            return self.send((HERE/'comparison_stats.js').read_bytes(),'text/javascript; charset=utf-8')
        if url.path == '/api/results':
            split=query.get('split',['test'])[0]
            if split not in ('val','test'):
                return self.send({'error':'Tập dữ liệu không hợp lệ.'},status=400)
            return self.send({mode:json.loads((RESULTS/split/folder/'metrics.json').read_text())
                              for mode,folder in [('full','full'),('sahi','sahi_t512_o15_i40')]})
        if url.path == '/image':
            name=query.get('name',[''])[0]
            if name not in SAMPLES:
                return self.send({'error':'Ảnh không hợp lệ.'},status=404)
            return self.send((IMAGES/name).read_bytes(),mimetypes.guess_type(name)[0] or 'image/jpeg')
        if url.path == '/plot':
            name=query.get('name',[''])[0]
            if name not in ('optuna_search.png','test_ap_per_class.png','latency_comparison.png','test/full/BoxPR_curve.png','test/sahi_t512_o15_i40/BoxPR_curve.png','val/full/BoxPR_curve.png','val/sahi_t512_o15_i40/BoxPR_curve.png'):
                return self.send({'error':'Hình không hợp lệ.'},status=404)
            return self.send((RESULTS/name).read_bytes(),'image/png')
        self.send({'error':'Không tìm thấy.'},status=404)

    def do_POST(self):
        url=urlparse(self.path);query=parse_qs(url.query)
        # Require a same-origin browser request; no public upload endpoint.
        if self.headers.get('X-DroneVision')!='local':
            return self.send({'error':'Yêu cầu không hợp lệ.'},status=403)
        if url.path == '/api/image/predict':
            mode=query.get('mode',['full'])[0]
            length=int(self.headers.get('Content-Length','0'))
            if mode not in (*vr.METHOD_NAMES,'compare') or not 0<length<=30*1024*1024:
                return self.send({'error':'Ảnh tối đa 30 MB; chọn phương pháp hợp lệ.'},status=400)
            if not DEMO_LOCK.acquire(blocking=False):
                return self.send({'error':'Đang xử lý ảnh khác. Vui lòng đợi.'},status=409)
            try:
                import cv2
                import numpy as np
                frame=cv2.imdecode(np.frombuffer(self.rfile.read(length),dtype=np.uint8),cv2.IMREAD_COLOR)
                if frame is None:raise ValueError('Không đọc được ảnh. Hãy dùng JPG hoặc PNG.')
                height,width=frame.shape[:2]
                data={}
                with vr.MODEL_LOCK:
                    for key in (list(vr.METHOD_NAMES) if mode=='compare' else [mode]):
                        detections=vr.predict(frame,key,.001).tolist()
                        calls=1
                        if key in ('sahi','soep_sahi'):
                            from sahi.slicing import get_slice_bboxes
                            setting=vr.SOEP_SAHI_CONFIG if key=='soep_sahi' else vr.SAHI_CONFIG
                            calls+=len(get_slice_bboxes(height,width,slice_height=setting['tile_size'],slice_width=setting['tile_size'],overlap_height_ratio=setting['overlap'],overlap_width_ratio=setting['overlap'],auto_slice_resolution=False))
                        data[key]=dict(width=width,height=height,tiles=calls,detections=detections,live=True,ground_truth={'available':False})
                return self.send(data)
            except Exception as error:return self.send({'error':str(error)},status=400)
            finally:DEMO_LOCK.release()
        if url.path == '/api/challenge/predict':
            name=query.get('image',[''])[0];mode=query.get('mode',['full'])[0]
            if name not in DEMO_NAMES or mode not in (*vr.METHOD_NAMES,'compare'):
                return self.send({'error':'Ảnh hoặc phương pháp không hợp lệ.'},status=400)
            if not DEMO_LOCK.acquire(blocking=False):
                return self.send({'error':'Đang xử lý ảnh khác. Vui lòng đợi.'},status=409)
            try:
                import cv2
                frame=cv2.imread(str(DEMO/'images'/name))
                height,width=frame.shape[:2]
                truth=read_ground_truth(DEMO/'labels'/(Path(name).stem+'.txt'),width,height)
                truth.update(pseudo=True,source='Roboflow Auto Label',reason='Nhãn Roboflow Auto Label; chưa xác minh thủ công.')
                data={}
                with vr.MODEL_LOCK:
                    for key in (list(vr.METHOD_NAMES) if mode=='compare' else [mode]):
                        cache=DEMO_CACHE/(Path(name).stem+'_'+key+'.json')
                        if cache.is_file():record=json.loads(cache.read_text(encoding='utf-8'))
                        else:
                            detections=vr.predict(frame,key,.001).tolist()
                            record=dict(image=name,width=width,height=height,tiles=1,detections=detections,live=True)
                            if key in ('sahi','soep_sahi'):
                                from sahi.slicing import get_slice_bboxes
                                setting=vr.SOEP_SAHI_CONFIG if key=='soep_sahi' else vr.SAHI_CONFIG
                                record['tiles']=len(get_slice_bboxes(height,width,slice_height=setting['tile_size'],slice_width=setting['tile_size'],overlap_height_ratio=setting['overlap'],overlap_width_ratio=setting['overlap'],auto_slice_resolution=False))+1
                            cache.write_text(json.dumps(record),encoding='utf-8')
                        data[key]={**record,'ground_truth':truth}
                return self.send(data)
            except Exception as error:
                return self.send({'error':str(error)},status=400)
            finally:DEMO_LOCK.release()
        if url.path=='/api/video/cancel':
            found=vr.cancel(query.get('id',[''])[0])
            return self.send({'cancelled':found},status=200 if found else 404)
        if url.path!='/api/video':return self.send({'error':'Không tìm thấy.'},status=404)
        if not UPLOAD_LOCK.acquire(blocking=False):
            return self.send({'error':'Đang nhận video khác. Vui lòng đợi.'},status=409)
        source=None
        try:
            if vr.busy():return self.send({'error':'Đang xử lý video khác. Hãy đợi hoặc dừng tác vụ hiện tại.'},status=409)
            length=int(self.headers.get('Content-Length','0'))
            if length<=0 or length>200*1024*1024:
                return self.send({'error':'Chọn video lớn hơn 0 và không quá 200 MB.'},status=400)
            conf=float(query.get('conf',['.6'])[0]);stride=int(query.get('stride',['5'])[0])
            mode=query.get('mode',['full'])[0]
            if not math.isfinite(conf) or not .05<=conf<=.9 or stride not in (1,2,5,10) or mode not in (*vr.METHOD_NAMES,'compare'):
                return self.send({'error':'Cấu hình video không hợp lệ.'},status=400)
            labels=query.get('labels',['1'])[0]=='1'
            annotation=style_options(query.get('font',['20'])[0],query.get('line',['3'])[0],
                                     query.get('limit',['30'])[0],query.get('legend',['1'])[0]=='1')
            source=vr.OUTPUT/(uuid.uuid4().hex+'_input.mp4')
            with source.open('wb') as f:
                remaining=length
                while remaining:
                    chunk=self.rfile.read(min(1024*1024,remaining))
                    if not chunk:raise ValueError('Upload video bị gián đoạn.')
                    f.write(chunk);remaining-=len(chunk)
            job=vr.create_job(source,list(vr.METHOD_NAMES) if mode=='compare' else [mode],conf,stride,labels,annotation,tracking=True)
            source=None
            return self.send({'id':job},status=202)
        except Exception as e:
            return self.send({'error':str(e)},status=400)
        finally:
            if source is not None:source.unlink(missing_ok=True)
            UPLOAD_LOCK.release()

if __name__ == '__main__':
    print('DroneVision local: http://127.0.0.1:7861', flush=True)
    ThreadingHTTPServer(('127.0.0.1',7861),Handler).serve_forever()
