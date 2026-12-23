"""CPU SOEP instrumentation and faithful SAHI + FI with a cached replay of each source."""
import hashlib
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from ultralytics import RTDETR
from ultralytics.models.rtdetr.predict import RTDETRPredictor
from ultralytics.nn.modules import Conv
from sahi.models.ultralytics import UltralyticsDetectionModel
from sahi.predict import get_sliced_prediction
from sahi.postprocess.combine import NMSPostprocess
from sahi.prediction import ObjectPrediction
from sahi.slicing import get_slice_bboxes

import soep_modules
from research import INPUTS, catalog
from runtime import grid_response


def predictor(model,bgr,confidence=.001):
    p=RTDETRPredictor(overrides=dict(imgsz=640,device='cpu',conf=confidence,half=False,max_det=300,save=False,verbose=False))
    p.imgsz=[640,640];p.device=torch.device('cpu')
    p.model=SimpleNamespace(names=model.names,fp16=False)
    p.batch=(['analysis.jpg'],[bgr],[''])
    return p,p.preprocess([bgr])


def serialize(items):
    return [dict(box=p.bbox.to_xyxy(),score=float(p.score.value),cls=int(p.category.id)) for p in items]


def as_array(items):
    return np.asarray([p.bbox.to_xyxy()+[p.score.value,p.category.id] for p in items],np.float32).reshape(-1,6)


def merge(items,iou):
    return NMSPostprocess(match_threshold=iou,match_metric='IOU',class_agnostic=False)(items) if len(items)>1 else list(items)


def canonical(items):
    a=as_array(items)
    return a[np.lexsort(tuple(a[:,i] for i in [3,2,1,0,4,5]))] if len(a) else a


class ProposalEngine:
    def __init__(self):
        self.models={}
        self.lock=threading.RLock()

    def model(self,key):
        if key not in self.models:
            path=INPUTS/('baseline' if key=='baseline' else 'soep')/'best.pt'
            selection=catalog()['studies'][key]['selection']
            with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
            if digest!=selection['checkpoint_sha256']:raise ValueError('Checkpoint không khớp cấu hình đã chốt: '+key)
            model=RTDETR(str(path))
            model.model.cpu().float().eval()
            if key=='soep':
                m=model.model.model[19]
                assert isinstance(m,soep_modules.SOEPFusion) and m.f==[3,1]
                assert isinstance(m.p2_down,Conv) and m.p2_down.conv.kernel_size==(3,3) and m.p2_down.conv.stride==(2,2)
                assert isinstance(m.hf,soep_modules.HighFreqDetailBranch) and isinstance(m.att,soep_modules.CoordAtt)
            self.models[key]=model
        return self.models[key]

    def soep(self,bgr,progress):
        with self.lock,torch.inference_mode():
            started=time.perf_counter();progress(5,'Đang nạp checkpoint SOEP A1 trên CPU')
            wrapper=self.model('soep');model=wrapper.model;m=model.model[19]
            p,tensor=predictor(model,bgr,.001)
            captured={};handles=[]
            def capture(name):
                def hook(module,args,out):captured[name]=out.detach().clone()
                return hook
            def inputs(module,args):
                captured['p3']=args[0][0].detach().clone();captured['p2']=args[0][1].detach().clone()
            handles.append(m.register_forward_pre_hook(inputs))
            for name,module in [('p3_proj',m.p3_proj),('down',m.p2_down),('lowpass',m.hf.pool),('detail',m.hf.dw_conv),
                ('hf',m.hf),('gate_h',m.att.conv_h),('gate_w',m.att.conv_w),('att',m.att),('fuse',m.fuse),('out',m)]:
                handles.append(module.register_forward_hook(capture(name)))
            try:
                progress(25,'Đang ghi nhận P2/P3, HF, Coordinate Attention và hợp nhất')
                raw=model(tensor)[0]
            finally:
                for handle in handles:handle.remove()
            progress(60,'Đang kiểm tra các phép tính nội bộ và forward gốc')
            raw_reference=model(tensor)[0]
            torch.testing.assert_close(raw,raw_reference,rtol=1e-5,atol=2e-6)
            c=captured;ah=c['gate_h'].sigmoid();aw=c['gate_w'].sigmoid()
            torch.testing.assert_close(c['hf'],c['down']+m.hf.alpha*c['detail'],rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(c['att'],c['hf']*ah*aw,rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(c['out'],c['p3_proj']+m.gamma*c['fuse'],rtol=1e-5,atol=1e-6)
            c['highpass']=c['down']-c['lowpass'];c['concat']=torch.cat([c['p3_proj'],c['att']],1)
            c['gate_h']=ah;c['gate_w']=aw;c['gate_joint']=ah*aw;c['residual']=m.gamma*c['fuse']
            maps={key:grid_response((value.abs().mean(1)[0] if key not in ['gate_h','gate_w','gate_joint'] else value.mean(1)[0]).numpy(),list(value.shape),'activation' if not key.startswith('gate_') else 'attention') for key,value in c.items()}
            result=p.postprocess((raw,None),tensor,[bgr])[0].boxes.data.numpy()
            h,w=bgr.shape[:2];dets=[dict(box=(r[:4]/[w,h,w,h]).tolist(),score=float(r[4]),cls=int(r[5])) for r in result]
            assert all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())
            progress(98,'SOEP A1 đã chạy và kiểm chứng trên CPU')
            return dict(kind='soep',device='cpu',precision='FP32',gamma=float(m.gamma.item()),alpha=float(m.hf.alpha.item()),
                maps=maps,detections=dets,seconds=round(time.perf_counter()-started,3),
                parameters=sum(p.numel() for p in model.parameters()),
                checks=[dict(name='Checkpoint SHA256 và A1 no SPD đúng cấu hình',passed=True),dict(name='HF: x + α·Detail(x − AvgPool(x))',passed=True),
                    dict(name='CoordAtt: x·sigmoid(h)·sigmoid(w)',passed=True),dict(name='SOEP: P3_proj + γ·Fuse',passed=True),
                    dict(name='Forward có hook khớp forward gốc',passed=True,max_error=float((raw-raw_reference).abs().max())),dict(name='Đã tháo toàn bộ hook SOEP',passed=True)]),dict(
                        p3=c['p3_proj'][0].numpy().copy(),fuse=c['fuse'][0].numpy().copy(),gamma=float(m.gamma.item()),alpha=float(m.hf.alpha.item()),
                        features={key:c[key][0].numpy().copy() for key in ['down','lowpass','highpass','detail','hf','gate_h','gate_w','att']})

    def sahi(self,bgr,key,progress):
        with self.lock,torch.inference_mode():
            started=time.perf_counter();progress(3,'Đang nạp mô hình và cấu hình SAHI đã chọn')
            wrapper=self.model(key)
            settings=catalog()['studies'][key]['selection']['config']
            h,w=bgr.shape[:2]
            tiles=get_slice_bboxes(h,w,slice_height=settings['tile_size'],slice_width=settings['tile_size'],
                overlap_height_ratio=settings['overlap'],overlap_width_ratio=settings['overlap'],auto_slice_resolution=False)
            if len(tiles)>48:raise ValueError(f'Ảnh tạo {len(tiles)} vùng cắt. CPU local hỗ trợ tối đa 48 vùng; hãy giảm kích thước ảnh.')
            calls=[];objects=[];max_calls=len(tiles)+(len(tiles)>1)
            class Adapter(UltralyticsDetectionModel):
                def perform_inference(self,image):
                    result=self.model.predict(np.ascontiguousarray(image[:,:,::-1]),imgsz=640,batch=1,
                        device='cpu',half=False,conf=.001,max_det=300,verbose=False,save=False)[0]
                    self._original_predictions=[result.boxes.data];self._original_shape=image.shape
                    progress(min(92,5+int(85*(len(calls)+1)/max_calls)),f'SAHI {key}: lượt suy luận {len(calls)+1}/{max_calls}')
                def convert_original_predictions(self,shift_amount=[[0,0]],full_shape=None):
                    super().convert_original_predictions(shift_amount,full_shape)
                    local=list(self.object_prediction_list)
                    shifted=[p.get_shifted_object_prediction() for p in local]
                    index=len(calls);is_full=index>=len(tiles)
                    rect=[0,0,w,h] if is_full else tiles[index]
                    calls.append(dict(id=index,kind='full' if is_full else 'tile',rect=rect,local=serialize(local),shifted=serialize(shifted)))
                    objects.append(shifted)
            adapter=Adapter(model=wrapper,device='cpu',confidence_threshold=.001,image_size=640)
            result=get_sliced_prediction(np.ascontiguousarray(bgr[:,:,::-1]),adapter,
                slice_height=settings['tile_size'],slice_width=settings['tile_size'],
                overlap_height_ratio=settings['overlap'],overlap_width_ratio=settings['overlap'],
                perform_standard_pred=True,auto_slice_resolution=False,postprocess_type='NMS',postprocess_match_metric='IOU',
                postprocess_match_threshold=settings['merge_iou'],postprocess_class_agnostic=False,verbose=0)
            assert len(calls)==max_calls
            merged=merge([p for source in objects for p in source],settings['merge_iou'])
            np.testing.assert_allclose(canonical(merged),canonical(result.object_prediction_list),rtol=1e-5,atol=1e-4)
            official=as_array(result.object_prediction_list)
            if len(official):official=official[np.argsort(-official[:,4],kind='stable')[:300]]
            public=dict(kind='sahi_'+key,model=key,device='cpu',precision='FP32',config=settings,calls=calls,tiles=len(tiles),
                official=[dict(box=r[:4].tolist(),score=float(r[4]),cls=int(r[5])) for r in official],
                seconds=round(time.perf_counter()-started,3),confidence=.001,fi_executed=len(tiles)>1,
                checks=[dict(name='Đúng checkpoint và cấu hình SAHI + FI đã chốt',passed=True),dict(name='Số lượt gọi đúng lưới SAHI và nhánh FI',passed=True),
                    dict(name='Gộp lại các nguồn khớp get_sliced_prediction',passed=True),dict(name='NMS / IoU theo lớp; tối đa 300 dự đoán cuối',passed=True)])
            progress(98,'Đã kiểm chứng quá trình cắt, quy tọa độ và NMS')
            return public,dict(objects=objects,public=public)


def sahi_replay(private,confidence=.6,fi=True,iou=None):
    data=private['public'];threshold=data['config']['merge_iou'] if iou is None else iou
    sources=private['objects'] if fi else private['objects'][:data['tiles']]
    items=[p for source in sources for p in source]
    # Merge at the recorded inference confidence, cap 300, then apply the display threshold.
    # This preserves notebook behavior when many scores tie and avoids claiming a new inference run.
    merged=merge(items,threshold)
    array=as_array(merged)
    if len(array):array=array[np.argsort(-array[:,4],kind='stable')[:300]]
    keep=array[array[:,4]>confidence] if len(array) else array
    return dict(detections=[dict(box=r[:4].tolist(),score=float(r[4]),cls=int(r[5])) for r in keep],
        before=serialize([p for p in items if p.score.value>confidence]),total_before=len(items),total_after=len(merged),
        confidence=confidence,fi_requested=fi,fi_executed=fi and data['fi_executed'],merge_iou=threshold,
        selected_configuration=iou is None or iou==data['config']['merge_iou'])
