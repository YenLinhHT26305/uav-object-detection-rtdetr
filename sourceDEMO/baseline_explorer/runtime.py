"""CPU-only, instrumented RT-DETR-L V1 inference. No modified model forward."""
from __future__ import annotations

import io
import inspect
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import ultralytics
from PIL import Image
from ultralytics import RTDETR
from ultralytics.models.rtdetr.predict import RTDETRPredictor
from ultralytics.nn.modules.utils import inverse_sigmoid
from ultralytics.utils.metrics import box_iou

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "sourceDEMO/huggingface_demo/inputs/baseline/best.pt"
EXAMPLES = ROOT / "sourceDEMO/huggingface_demo/inputs/examples"
SAMPLES = {p.name: p for p in sorted((EXAMPLES / "images").glob("*.jpg"))}
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 8_000_000


def decode_image(data: bytes) -> np.ndarray:
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Ảnh phải có dung lượng từ 1 byte đến 20 MB.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Ảnh vượt giới hạn 8 megapixel. Hãy chọn ảnh nhỏ hơn.")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Không đọc được ảnh. Hãy dùng PNG hoặc JPEG hợp lệ.") from exc
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Không giải mã được ảnh.")
    return bgr


def parse_labels(text: str | None) -> np.ndarray | None:
    if text is None:
        return None
    if len(text) > 1_000_000:
        raise ValueError("Tệp nhãn quá lớn.")
    rows = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            values = [float(x) for x in line.split()]
        except ValueError as exc:
            raise ValueError(f"Nhãn dòng {line_no} không phải số.") from exc
        if len(values) != 5 or not np.isfinite(values).all():
            raise ValueError(f"Nhãn dòng {line_no}: cần 5 số hữu hạn class cx cy w h.")
        cls, cx, cy, w, h = values
        if cls != int(cls) or not 0 <= cls < 10:
            raise ValueError(f"Nhãn dòng {line_no}: class phải là số nguyên 0–9.")
        if not all(0 <= v <= 1 for v in values[1:]) or w <= 0 or h <= 0:
            raise ValueError(f"Nhãn dòng {line_no}: tọa độ chuẩn hóa 0–1, w và h lớn hơn 0.")
        rows.append(values)
        if len(rows) > 2000:
            raise ValueError("Tối đa 2.000 hộp nhãn cho một ảnh.")
    return np.asarray(rows, dtype=np.float32).reshape(-1, 5)


def xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.array(boxes, dtype=np.float32, copy=True)
    out[..., :2] = boxes[..., :2] - boxes[..., 2:] / 2
    out[..., 2:] = boxes[..., :2] + boxes[..., 2:] / 2
    return out


class Engine:
    def __init__(self):
        if ultralytics.__version__ != "8.3.235":
            raise RuntimeError("Cần Ultralytics 8.3.235 trong environment local_demo/.venv.")
        self.model = None
        self.lock = threading.RLock()
        torch.set_num_threads(4)

    def analyze(self, bgr, labels, progress):
        with self.lock, torch.inference_mode():
            return self._analyze(bgr, labels, progress)

    def _analyze(self, bgr, labels, progress):
        started = time.perf_counter()
        progress(3, "Đang nạp baseline trên CPU")
        if self.model is None:
            self.model = RTDETR(str(CHECKPOINT)).model.cpu().float().eval()
        model = self.model
        layers, head = model.model, model.model[28]
        assert len(layers) == 29 and head.nc == 10
        assert head.num_queries == 300 and head.num_decoder_layers == 6
        assert not head.learnt_init_query and head.decoder.eval_idx == 5
        assert layers[19].f == 3 and layers[19].__class__.__name__ == "Conv"
        names = [model.names[i] for i in range(10)]
        predictor = RTDETRPredictor(overrides=dict(imgsz=640, device="cpu", conf=.6,
                                   half=False, max_det=300, save=False, verbose=False))
        predictor.imgsz = [640, 640]
        predictor.device = torch.device("cpu")
        predictor.model = SimpleNamespace(names=model.names, fp16=False)
        predictor.batch = (["analysis.jpg"], [bgr], [""])
        tensor = predictor.preprocess([bgr])
        cache, trace, aifi = {}, [], {}

        def aifi_hook(module, args, kwargs, output):
            value = args[2] if len(args) > 2 else kwargs["value"]
            aifi["qkv"] = [x.detach().clone() for x in [args[0], args[1], value]]
            aifi["output"] = output[0].detach().clone()

        hook = layers[11].ma.register_forward_hook(aifi_hook, with_kwargs=True)
        try:
            for i in range(28):
                m = layers[i]
                previous = tensor if i == 0 else cache[i - 1]
                if m.f == -1:
                    inp = previous
                elif isinstance(m.f, int):
                    inp = cache[m.f if m.f >= 0 else i + m.f]
                else:
                    inp = [previous if j == -1 else cache[j if j >= 0 else i + j] for j in m.f]
                before = time.perf_counter()
                out = m(inp)
                cache[i] = out
                sources = [i - 1 if j == -1 else j if j >= 0 else i + j
                           for j in (m.f if isinstance(m.f, list) else [m.f])]
                trace.append(dict(layer=i, name=m.__class__.__name__, sources=sources,
                                  inputs=[list(x.shape) for x in inp] if isinstance(inp, list) else [list(inp.shape)],
                                  shape=list(out.shape), ms=round((time.perf_counter()-before)*1000, 3)))
                if i == 9: progress(25, "Đã trích xuất P2–P5")
                if i == 11: progress(38, "Đã chạy AIFI")
                if i == 27: progress(53, "Đã hợp nhất CCFF")
        finally:
            hook.remove()
        expected = {1: (1,128,160,160), 3: (1,512,80,80), 7: (1,1024,40,40), 9: (1,2048,20,20),
                    21: (1,256,80,80), 24: (1,256,40,40), 27: (1,256,20,20)}
        assert all(tuple(cache[i].shape) == shape for i, shape in expected.items())
        features, shapes = head._get_encoder_input([cache[i] for i in [21,24,27]])
        embed, refs, enc_boxes, enc_logits = head._get_decoder_input(features, shapes)
        enc_features = head.enc_output(head.valid_mask * features)
        logits = head.enc_score_head(enc_features)
        indices = logits.max(-1).values.topk(300, dim=1).indices[0]
        torch.testing.assert_close(embed, enc_features[:, indices], rtol=0, atol=0)
        torch.testing.assert_close(enc_logits, logits[:, indices], rtol=0, atol=0)
        progress(64, "Đã chọn 300 query từ 8.400 vị trí")
        decoder, sampling, hooks = {}, {}, []

        def layer_hook(i):
            def hook(m, args, out):
                decoder.setdefault(i, {}).update(output=out.detach().clone(), reference=args[1].detach().clone())
            return hook

        def output_hook(store, i, key):
            def hook(m, args, out):
                store.setdefault(i, {})[key] = out.detach().clone()
            return hook

        def reference_hook(i):
            def hook(m, args):
                sampling.setdefault(i, {})["reference"] = args[1].detach().clone()
            return hook

        for i, layer in enumerate(head.decoder.layers):
            hooks.extend([layer.register_forward_hook(layer_hook(i)),
                          head.dec_bbox_head[i].register_forward_hook(output_hook(decoder, i, "delta")),
                          layer.cross_attn.register_forward_pre_hook(reference_hook(i)),
                          layer.cross_attn.sampling_offsets.register_forward_hook(output_hook(sampling, i, "offsets")),
                          layer.cross_attn.attention_weights.register_forward_hook(output_hook(sampling, i, "logits"))])
        try:
            db, ds = head.decoder(embed, refs, features, shapes, head.dec_bbox_head, head.dec_score_head, head.query_pos_head)
        finally:
            for hook in hooks: hook.remove()
        for i, row in decoder.items():
            row["boxes"] = (row["delta"] + inverse_sigmoid(row["reference"])).sigmoid()
            row["scores"] = head.dec_score_head[i](row["output"]).sigmoid()
        torch.testing.assert_close(decoder[5]["boxes"], db[0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(decoder[5]["scores"], ds[0].sigmoid(), rtol=1e-5, atol=1e-6)
        for i in range(1,6):
            torch.testing.assert_close(decoder[i]["reference"], decoder[i-1]["boxes"], rtol=1e-5, atol=1e-6)
        assert set(decoder) == set(range(6))
        progress(80, "Đã theo dõi đủ 6 tầng decoder")
        raw = torch.cat([decoder[5]["boxes"], decoder[5]["scores"]], -1)
        native = model(tensor)[0]
        torch.testing.assert_close(raw, native, rtol=1e-5, atol=2e-6)
        manual_result = predictor.postprocess((raw, None), tensor, [bgr])[0].boxes.data
        native_result = predictor.postprocess((native, None), tensor, [bgr])[0].boxes.data
        torch.testing.assert_close(manual_result, native_result, rtol=1e-5, atol=2e-3)
        replay, _ = layers[11].ma(*aifi["qkv"], need_weights=True)
        torch.testing.assert_close(replay, aifi["output"], rtol=1e-5, atol=2e-6)
        assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())
        progress(94, "Đã đối chiếu forward và hậu xử lý gốc")
        # Store tensor values only; no captured model/hook/graph is retained in sessions.
        np_decoder = [dict(boxes=decoder[i]["boxes"][0].numpy().copy(),
                           scores=decoder[i]["scores"][0].numpy().copy(),
                           reference=decoder[i]["reference"][0].numpy().copy()) for i in range(6)]
        np_sampling = []
        for i in range(6):
            mod = head.decoder.layers[i].cross_attn
            sc = sampling[i]
            off = sc["offsets"].view(1,300,8,3,4,2)
            weights = sc["logits"].view(1,300,8,12).softmax(-1).view(1,300,8,3,4)
            loc = sc["reference"][:,:,None,:,None,:2] + off / mod.n_points * sc["reference"][:,:,None,:,None,2:] * .5
            torch.testing.assert_close(weights.sum((-1,-2)), torch.ones((1,300,8)), rtol=1e-5, atol=1e-6)
            np_sampling.append(dict(points=loc[0].numpy().copy(), weights=weights[0].numpy().copy()))
        checks = [dict(name="Shape P2–P5 và F3–F5", passed=True),
                  dict(name="Chọn top-300 đúng đặc trưng và logit", passed=True),
                  dict(name="Đủ 6 tầng và đúng chuỗi reference", passed=True),
                  dict(name="Điểm/trọng số deformable attention", passed=True),
                  dict(name="Tái tính AIFI khớp output đã ghi nhận", passed=True),
                  dict(name="Tensor cuối khớp forward nguyên bản", passed=True,
                       max_error=float((raw-native).abs().max())),
                  dict(name="Hậu xử lý khớp RTDETRPredictor", passed=True, detections=len(manual_result)),
                  dict(name="Đã tháo toàn bộ hook", passed=True)]
        if labels is not None:
            checks.append(dict(name="Nhãn YOLO hợp lệ", passed=True, boxes=len(labels)))
        return dict(bgr=bgr, tensor_rgb=(tensor[0].permute(1,2,0).numpy()*255).round().astype(np.uint8),
                    features={i: v[0].numpy().copy() for i,v in cache.items()}, trace=trace,
                    aifi_qkv=aifi["qkv"], aifi_weights=None, aifi_lock=threading.Lock(),
                    decoder=np_decoder, sampling=np_sampling, enc_boxes=enc_boxes[0].numpy().copy(),
                    enc_scores=enc_logits[0].sigmoid().numpy().copy(), indices=indices.numpy().copy(),
                    encoder_scores=logits[0].sigmoid().max(-1).values.numpy().copy(), shapes=shapes,
                    names=names, labels=labels, checks=checks, seconds=round(time.perf_counter()-started,3))

    def aifi(self, data, head, row, col):
        with data["aifi_lock"]:
            if data["aifi_weights"] is None:
                with self.lock, torch.inference_mode():
                    _, weights = self.model.model[11].ma(*data["aifi_qkv"], need_weights=True, average_attn_weights=False)
                    torch.testing.assert_close(weights.sum(-1), torch.ones((1,8,400)), rtol=1e-5, atol=1e-6)
                    data["aifi_weights"] = weights[0].numpy().copy()
            a = data["aifi_weights"][:,row*20+col]
            values = (a.mean(0) if head == -1 else a[head]).reshape(20,20)
        return grid_response(values, [256,20,20], "attention", head=head, row=row, col=col,
                             total=float(values.sum()))


def grid_response(values, shape, kind, **extra):
    return dict(width=int(values.shape[1]), height=int(values.shape[0]), shape=shape, kind=kind,
                minimum=float(values.min()), maximum=float(values.max()),
                values=values.reshape(-1).astype(float).tolist(), **extra)


def summary(data):
    h,w = data["bgr"].shape[:2]
    idx = data["indices"]
    offsets = np.cumsum([0]+[a*b for a,b in data["shapes"]])
    queries = []
    for q, index in enumerate(idx.tolist()):
        level = int(np.searchsorted(offsets[1:], index, side="right"))
        hh,ww = data["shapes"][level]
        local = index-int(offsets[level])
        score = data["decoder"][5]["scores"][q]
        queries.append(dict(id=q, index=index, level=level+3,
                            x=float((local%ww+.5)/ww), y=float((local//ww+.5)/hh),
                            score=float(score.max()), cls=int(score.argmax()),
                            initial_box=data["enc_boxes"][q].astype(float).tolist()))
    return dict(width=w, height=h, input_shape=[1,3,640,640], names=data["names"],
                trace=data["trace"], queries=queries, shapes=data["shapes"],
                query_counts=[sum(q["level"]==i for q in queries) for i in [3,4,5]],
                has_labels=data["labels"] is not None, label_count=None if data["labels"] is None else len(data["labels"]),
                checks=data["checks"], seconds=data["seconds"], device="cpu", precision="FP32",
                decoder=[dict(boxes=r["boxes"].astype(float).tolist(),
                              scores=r["scores"].astype(float).tolist()) for r in data["decoder"]])


def detections(data, confidence):
    last=data["decoder"][5];scores=last["scores"].max(-1);classes=last["scores"].argmax(-1)
    indices=np.where(scores>confidence)[0]
    indices=indices[np.argsort(-scores[indices],kind="stable")][:300]
    boxes=xyxy(last["boxes"])
    result=[dict(query=int(q),box=boxes[q].astype(float).tolist(),score=float(scores[q]),cls=int(classes[q])) for q in indices]
    labels=data["labels"];evaluation=None;gt=[]
    if labels is not None:
        gt_boxes=xyxy(labels[:,1:]);gt=[dict(box=b.astype(float).tolist(),cls=int(labels[i,0])) for i,b in enumerate(gt_boxes)]
        ious=box_iou(torch.from_numpy(boxes[indices]),torch.from_numpy(gt_boxes)).numpy()
        used=set();tp=0
        for pi, pred in enumerate(result):
            eligible=[gi for gi in range(len(gt)) if gi not in used and gt[gi]["cls"]==pred["cls"]]
            gi=max(eligible,key=lambda j:ious[pi,j]) if eligible else None
            matched=gi is not None and ious[pi,gi]>=.5
            pred["matched"]=bool(matched)
            if matched:used.add(gi);tp+=1
        for gi,row in enumerate(gt):row["matched"]=gi in used
        evaluation=dict(tp=tp,fp=len(result)-tp,fn=len(gt)-tp,
                        precision=tp/len(result) if result else 0,recall=tp/len(gt) if gt else 0)
    return dict(detections=result,ground_truth=gt,evaluation=evaluation,confidence=confidence,
                rule="Theo lớp, ưu tiên confidence, IoU ≥ 0,5; minh họa một ảnh, không phải AP/mAP.")
