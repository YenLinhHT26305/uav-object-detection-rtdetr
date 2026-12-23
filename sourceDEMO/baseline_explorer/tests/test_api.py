"""Run against the real local CPU server: python baseline_explorer/tests/test_api.py."""
import io
import json
import math
import time
from pathlib import Path

import requests
from PIL import Image

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parents[1]/"_qa"
BASE="http://127.0.0.1:7862"
http=requests.Session();http.trust_env=False
checks=[]
def check(name,condition=True):
    assert condition,name
    checks.append(name);print("PASS",name,flush=True)
def get(path,code=200):
    r=http.get(BASE+path,timeout=30);assert r.status_code==code,(path,r.status_code,r.text[:300]);return r
def start(data=None,files=None,code=202):
    r=http.post(BASE+"/api/analyze",data=data,files=files,timeout=30)
    assert r.status_code==code,(r.status_code,r.text[:300]);return r
def wait(job):
    for _ in range(180):
        s=get(f"/api/jobs/{job}").json()
        if s["status"]!="running":assert s["status"]=="done",s;return
        time.sleep(.2)
    raise AssertionError("Analysis timeout")

check("Local server uses CPU",get('/api/health').json()['device']=='cpu')
config=get('/api/config').json();sample=config['samples'][0]['id']
check("Eight packaged examples",len(config['samples'])==8)
check("HTML/CSS/JS served",all(get(p).status_code==200 for p in ['/','/static/app.js','/static/style.css','/static/content.js']))
get('/api/sample-image?name=../../README.md',404);check("Sample paths restricted to known files")
start(code=400);check("Missing image rejected")
start(data={'sample':'missing.jpg'},code=404);check("Unknown sample rejected")
start(data={'sample':sample},files={'image':('x.jpg',b'abc','image/jpeg')},code=400);check("Two image sources rejected")
start(files={'image':('bad.jpg',b'not an image','image/jpeg')},code=400);check("Corrupted image rejected")
payload=(ROOT/'sourceDEMO/huggingface_demo/inputs/examples/images'/sample).read_bytes()
for txt in ['10 .5 .5 .1 .1','0.5 .5 .5 .1 .1','0 nan .5 .1 .1','0 .5 .5 0 .1','0 .5 .5 .1','car .5 .5 .1 .1']:
    start(files={'image':('image.jpg',payload,'image/jpeg'),'labels':('labels.txt',txt.encode(),'text/plain')},code=400)
check("Invalid classes, NaN, dimensions and malformed labels rejected")
buf=io.BytesIO();Image.new('RGB',(4000,2100),'white').save(buf,format='PNG')
start(files={'image':('large.png',buf.getvalue(),'image/png')},code=400);check("Images over eight megapixels rejected")
job=start(data={'sample':sample}).json()['id']
start(data={'sample':sample},code=409);check("Concurrent model analysis rejected while CPU busy")
wait(job);d=get(f'/api/jobs/{job}/summary').json()
check("Shape and decoder checks pass",all(c['passed'] for c in d['checks']))
check("Native forward exact match",next(c for c in d['checks'] if 'Tensor cuối' in c['name'])['max_error']==0)
check("Top-300 source positions preserved",len(d['queries'])==300 and sum(d['query_counts'])==300)
check("Six decoder outputs",len(d['decoder'])==6 and all(len(r['boxes'])==300 and len(r['scores'][0])==10 for r in d['decoder']))
check("Ten classes and 127 labels",len(d['names'])==10 and d['label_count']==127)
for i in range(28):
    g=get(f'/api/jobs/{job}/feature?layer={i}&channel=-1').json()
    assert len(g['values'])==g['width']*g['height'] and all(math.isfinite(v) for v in g['values'])
check("Every cached backbone/encoder block returns finite feature maps")
get(f'/api/jobs/{job}/feature?layer=19&channel=255');get(f'/api/jobs/{job}/feature?layer=19&channel=256',400)
get(f'/api/jobs/{job}/feature?layer=28',422);check("Feature layer/channel bounds enforced")
for h in range(-1,8):
    g=get(f'/api/jobs/{job}/aifi?head={h}&row=0&col=19').json()
    assert abs(sum(g['values'])-1)<1e-5 and len(g['values'])==400
get(f'/api/jobs/{job}/aifi?row=20',422);check("All AIFI heads and mean normalize to one; invalid cell rejected")
for level in [3,4,5]:
    g=get(f'/api/jobs/{job}/encoder-grid?level={level}').json()
    assert all(0<=v<=1 for v in g['values'])
check("All encoder confidence maps bounded zero to one")
for layer in range(1,7):
    for head in range(8):
        s=get(f'/api/jobs/{job}/sampling?layer={layer}&head={head}&query=299').json()
        assert len(s['points'])==3 and all(len(p)==4 for p in s['points'])
        assert abs(sum(sum(v) for v in s['weights'])-1)<1e-5
get(f'/api/jobs/{job}/sampling?query=300',422);check("Every decoder layer/head returns correct sampling points and weights")
p=get(f'/api/jobs/{job}/detections?confidence=.6').json()
check("Known sample reproduces notebook detections and matching",len(p['detections'])==47 and p['evaluation']['tp']==37 and p['evaluation']['fp']==10 and p['evaluation']['fn']==90)
zero=get(f'/api/jobs/{job}/detections?confidence=1').json();check("Confidence one handles empty predictions",not zero['detections'] and zero['evaluation']['fn']==127)
low=get(f'/api/jobs/{job}/detections?confidence=0').json();check("Confidence zero remains capped at 300",len(low['detections'])<=300)
get(f'/api/jobs/{job}/detections?confidence=-1',422)
check("Original and preprocessed images decode",all(Image.open(io.BytesIO(get(f'/api/jobs/{job}/image?kind={kind}').content)).width>0 for kind in ['original','input']))
check("Export includes real checks",get(f'/api/jobs/{job}/export').json()['checks']==d['checks'])
uploaded=start(files={'image':('upload.jpg',payload,'image/jpeg')}).json()['id'];wait(uploaded)
u=get(f'/api/jobs/{uploaded}/detections').json();check("Upload without labels has no invented metrics",u['evaluation'] is None and not u['ground_truth'])
labels=(ROOT/'sourceDEMO/huggingface_demo/inputs/examples/labels'/(Path(sample).stem+'.txt')).read_bytes()
labeled=start(files={'image':('upload.jpg',payload,'image/jpeg'),'labels':('labels.txt',labels,'text/plain')}).json()['id'];wait(labeled)
check("Upload with labels reproduces sample matching",get(f'/api/jobs/{labeled}/detections').json()['evaluation']==p['evaluation'])
get(f'/api/jobs/{job}/summary',404);check("Two-session memory cache evicts old sessions with clear response")
OUT.mkdir(exist_ok=True);(OUT/'api_results.json').write_text(json.dumps({'passed':True,'checks':checks},ensure_ascii=False,indent=2),encoding='utf8')
print('ALL API CHECKS PASSED',len(checks),flush=True)
