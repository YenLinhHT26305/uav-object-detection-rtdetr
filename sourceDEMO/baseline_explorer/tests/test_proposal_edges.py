"""CPU extension edge cases: one-tile FI, missing labels, expired sessions and size cap."""
import io
import json
import time
from pathlib import Path
import requests
from PIL import Image

http=requests.Session();http.trust_env=False;BASE='http://127.0.0.1:7862';checks=[]
def check(name,condition=True):
    assert condition,name
    checks.append(name);print('PASS',name,flush=True)
def get(path,code=200):
    r=http.get(BASE+path,timeout=60);assert r.status_code==code,(r.status_code,r.text[:200]);return r
def wait(path,expected='done'):
    for _ in range(600):
        s=get(path).json()
        if s['status']!='running':assert s['status']==expected,s;return s
        time.sleep(.2)
    raise AssertionError('CPU timeout')
def upload(size):
    image=Image.new('RGB',size,(40,70,50));stream=io.BytesIO();image.save(stream,format='JPEG')
    r=http.post(BASE+'/api/analyze',files={'image':('small.jpg',stream.getvalue(),'image/jpeg')},timeout=15)
    r.raise_for_status();root='/api/jobs/'+r.json()['id'];wait(root);return root
root=upload((320,180))
check('Unlabelled upload stays unlabelled',not get(root+'/summary').json()['has_labels'])
for kind in ['soep','sahi_baseline','sahi_soep']:
    response=http.post(BASE+root+'/extensions/'+kind,timeout=10);assert response.status_code==202
    if kind=='soep':
        r=http.post(BASE+root+'/extensions/sahi_baseline',timeout=10)
        check('Concurrent extension is rejected',r.status_code==409)
    wait(root+'/extensions/'+kind)
    data=get(root+'/extensions/'+kind+'/data').json()
    if kind.startswith('sahi'):
        check(kind+' one-tile input avoids redundant FI',data['tiles']==1 and len(data['calls'])==1 and not data['fi_executed'])
        model=kind.removeprefix('sahi_')
        on=get(root+'/sahi-replay?model='+model+'&fi=true').json()
        off=get(root+'/sahi-replay?model='+model+'&fi=false').json()
        check(kind+' FI toggle has identical one-tile detections',on['detections']==off['detections'] and not on['fi_executed'])
    else:check('SOEP handles small uploaded image',all(c['passed'] for c in data['checks']))
get(root+'/soep-gamma?multiplier=nan',422)
r=http.post(BASE+root+'/extensions/unknown',timeout=10)
check('Unknown extension and nonfinite gamma rejected',r.status_code==422)
large=upload((4000,2000))
plan=get(large+'/sahi-plan?model=soep').json()
check('Plan exposes over-48 CPU limit without inference',len(plan['rects'])>48 and not plan['runnable'])
r=http.post(BASE+large+'/extensions/sahi_soep',timeout=10);assert r.status_code==202
status=wait(large+'/extensions/sahi_soep','error')
check('Over-limit SAHI fails with clear size message','48' in status['message'])
new=upload((256,256))
get(root+'/extensions/soep/data',404)
check('Expired session extensions return 404')
r=http.post(BASE+new+'/extensions/soep',timeout=10);assert r.status_code==202
wait(new+'/extensions/soep')
check('CPU recovers after rejected oversized SAHI job')
samples=get('/api/config').json()['samples']
for sample in samples:
    r=http.post(BASE+'/api/analyze',data={'sample':sample['id']},timeout=10);r.raise_for_status()
    sample_root='/api/jobs/'+r.json()['id'];wait(sample_root)
    r=http.post(BASE+sample_root+'/extensions/soep',timeout=10);assert r.status_code==202
    wait(sample_root+'/extensions/soep')
    d=get(sample_root+'/extensions/soep/data').json()
    check('SOEP sample '+sample['id'],all(c['passed'] for c in d['checks']))
out=Path(__file__).resolve().parents[1]/'_qa/proposal_edges_results.json'
out.write_text(json.dumps(dict(passed=True,checks=checks),indent=2),encoding='utf-8')
