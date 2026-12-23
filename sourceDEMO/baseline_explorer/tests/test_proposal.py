"""Exercise real CPU SOEP, both SAHI checkpoints, notebook contracts and replay APIs."""
import json
import time
from pathlib import Path
import requests
import numpy as np

BASE='http://127.0.0.1:7862';http=requests.Session();http.trust_env=False
OUT=Path(__file__).resolve().parents[1]/'_qa';checks=[]
def get(path,code=200):
    r=http.get(BASE+path,timeout=120);assert r.status_code==code,(r.status_code,r.text[:300]);return r
def check(name,condition=True):
    assert condition,name
    checks.append(name);print('PASS',name,flush=True)
def wait(path):
    for _ in range(900):
        s=get(path).json()
        if s['status']=='done':return
        assert s['status']!='error',s
        time.sleep(.2)
    raise AssertionError('CPU job timeout')
catalog=get('/api/research').json()
check('Notebook AST and configuration checks',all(c['passed'] for c in catalog['checks']))
check('Actual A1 disables SPD/NWD/Mosaic',not catalog['training']['config']['use_spd'] and not catalog['training']['config']['use_nwd'] and catalog['training']['augmentation']['mosaic']==0)
check('Two original studies contain eight trials, seven/six unique configurations',[catalog['studies'][k]['unique'] for k in ['baseline','soep']]==[7,6])
check('Checkpoint-specific overlap differs correctly',[catalog['studies'][k]['selection']['config']['overlap'] for k in ['baseline','soep']]==[.15,.2])
sample=get('/api/config').json()['samples'][0]['id']
r=http.post(BASE+'/api/analyze',data={'sample':sample},timeout=10);r.raise_for_status();job=r.json()['id'];root='/api/jobs/'+job
wait(root);base=get(root+'/summary').json()
get(root+'/extensions/soep/data',404)
results={}
for kind in ['soep','sahi_baseline','sahi_soep']:
    r=http.post(BASE+root+'/extensions/'+kind,timeout=10);assert r.status_code==202,r.text
    duplicate=http.post(BASE+'/api/analyze',data={'sample':sample},timeout=10)
    check('CPU busy guard during '+kind,duplicate.status_code==409)
    wait(root+'/extensions/'+kind)
    d=get(root+'/extensions/'+kind+'/data').json();results[kind]=d
    check(kind+' runs in CPU FP32 and passes checks',d['device']=='cpu' and d['precision']=='FP32' and all(c['passed'] for c in d['checks']))
    r=http.post(BASE+root+'/extensions/'+kind,timeout=10)
    check(kind+' reuses completed session cache',r.json()['cached'])
    if kind=='soep':
        for map_name in ['p2','p3','p3_proj','down','highpass','detail','hf','gate_h','gate_w','gate_joint','att','concat','fuse','residual','out']:
            a=d['maps'][map_name]
            assert len(a['values'])==a['width']*a['height'] and np.isfinite(a['values']).all()
        check('SOEP intermediate maps have finite values and correct shapes',d['maps']['p2']['shape']==[1,128,160,160] and d['maps']['concat']['shape']==[1,512,80,80])
        for name in ['gate_h','gate_w','gate_joint']:
            assert all(0<=v<=1 for v in d['maps'][name]['values'])
        check('Coordinate attention returns bounded directional and joint weights')
        for scale,name in [(0,'p3_proj'),(1,'out')]:
            gamma=get(root+f'/soep-gamma?multiplier={scale}').json()
            np.testing.assert_allclose(gamma['values'],d['maps'][name]['values'],rtol=1e-5,atol=1e-6)
        check('Gamma zero and trained gamma reproduce the correct feature maps')
        get(root+'/soep-gamma?multiplier=2');get(root+'/soep-gamma?multiplier=3',422)
    else:
        model=kind.removeprefix('sahi_')
        check(kind+' records actual tiles plus full-image call',len(d['calls'])==d['tiles']+1 and d['calls'][-1]['kind']=='full')
        for call in d['calls']:
            for local,shifted in zip(call['local'],call['shifted']):
                np.testing.assert_allclose(np.array(local['box'])+np.array(call['rect'][:2]*2),shifted['box'],atol=1e-4)
        check(kind+' coordinate shifts match every retained source box')
        replay=get(root+f'/sahi-replay?model={model}&confidence=0.001').json()
        assert len(replay['detections'])==len(d['official'])
        np.testing.assert_allclose([p['box']+[p['score'],p['cls']] for p in replay['detections']],[p['box']+[p['score'],p['cls']] for p in d['official']],rtol=1e-5,atol=1e-4)
        check(kind+' cached default NMS matches official SAHI output')
        for fi in ['true','false']:
            for confidence in [0,.6,1]:
                replay=get(root+f'/sahi-replay?model={model}&fi={fi}&confidence={confidence}').json()
                assert len(replay['detections'])<=300
                if confidence==1:assert not replay['detections']
        get(root+f'/sahi-replay?model={model}&iou=.7')
        get(root+f'/sahi-replay?model={model}&iou=1',422)
        check(kind+' FI toggle, confidence and alternative NMS replay work')
get(root+'/sahi-replay?model=unknown',422)
assert get(root+'/summary').json()==base
check('Baseline session survives all extensions unchanged')
OUT.mkdir(exist_ok=True)
(OUT/'proposal_results.json').write_text(json.dumps(dict(passed=True,checks=checks,job=job,timings={k:v['seconds'] for k,v in results.items()},gamma=results['soep']['gamma'],alpha=results['soep']['alpha']),indent=2),encoding='utf-8')
print('ALL PROPOSAL CHECKS PASSED',len(checks),flush=True)
