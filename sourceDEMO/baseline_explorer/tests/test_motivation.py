"""Check real CPU tensors, teaching arithmetic, all 27 trial configurations and bounds."""
import json,time
from pathlib import Path
import numpy as np
import requests

BASE='http://127.0.0.1:7862';http=requests.Session();http.trust_env=False;checks=[]
OUT=Path(__file__).resolve().parents[1]/'_qa'
def check(name,condition=True):
    assert condition,name
    checks.append(name);print('PASS',name,flush=True)
def get(path,code=200):
    r=http.get(BASE+path,timeout=60);assert r.status_code==code,(path,r.status_code,r.text[:200]);return r
def wait(path):
    for _ in range(600):
        state=get(path).json()
        if state['status']=='done':return
        assert state['status']!='error',state
        time.sleep(.2)
    raise AssertionError('CPU timeout')
sample=get('/api/config').json()['samples'][0]['id']
r=http.post(BASE+'/api/analyze',data={'sample':sample},timeout=15);r.raise_for_status();root='/api/jobs/'+r.json()['id'];wait(root)
original=get(root+'/summary').json()
get(root+'/motivation/hf',404)
r=http.post(BASE+root+'/extensions/soep',timeout=10);assert r.status_code==202;wait(root+'/extensions/soep')
for channel in [-1,0,255]:
    h=get(root+f'/motivation/hf?channel={channel}&amount=1').json()
    assert all(c['passed'] for c in h['checks']) and 0<=h['channel']<=255
    x=np.array(h['maps']['input']['values']);low=np.array(h['maps']['lowpass']['values']);high=np.array(h['maps']['highpass']['values'])
    np.testing.assert_allclose(low+high,x,rtol=1e-5,atol=2e-6)
    zero=get(root+f'/motivation/hf?channel={channel}&amount=0').json()
    np.testing.assert_array_equal(zero['maps']['input']['values'],zero['maps']['output']['values'])
    check(f'HF channel {channel}: native hook, lowpass+highpass and alpha-zero identity')
    for gate in ['none','h','w','both']:
        d=get(root+f'/motivation/coord?channel={channel}&gate={gate}&row=17&col=53').json()
        assert all(c['passed'] for c in d['checks'])
        weights=np.array(d['maps']['gate']['values']).reshape(80,80)
        assert np.isfinite(weights).all() and ((weights>=0)&(weights<=1)).all()
        if gate=='none':np.testing.assert_array_equal(d['maps']['input']['values'],d['maps']['output']['values'])
        if gate=='h':np.testing.assert_allclose(weights,np.broadcast_to(np.array(d['gate_h'])[:,None],(80,80)))
        if gate=='w':np.testing.assert_allclose(weights,np.broadcast_to(np.array(d['gate_w'])[None,:],(80,80)))
        if gate=='both':assert abs(d['point']['joint']-d['point']['h']*d['point']['w'])<1e-6
        assert abs(d['point']['after']-d['point']['before']*d['point']['active'])<2e-5
    check(f'CoordAtt channel {channel}: four gate modes, directions and selected point')
    for scale in [0,1,2]:
        d=get(root+f'/motivation/residual?channel={channel}&multiplier={scale}').json()
        assert d['replay_only'] and d['device']=='cpu'
        if scale==0:
            np.testing.assert_array_equal(d['maps']['input']['values'],d['maps']['output']['values'])
            assert d['metrics']['max_change']==0
    check(f'Residual channel {channel}: zero identity, trained and doubled gamma')
for path in ['/motivation/hf?channel=256','/motivation/hf?amount=nan','/motivation/hf?amount=3','/motivation/coord?gate=invalid',
    '/motivation/coord?row=80','/motivation/coord?col=-1','/motivation/residual?multiplier=-1',
    '/motivation/plan?tile_size=123','/motivation/plan?overlap=.22','/motivation/plan?merge_iou=.55','/motivation/plan?model=invalid']:
    get(root+path,422)
check('Out-of-range/nonfinite tensors and configurations rejected')
catalog=get('/api/research').json()
for model in ['baseline','soep']:
    study=catalog['studies'][model];known=0;chosen=0;untried=0
    for tile in [512,640,800]:
        for overlap in [.15,.2,.25]:
            layouts=[]
            for iou in [.4,.5,.6]:
                plan=get(root+f'/motivation/plan?model={model}&tile_size={tile}&overlap={overlap}&merge_iou={iou}').json()
                assert plan['calls']==plan['tiles']+(plan['tiles']>1) and plan['geometry_only']
                layouts.append(plan['rects']);chosen+=plan['selected']
                matching=[t for t in study['trials'] if (t['tile_size'],t['overlap'],t['merge_iou'])==(tile,overlap,iou)]
                if matching:known+=1;assert plan['subset_score']==matching[0]['score']
                else:untried+=1;assert plan['subset_score'] is None and not plan['trials']
                if plan['selected']:assert plan['validation_score']==study['selection']['validation_mAP50_95']
            assert layouts[0]==layouts[1]==layouts[2]
    check(model+' 27 configurations preserve actual scores; untried have no invented score',known==study['unique'] and chosen==1 and untried==27-study['unique'])
    check(model+' IoU never changes the slicing geometry')
assert original==get(root+'/summary').json()
check('Baseline session and original check results unchanged by teaching views')
(OUT/'motivation_results.json').write_text(json.dumps(dict(passed=True,checks=checks),indent=2),encoding='utf-8')
