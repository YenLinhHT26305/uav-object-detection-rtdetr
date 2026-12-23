"""Smoke test every packaged sample against the running CPU server."""
import json
import time
from pathlib import Path
import requests

http=requests.Session();http.trust_env=False
BASE='http://127.0.0.1:7862'
rows=[]
for sample in http.get(BASE+'/api/config',timeout=10).json()['samples']:
    response=http.post(BASE+'/api/analyze',data={'sample':sample['id']},timeout=10)
    response.raise_for_status()
    job=response.json()['id']
    for _ in range(180):
        result=http.get(BASE+'/api/jobs/'+job,timeout=10).json()
        if result['status']=='done':break
        assert result['status']!='error',result
        time.sleep(.2)
    else:raise AssertionError('Sample timed out: '+sample['id'])
    data=http.get(BASE+'/api/jobs/'+job+'/summary',timeout=10).json()
    assert all(c['passed'] for c in data['checks']),data['checks']
    raw_max_error=next(c['max_error'] for c in data['checks'] if 'max_error' in c)
    assert raw_max_error==0
    for path in ['aifi?head=0&row=0&col=0','sampling?query=299&layer=6&head=7','detections?confidence=.6']:
        value=http.get(BASE+'/api/jobs/'+job+'/'+path,timeout=20)
        value.raise_for_status()
    predictions=value.json()
    rows.append(dict(sample=sample['id'],seconds=data['seconds'],detections=len(predictions['detections']),query_counts=data['query_counts'],checks=len(data['checks']),raw_max_error=raw_max_error))
    print('PASS',rows[-1],flush=True)
out=Path(__file__).resolve().parents[1]/'_qa'/'samples_results.json'
out.write_text(json.dumps(dict(passed=True,samples=rows),indent=2),encoding='utf-8')
