"""Exercise Gradio upload -> plain JSON -> queue -> four real inference modes."""
from pathlib import Path
import json,uuid,os,httpx,pickle,re
from multiprocessing.reduction import ForkingPickler

ROOT=Path(__file__).resolve().parents[3]
BASE=os.environ.get('DV_BASE_URL','http://127.0.0.1:7862')
CHECKS=[]
OUT=ROOT/'.tmp/hf_release_qa';OUT.mkdir(parents=True,exist_ok=True)
def passed(name):
    CHECKS.append(name);print('PASS',name,flush=True)
    (OUT/'results.json').write_text(json.dumps(CHECKS,indent=2),encoding='utf8')
def get(path):
    response=httpx.get(BASE+path,timeout=20);response.raise_for_status();return response
config=get('/config').json()
gpu=next(d for d in config['dependencies'] if d.get('api_name')=='infer')
assert gpu['collects_event_data'] is False and len(gpu['inputs'])==1
passed('GPU queue receives plain JSON, not unpicklable EventData')
html=get('/ui').text
for asset in re.findall(r'<script src="(/[^"?]+)',html):get(asset)
assert len(get('/api/challenge').json()['samples'])==10
assert len(get('/api/experiment-summary').json()['methods'])==4
examples=get('/api/config').json()['samples'];assert len(examples)==8
assert set(get('/api/predictions?image='+examples[0]).json())=={'full','sahi','soep','soep_sahi'}
passed('all UI assets, report, 8 four-method examples and 10 Roboflow images')
def upload(path):
    with Path(path).open('rb') as f:response=httpx.post(BASE+'/gradio_api/upload',files={'files':(Path(path).name,f)},timeout=60)
    response.raise_for_status();return response.json()[0]
def call(payload):
    session=uuid.uuid4().hex
    response=httpx.post(BASE+'/gradio_api/run/prepare_inference',json={'data':[],'event_data':payload,'session_hash':session},timeout=30)
    response.raise_for_status();prepared=response.json()['data'][0]
    assert pickle.loads(ForkingPickler.dumps(prepared))==payload
    response=httpx.post(BASE+'/gradio_api/queue/join',json={'data':[prepared],'fn_index':gpu['id'],'session_hash':session},timeout=30)
    response.raise_for_status();final=None
    with httpx.stream('GET',BASE+'/gradio_api/queue/data',params={'session_hash':session},timeout=180) as stream:
        for line in stream.iter_lines():
            if not line.startswith('data:'):continue
            event=json.loads(line[5:])
            if event.get('msg')=='process_completed':
                assert event['success'],event
                final=event['output']['data'][0];break
    assert final and final['state']=='done',final
    return final
common=dict(mode='compare',conf=.6,stride=1,labels=True,annotation={'font':13,'line':2,'limit':0,'legend':False})
result=call(dict(common,id=uuid.uuid4().hex,kind='image',path=upload(ROOT/'.tmp/local_demo_qa/image.jpg')))
assert set(result['predictions'])=={'full','sahi','soep','soep_sahi'}
assert result['predictions']['full']['detections']!=result['predictions']['soep']['detections']
assert any(d[4]<.6 for rec in result['predictions'].values() for d in rec['detections'])
assert result['predictions']['soep_sahi']['tiles']>1
passed('four-method real image inference, A1 checkpoint and low-confidence AP predictions')
result=call({**common,'id':uuid.uuid4().hex,'kind':'image','mode':'full','sample_name':'0000097_04301_d_0000034.jpg'})
assert result['predictions']['full']['ground_truth']['pseudo'] is True
assert result['predictions']['full']['ground_truth']['source']=='Roboflow Auto Label'
passed('queued Roboflow image uses its independent auto-labels')
result=call(dict(common,id=uuid.uuid4().hex,kind='video',path=upload(ROOT/'.tmp/local_demo_qa/video.mp4')))
assert len(result['results'])==4
for row in result['results']:
    assert row['frames_processed']==5 and row['tracking_enabled']
    assert row['width']==640 and row['height']==360
    assert row['sahi_add_full_image']==(row['mode'] in ('sahi','soep_sahi'))
    response=httpx.get(BASE+row['video_url'],headers={'Range':'bytes=0-99'},timeout=20)
    assert response.status_code==206 and len(response.content)==100
    csv=get(row['csv_url']).text;assert 'frame_width,frame_height,track_id' in csv.splitlines()[0]
(OUT/'video_result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
passed('four-method queued video, tracking, MP4 range playback and CSV dimensions')
print('ALL HUGGING FACE CPU QUEUE TESTS PASSED',flush=True)
