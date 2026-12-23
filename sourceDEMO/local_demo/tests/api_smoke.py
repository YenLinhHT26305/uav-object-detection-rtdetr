"""Real checkpoint and HTTP smoke tests, isolated from the user's running demo."""
from pathlib import Path
import sys, json, time, threading, urllib.request, urllib.error, re, csv, io
import cv2

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'sourceDEMO/local_demo'))
import server

OUT = ROOT / '.tmp/local_demo_qa'
OUT.mkdir(parents=True, exist_ok=True)
checks = []
http = server.ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
threading.Thread(target=http.serve_forever, daemon=True).start()
BASE = f'http://127.0.0.1:{http.server_port}'

def request(path, body=None, headers=None, expected=200):
    headers = {'X-DroneVision': 'local', **(headers or {})}
    req = urllib.request.Request(BASE + path, data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=240) as response:
            code, data, response_headers = response.status, response.read(), response.headers
    except urllib.error.HTTPError as error:
        code, data, response_headers = error.code, error.read(), error.headers
    assert code == expected, (path, code, data[:500])
    return data, response_headers

def get(path):
    return json.loads(request(path)[0])

def post(path, body=b'', expected=200):
    return json.loads(request(path, body, expected=expected)[0])

def passed(name, **details):
    checks.append(dict(name=name, status='pass', **details))
    print('PASS', name, json.dumps(details), flush=True)
    (OUT/'api_results.json').write_text(json.dumps(checks, indent=2), encoding='utf8')

def wait_job(job_id, timeout=240):
    started = time.monotonic()
    while time.monotonic()-started < timeout:
        job = get('/api/video/status?id='+job_id)
        if job['state'] in ('done','error','cancelled'):
            return job
        time.sleep(.25)
    raise AssertionError('Video timeout: '+str(job))

try:
    html = request('/')[0].decode('utf8')
    for asset in re.findall(r'(?:src|href)="(/[^"?]+)(?:\?[^" ]*)?"', html):
        if not asset.startswith('/plot'):
            request(asset)
    passed('all HTML assets available')
    config = get('/api/config')
    assert len(config['samples']) == 8 and len(config['classes']) == 10
    for name in config['samples']:
        data = get('/api/predictions?image='+name)
        assert set(data) == {'full','sahi','soep','soep_sahi'}
        for rec in data.values():
            assert rec['ground_truth']['available'] and all(len(d)==6 for d in rec['detections'])
        assert cv2.imdecode(__import__('numpy').frombuffer(request('/image?name='+name)[0], dtype='uint8'), 1) is not None
    passed('8 validation samples, four saved methods and ground truth')
    challenge = get('/api/challenge')['samples']
    assert len(challenge) == 10
    for name in challenge:
        request('/challenge-image?name='+name)
    passed('10 Roboflow images available')
    summary = get('/api/experiment-summary')
    assert len(summary['methods']) == 4
    for method in summary['methods']:
        assert method['metrics']['n_images']==1610 and len(method['per_class'])==10
        assert method['speed']['fps']>0
    passed('experiment tables, per-class metrics and speed sources')
    request('/api/predictions?image=missing.jpg', expected=404)
    request('/api/results?split=bad', expected=400)
    post('/api/image/predict?mode=bad', b'bad', expected=400)
    post('/api/image/predict?mode=full', b'bad', expected=400)
    post('/api/video?stride=0', b'bad', expected=400)
    post('/api/video/cancel?id=missing', expected=404)
    passed('invalid inputs return errors')
    frame = cv2.imread(str(server.IMAGES/config['samples'][0]))
    frame = cv2.resize(frame,(640,360))
    ok, image = cv2.imencode('.jpg',frame); assert ok
    started=time.monotonic()
    predictions=post('/api/image/predict?mode=compare',image.tobytes())
    assert set(predictions)==set(server.vr.METHOD_NAMES)
    for key, rec in predictions.items():
        assert (rec['width'],rec['height'])==(640,360) and rec['live']
        assert not rec['ground_truth']['available']
        assert all(len(d)==6 and 0<=d[4]<=1 and 0<=d[5]<10 for d in rec['detections'])
    (OUT/'uploaded_image_predictions.json').write_text(json.dumps(predictions),encoding='utf8')
    cv2.imwrite(str(OUT/'image.jpg'),frame)
    passed('real uploaded image inference, all four methods', seconds=round(time.monotonic()-started,2), counts={k:len(v['detections']) for k,v in predictions.items()})
    # Use a small real image to test the challenge cache path without a long CPU run.
    small_challenge=next(n for n in challenge if n.startswith('0000097'))
    data=post('/api/challenge/predict?image='+small_challenge+'&mode=full')
    assert data['full']['ground_truth']['pseudo'] is True
    assert data['full']['ground_truth']['source']=='Roboflow Auto Label'
    passed('Roboflow prediction and auto-label provenance')
    video=OUT/'video.mp4'
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),10,(640,360))
    assert writer.isOpened()
    for index in range(5): writer.write(frame)
    writer.release()
    body=video.read_bytes()
    started=time.monotonic()
    created=post('/api/video?mode=compare&stride=1&conf=.6',body,expected=202)
    job=wait_job(created['id'])
    assert job['state']=='done',job
    assert len(job['results'])==4
    for result in job['results']:
        assert result['frames_processed']==5 and result['tracking_enabled'] and result['output_fps']==10
        raw,headers=request(result['video_url'])
        assert len(raw)>100 and headers.get('Content-Type')=='video/mp4'
        partial,headers=request(result['video_url'],headers={'Range':'bytes=0-31'},expected=206)
        assert len(partial)==32 and headers.get('Content-Range').startswith('bytes 0-31/')
        request(result['video_url'],headers={'Range':'bytes=999999999-'},expected=416)
        text=request(result['csv_url'])[0].decode('utf-8-sig')
        rows=list(csv.DictReader(io.StringIO(text)))
        assert all(int(r['frame_index'])<5 for r in rows)
        assert 'track_id' in text.splitlines()[0]
        _,headers=request(result['video_url']+'?download=1')
        assert headers.get('Content-Disposition','').startswith('attachment;')
        cap=cv2.VideoCapture(str(server.vr.OUTPUT/created['id']/(result['mode']+'_detected.mp4')))
        assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==5
        assert cap.read()[0];cap.release()
    passed('real 4-method video, tracking, H264 playback, CSV, range and downloads', seconds=round(time.monotonic()-started,2), job=created['id'])
    for stride in (2,5,10):
        job=wait_job(post('/api/video?mode=full&stride='+str(stride),body,expected=202)['id'])
        assert job['state']=='done',job
        result=job['results'][0]
        assert result['frames_processed']==(5+stride-1)//stride and result['output_fps']==10/stride
    passed('frame sampling N=1,2,5,10 preserves output duration')
    # One oversized frame confirms resizing and playable even dimensions.
    large=OUT/'video_above_fullhd.mp4'
    writer=cv2.VideoWriter(str(large),cv2.VideoWriter_fourcc(*'mp4v'),10,(1922,1082))
    assert writer.isOpened();writer.write(cv2.resize(frame,(1922,1082)));writer.release()
    resized=wait_job(post('/api/video?mode=full&stride=1',large.read_bytes(),expected=202)['id'])
    assert resized['state']=='done',resized
    assert (resized['results'][0]['width'],resized['results'][0]['height'])==(1918,1080)
    passed('above-Full-HD video resizes proportionally before inference')
    created=post('/api/video?mode=compare&stride=1',body,expected=202)
    post('/api/video?mode=full&stride=1',body,expected=409)
    post('/api/video/cancel?id='+created['id'])
    cancelled=wait_job(created['id'])
    assert cancelled['state']=='cancelled',cancelled
    passed('cancel video and release processing slot')
    bad=post('/api/video?mode=full&stride=1',b'not a video',expected=202)
    assert wait_job(bad['id'])['state']=='error'
    passed('corrupt video fails cleanly')
finally:
    http.shutdown()
print('ALL API SMOKE TESTS PASSED',flush=True)
