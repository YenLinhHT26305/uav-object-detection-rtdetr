"""Real browser/CPU acceptance of every interactive design-rationale view."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT=Path(__file__).resolve().parents[1]/'_qa';checks=[]
def check(name,condition=True):
    assert condition,name
    checks.append(name);print('PASS',name,flush=True)
with sync_playwright() as p:
    browser=p.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport={'width':1600,'height':1000})
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:7862/?view=reason&method=p2')
    page.wait_for_function("document.querySelectorAll('#sample option').length===8")
    def ready():
        page.wait_for_function("!document.querySelector('#visual .loading') && document.querySelector('#visual').textContent.length>20",timeout=60000)
        assert page.locator('#error').is_hidden(),page.locator('#error').inner_text()
    def part(i):page.locator(f'[data-part="{i}"]').click();ready()
    def choose(id,value):page.locator('#'+id).select_option(str(value));ready()
    def slide(id,value):
        page.locator('#'+id).evaluate('(el,v)=>{el.value=v;el.dispatchEvent(new Event("input",{bubbles:true}))}',str(value));ready()
    def run(id,expected):
        page.locator('#'+id).click()
        page.wait_for_function("selector=>!S.busy && document.querySelector(selector)!==null",arg=expected,timeout=240000)
        ready()
    def shot(name):
        page.evaluate('window.scrollTo(0,0)');page.wait_for_timeout(100)
        page.screenshot(path=str(OUT/name),full_page=True)
    ready()
    check('Direct URL opens interactive rationale rather than baseline',page.locator('[data-view="reason"]').get_attribute('class')=='active' and page.locator('#mot-target').count()==1)
    check('Rationale has eight coherent sections',page.locator('[data-part]').count()==8)
    for i in range(8):part(i)
    check('All rationale sections usable before analysis')
    part(1);run('analyze','#mot-p2')
    check('P2/P3/P5 actual maps, source and matching photo crop render',page.locator('#visual canvas').count()==5)
    coverage=[int(row.locator('td').last.inner_text()) for row in page.locator('#visual tbody tr').all()]
    check('Same target covers at least as many cells on finer backbone grids',len(coverage)==3 and coverage[0]>=coverage[1]>=coverage[2]>=1)
    initial=page.locator('#mot-target').input_value()
    page.locator('#mot-object-image').click(position={'x':110,'y':60});ready()
    check('Clicking image selects a real target',page.locator('#mot-target').input_value()!='-1')
    choose('mot-target',page.locator('#mot-target option').nth(2).get_attribute('value'))
    page.locator('#mot-grid').uncheck();ready();page.locator('#mot-grid').check();ready()
    page.locator('#mot-zoom').uncheck();ready();page.locator('#mot-zoom').check();ready()
    slide('mot-window',.2);slide('mot-window',.12)
    check('Target, grid, zoom and shared region controls work')
    shot('motivation_p2.png')
    selected=page.locator('#mot-target').input_value()
    part(2);check('Same object persists into HF rationale',page.locator('#mot-target').input_value()==selected)
    run('mot-run-soep','#mot-difference')
    for stage in ['lowpass','highpass','output']:choose('mot-hf-stage',stage)
    for amount in [0,1,2]:slide('mot-alpha',amount)
    for channel in [0,255]:slide('mot-channel',channel)
    page.locator('#mot-auto').click();ready()
    check('HF stages, signed maps, learned-alpha replay and channels work',page.locator('#mot-enhanced').count()==1 and 'không chạy lại decoder' in page.locator('#visual').inner_text())
    slide('mot-alpha',1);shot('motivation_hf.png')
    part(3)
    for gate in ['none','h','w','both']:choose('mot-gate',gate)
    slide('mot-row',79);slide('mot-col',0)
    page.locator('#mot-coord-gate').click(position={'x':40,'y':55});ready()
    check('CoordAtt H/W toggles and clicked point update',page.locator('#mot-row').input_value()!='79')
    check('CoordAtt profiles and before/gate/after maps render',page.locator('#visual canvas').count()==4 and 'max sai lệch 0' in page.locator('#visual').inner_text())
    shot('motivation_coord.png')
    part(4)
    for value in [0,1,2]:slide('mot-gamma',value)
    page.locator('#mot-gamma-zero').click();ready()
    check('Gamma-zero button sets zero residual',page.locator('#mot-gamma').input_value()=='0')
    page.locator('#mot-gamma-trained').click();ready()
    check('Trained gamma button restores checkpoint multiplier',page.locator('#mot-gamma').input_value()=='1')
    shot('motivation_residual.png')
    part(5)
    for model in ['baseline','soep']:
        choose('mot-model',model)
        check(model+' geometric scale demo has actual full/tile inputs',page.locator('#mot-full-input').count()==1 and page.locator('#mot-tile-input').count()==1)
        check(model+' both comparison inputs remain 640 by 640',page.locator('#mot-full-input').evaluate('c=>c.width===640&&c.height===640') and page.locator('#mot-tile-input').evaluate('c=>c.width===640&&c.height===640'))
        choose('mot-tile',0)
        run('mot-run-sahi','#mot-fi-on')
        page.locator('#mot-fi').uncheck();ready()
        page.locator('#mot-fi').check();ready()
        for value in [0,1,.6]:slide('mot-confidence',value)
        check(model+' FI rationale uses actual CPU detections and source toggle',page.locator('#mot-fi-off').count()==1 and 'không chạy lại mạng' in page.locator('#visual').inner_text())
    shot('motivation_sahi.png')
    part(6)
    for model in ['baseline','soep']:
        choose('mot-study',model)
        for trial in range(8):choose('mot-trial',trial)
        check(model+' all trial choices update geometry and real scores',page.locator('#mot-trial-grid').count()==1 and 'Điểm đã đánh giá thật' in page.locator('#visual').inner_text())
        # Known untried combination in both recorded studies.
        choose('mot-tile-size',640);choose('mot-overlap',.25);choose('mot-merge-iou',.4)
        check(model+' untried configuration shows no invented validation score','Chưa có điểm validation' in page.locator('#visual').inner_text())
        page.locator('button[data-mot-trial="3"]').click();ready()
        check(model+' chart buttons restore complete trial config',page.locator('#mot-trial').input_value()=='3')
    shot('motivation_optuna.png')
    for width in [1200,760,390]:
        page.set_viewport_size({'width':width,'height':1000})
        for i in range(1,7):
            part(i)
            check(f'Interactive rationale {i} no overflow at {width}px',page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
    shot('motivation_mobile.png')
    page.set_viewport_size({'width':1600,'height':1000})
    # Rapid async changes must leave the final section intact.
    for i in [2,3,4,1,6]:page.locator(f'[data-part="{i}"]').click()
    ready();check('Rapid rationale changes do not paint stale tensors',page.locator('#mot-trial-grid').count()==1)
    part(2)
    choose('sample',page.locator('#sample option').nth(1).get_attribute('value'))
    check('New image clears all old motivation tensors',page.locator('#mot-enhanced').count()==0 and page.locator('#mot-run-soep').is_disabled())
    run('analyze','#mot-run-soep');run('mot-run-soep','#mot-difference')
    check('Second image regenerates new CPU rationale data',page.locator('#mot-difference').count()==1)
    # Upload without labels: a point-picked region remains interactive and never claims FN.
    import requests
    http=requests.Session();http.trust_env=False
    config=http.get('http://127.0.0.1:7862/api/config').json()
    payload=http.get('http://127.0.0.1:7862/api/sample-image',params={'name':config['samples'][0]['id']}).content
    page.locator('#upload').set_input_files({'name':'unlabelled.jpg','mimeType':'image/jpeg','buffer':payload})
    part(1);run('analyze','#mot-p2')
    page.locator('#mot-object-image').click(position={'x':90,'y':50});ready()
    check('Unlabelled input supports manual focus without invented GT','Vùng tự chọn, chưa khẳng định' in page.locator('#visual').inner_text() and page.locator('#mot-target option').count()==1)
    page.locator('[data-view="baseline"]').click();ready()
    for i in range(10):page.locator(f'[data-step="{i}"]').click();ready()
    check('Baseline ten steps still work after rationale exploration',page.locator('#visual .pass').count()>=8)
    check('No uncaught JavaScript errors',not errors)
    browser.close()
(OUT/'motivation_ui_results.json').write_text(json.dumps(dict(passed=True,checks=checks,errors=errors),indent=2),encoding='utf-8')
