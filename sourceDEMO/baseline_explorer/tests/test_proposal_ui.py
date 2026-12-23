"""Acceptance test of every proposal section using a real local CPU server/browser."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT=Path(__file__).resolve().parents[1]/'_qa'
checks=[]
def check(name,condition=True):
    assert condition,name
    checks.append(name);print('PASS',name,flush=True)

with sync_playwright() as p:
    browser=p.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport={'width':1600,'height':1000},accept_downloads=True)
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:7862')
    page.wait_for_function("document.querySelectorAll('#sample option').length===8")
    def ready():
        page.wait_for_function("!document.querySelector('#visual .loading') && document.querySelector('#visual').textContent.length>30",timeout=30000)
        assert page.locator('#error').is_hidden(),page.locator('#error').inner_text()
    def view(key):page.locator(f'[data-view="{key}"]').click();ready()
    def part(i):page.locator(f'[data-part="{i}"]').click();ready()
    def choose(selector,value):page.locator(selector).select_option(str(value));ready()
    def slide(selector,value):
        page.locator(selector).evaluate('(el,v)=>{el.value=v;el.dispatchEvent(new Event("input",{bubbles:true}))}',str(value));ready()
    def run(selector):
        page.locator(selector).click()
        page.wait_for_function("!S.busy && !document.querySelector('#visual .loading')",timeout=240000)
        ready()
    def shot(name):
        page.evaluate('window.scrollTo(0,0)');page.wait_for_timeout(100)
        page.screenshot(path=str(OUT/name),full_page=True)
    for key,count in [('reason',3),('soep',4),('sahi',3),('optuna',3),('evidence',2)]:
        view(key)
        for i in range(count):part(i)
        check(key+' handles all sections before image analysis')
    view('reason');part(0)
    run('#analyze')
    check('Analyze from proposal view finishes and leaves CPU actions enabled',not page.locator('#analyze').is_disabled())
    for i in range(3):part(i)
    part(0);check('Rationale uses actual GT and baseline image',page.locator('#reason-full').count()==1)
    shot('proposal_reason.png')
    view('soep');part(0)
    check('SOEP action enabled after baseline analysis',page.locator('#run-soep').is_enabled())
    run('#run-soep')
    for key in ['p3_proj','down','hf','att','concat','fuse','out']:
        page.locator(f'[data-map="{key}"]').click();ready()
        assert page.locator('#prop-'+key).count()==1
    page.locator('[data-block="hf"]').click();ready()
    check('SOEP flow nodes and all intermediate blocks display CPU maps',page.locator('#prop-hf').count()==1)
    shot('proposal_soep.png')
    part(1)
    check('HF and CoordAtt profiles display',page.locator('#visual canvas').count()==5)
    shot('proposal_attention.png')
    part(2)
    for value in [0,1,2]:slide('#gamma-multiplier',value)
    check('Gamma replay clearly marked as no new decoder inference','không chạy lại' in page.locator('#visual').inner_text())
    part(3)
    check('SOEP prediction and six real checks render',page.locator('#visual .pass').count()==6)
    view('sahi');part(0)
    for model in ['baseline','soep']:
        choose('#sahi-model',model)
        check(model+' SAHI plan shows checkpoint-specific overlap',('Overlap '+('15%' if model=='baseline' else '20%')) in page.locator('#visual').inner_text())
        choose('#tile-select',1)
        page.locator('#slice-grid').click(position={'x':45,'y':35});ready()
        run('#run-sahi')
        part(1);choose('#tile-select',1)
        check(model+' local and shifted boxes render',page.locator('#local-boxes').count()==1 and page.locator('#global-boxes').count()==1)
        part(2)
        for value in [0,1,.6]:slide('#sahi-confidence',value)
        page.locator('#sahi-fi').uncheck();ready()
        slide('#merge-iou',.7)
        check(model+' alternative replay is clearly labelled','Minh họa gộp lại' in page.locator('#visual').inner_text())
        page.locator('#sahi-fi').check();ready()
        slide('#merge-iou',.4)
        check(model+' default replay returns selected config','Đúng cấu hình đã chốt' in page.locator('#visual').inner_text())
        shot('proposal_sahi_'+model+'.png')
        part(0)
    view('optuna')
    for model in ['baseline','soep']:
        choose('#study-select',model)
        for i in range(3):part(i)
        part(1)
        for trial in range(8):
            page.locator(f'button[data-trial="{trial}"]').click();ready()
        check(model+' original eight trials selectable',page.locator('#visual .metric b').first.inner_text()=='7')
        page.locator('#play-trials').click()
        page.wait_for_timeout(6000);ready()
        part(2)
        check(model+' selection separates validation from test','548' in page.locator('#visual').inner_text() and '1.610' in page.locator('#visual').inner_text())
    part(1);shot('proposal_optuna.png')
    view('evidence');part(0)
    for metric in ['mAP50','recall','precision','mAP50_95']:choose('#evidence-metric',metric)
    check('Evidence distinguishes T4 benchmark from CPU','Tesla T4' in page.locator('#visual').inner_text() and 'CPU' in page.locator('#visual').inner_text())
    shot('proposal_evidence.png')
    part(1);run('#run-four')
    check('All four methods on same image',page.locator('.comparison-four canvas').count()==4)
    for value in [0,1,.6]:slide('#compare-confidence',value)
    shot('proposal_four.png')
    page.locator('#detail-toggle').click()
    check('Notebook provenance visible in detail mode',page.locator('#detail-panel').is_visible() and 'SHA256' in page.locator('#detail-panel').inner_text())
    page.locator('#detail-toggle').click()
    # Rapid changes: old asynchronous image/map replies must never replace the new view.
    for key in ['soep','sahi','optuna','baseline','reason','evidence']:
        page.locator(f'[data-view="{key}"]').click()
    ready();check('Rapid view changes preserve final section',page.locator('#eyebrow').inner_text()=='BẰNG CHỨNG THỰC NGHIỆM')
    for width in [1200,760,390]:
        page.set_viewport_size({'width':width,'height':1000})
        for key in ['soep','sahi','optuna','evidence']:
            view(key)
            check(f'{key} has no page overflow at {width}px',page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
    shot('proposal_mobile.png')
    page.set_viewport_size({'width':1600,'height':1000})
    view('soep');part(0)
    choose('#sample',page.locator('#sample option').nth(1).get_attribute('value'))
    check('Changing image invalidates all proposal results',page.locator('#visual canvas').count()==0 and 'Chưa chạy' in page.locator('#visual').inner_text())
    run('#analyze');run('#run-soep');part(3)
    check('SOEP runs on a second image after source invalidation',page.locator('#soep-pred').count()==1)
    view('baseline')
    for i in range(10):page.locator(f'[data-step="{i}"]').click();ready()
    check('Original baseline ten steps survive extensions',page.locator('#visual .pass').count()>=8)
    check('No uncaught JavaScript errors',not errors)
    browser.close()
(OUT/'proposal_ui_results.json').write_text(json.dumps(dict(passed=True,checks=checks,errors=errors),indent=2),encoding='utf-8')
