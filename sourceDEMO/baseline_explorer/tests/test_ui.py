"""Real browser acceptance checks. Run with a Python containing Playwright."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent.parent
OUT=HERE/'_qa'
OUT.mkdir(exist_ok=True)
checks=[]
def check(name, condition=True):
    assert condition,name
    checks.append(name)
    print('PASS',name,flush=True)

with sync_playwright() as p:
    browser=p.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport={'width':1600,'height':1000},accept_downloads=True)
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:7862')
    page.wait_for_function("document.querySelectorAll('#sample option').length===8")
    def ready():
        page.wait_for_function("!document.querySelector('#visual .loading') && document.querySelector('#visual').textContent.length>30")
        assert page.locator('#error').is_hidden(),page.locator('#error').inner_text()
    def stage(i):
        page.locator(f'[data-step="{i}"]').click();ready()
    def choose(selector,value):
        page.locator(selector).select_option(str(value));ready()
    def slide(selector,value):
        page.locator(selector).evaluate('(el,v)=>{el.value=v;el.dispatchEvent(new Event("input",{bubbles:true}))}',str(value));ready()
    def analyze():
        page.locator('#analyze').click()
        page.wait_for_function('S.data!==null && !S.busy',timeout=60000)
        ready()
    analyze()
    check('Sample analysis finishes; all ten steps unlocked',page.locator('.step-button:disabled').count()==0)
    for i in range(10):
        stage(i)
        check(f'Stage {i+1} renders real data',page.locator('#visual canvas, #visual .status-check').count()>0)
    stage(1)
    for level in [2,3,4,5]:
        page.locator(f'[data-level="{level}"]').click();ready()
        choose('#feature-mode','channel')
        slide('#channel',page.locator('#channel').get_attribute('max'))
    stage(2)
    check('Projection clamps channel carried from 2048-channel backbone',page.evaluate('S.channel')==255)
    for level in [3,4,5]:choose('#projection',level)
    choose('#feature-mode','mean')
    check('Mean activation disables channel slider',page.locator('#channel').is_disabled())
    stage(3)
    for head in range(-1,8):choose('#aifi-head',head)
    slide('#aifi-row',19);slide('#aifi-col',0)
    page.locator('#aifi-grid').click(position={'x':45,'y':35});ready()
    check('AIFI grid click updates coordinates',page.evaluate('S.row')!=19)
    page.screenshot(path=str(OUT/'aifi.png'),full_page=True)
    stage(4)
    for layer in range(12,28):choose('#ccff-node',layer)
    for layer in [12,17,21,24,27]:
        page.locator(f'[data-node="{layer}"]').click();ready()
        assert page.locator('#ccff-node').input_value()==str(layer)
    check('All 16 CCFF blocks and five diagram nodes work')
    page.screenshot(path=str(OUT/'ccff.png'),full_page=True)
    stage(5)
    for level in [3,4,5]:choose('#grid-level',level)
    for level in [3,4,5]:page.locator(f'#level-{level}').uncheck();ready()
    page.locator('#query-photo').click(position={'x':30,'y':30});ready()
    for level in [3,4,5]:page.locator(f'#level-{level}').check();ready()
    page.locator('#query-photo').click(position={'x':60,'y':45});ready()
    choose('#query-select',299)
    stage(6)
    check('Same query ID persists between architecture stages',page.locator('#query-select').input_value()=='299')
    for layer in range(1,7):slide('#decoder-layer',layer)
    page.locator('#zoom').uncheck();ready()
    page.locator('#all-layers').check();ready()
    check('Six decoder stages displayed together',page.locator('#visual canvas').count()==6)
    page.screenshot(path=str(OUT/'decoder.png'),full_page=True)
    page.locator('#all-layers').uncheck();ready()
    page.locator('#play').click()
    page.wait_for_function('S.layer===6 && !S.playing',timeout=12000)
    ready();check('Decoder animation reaches layer six and stops')
    stage(7)
    for layer in range(1,7):slide('#decoder-layer',layer)
    for head in range(8):choose('#sampling-head',head)
    page.locator('#zoom').check();ready()
    check('Sampling layer/head/query/zoom controls render')
    stage(8)
    for confidence in [0,1,.6]:slide('#confidence',confidence)
    page.locator('#show-labels').check();ready()
    page.locator('#show-gt').check();ready()
    check('Output has expected 47 detections and TP/FP/FN', '47 dự đoán' in page.locator('#visual').inner_text() and page.locator('.metric b').all_inner_texts()[:3]==['37','10','90'])
    page.screenshot(path=str(OUT/'output.png'),full_page=True)
    with page.expect_download() as download:page.locator('#save-png').click()
    download.value.save_as(OUT/'download.png')
    check('Result PNG download', (OUT/'download.png').stat().st_size>10000)
    page.locator('#detail-toggle').click()
    check('Detail mode shows inspection table',page.locator('#detail-panel table').is_visible())
    page.locator('#detail-toggle').click()
    page.locator('#title').click();page.keyboard.press('ArrowRight');ready()
    check('Keyboard step navigation',page.evaluate('S.step')==9)
    with page.expect_download() as download:page.locator('#controls a').click()
    download.value.save_as(OUT/'download.json')
    check('JSON download contains passing checks',all(c['passed'] for c in json.loads((OUT/'download.json').read_text(encoding='utf-8'))['checks']))
    page.locator('#fullscreen').click()
    page.wait_for_function('document.fullscreenElement!==null')
    page.locator('#fullscreen').click()
    page.wait_for_function('document.fullscreenElement===null')
    check('Fullscreen enters and exits')
    stage(3)
    for width in [1200,760,390]:
        page.set_viewport_size({'width':width,'height':1000})
        page.wait_for_timeout(100)
        check(f'No horizontal page overflow at {width}px',page.evaluate('document.documentElement.scrollWidth<=innerWidth'))
    page.screenshot(path=str(OUT/'mobile.png'),full_page=True)
    page.set_viewport_size({'width':1600,'height':1000})
    # Find packaged paths through the same runtime constants without importing Torch.
    import requests
    http=requests.Session();http.trust_env=False
    sample=http.get('http://127.0.0.1:7862/api/config').json()['samples'][0]['id']
    image=http.get('http://127.0.0.1:7862/api/sample-image',params={'name':sample}).content
    page.locator('#upload').set_input_files({'name':'uav.jpg','mimeType':'image/jpeg','buffer':image})
    check('Changing source clears stale analysis',page.evaluate('S.data===null') and page.locator('.step-button:disabled').count()==9)
    analyze();stage(8)
    check('Image upload without labels disables matching',page.locator('#show-gt').is_disabled() and 'chưa có nhãn' in page.locator('#visual').inner_text())
    page.locator('#labels').set_input_files({'name':'invalid.txt','mimeType':'text/plain','buffer':b'10 0.5 0.5 0.1 0.1'})
    page.locator('#analyze').click()
    page.wait_for_function('!S.busy && !document.querySelector("#error").hidden')
    check('Invalid uploaded labels show a readable error',len(page.locator('#error').inner_text())>10)
    label=ROOT/'sourceDEMO/huggingface_demo/inputs/examples/labels'/Path(sample).with_suffix('.txt').name
    page.locator('#labels').set_input_files(str(label))
    analyze();stage(8)
    check('Valid labels recover after error',not page.locator('#show-gt').is_disabled() and page.locator('.metric b').all_inner_texts()[:3]==['37','10','90'])
    choose('#sample',sample)
    check('Selecting packaged sample clears uploaded image and label',page.evaluate('S.file===null && S.labelFile===null && S.data===null'))
    analyze();stage(0)
    page.screenshot(path=str(OUT/'overview.png'),full_page=True)
    check('No uncaught JavaScript errors',not errors)
    browser.close()
OUT.joinpath('ui_results.json').write_text(json.dumps({'passed':True,'checks':checks,'errors':errors},indent=2),encoding='utf-8')
