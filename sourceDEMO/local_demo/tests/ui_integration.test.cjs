// Full frontend integration in a DOM test environment. Real HTTP/model checks
// live in api_smoke.py; layout, zoom and playback are also checked in Chrome.
const {JSDOM,VirtualConsole}=require(process.env.DV_JSDOM || 'jsdom');
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const base=process.env.DV_BASE_URL||'http://127.0.0.1:7861';
const hf=process.env.DV_HF==='1';
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const checks=[],errors=[],blobs=[],requests=[];
let imageDelay=5,videoFailure=false,cancelled=false,imageFailure=false;
const methods=['full','sahi','soep','soep_sahi'];
const fixtures=JSON.parse(fs.readFileSync(path.join(__dirname,'fixtures/uploaded_image_predictions.json'),'utf8'));
const vc=new VirtualConsole();vc.on('jsdomError',error=>{if(error.type!=='not-implemented')errors.push(error.message);});vc.on('error',error=>errors.push(String(error)));
let dom;
function videoResults(w,mode){
 const names=w.eval('config.classes');
 return (mode==='compare'?methods:[mode]).map(mode=>({mode,confidence:.6,frames_processed:5,processing_seconds:2,inference_ms_per_frame:30,tracking_enabled:true,unique_tracks:1,track_min_observations:3,output_fps:2,stride:5,counts:Object.fromEntries(names.map((n,i)=>[n,i===0?5:0])),unique_counts:Object.fromEntries(names.map((n,i)=>[n,i===0?1:0])),detections:5,video_url:'/test.mp4',csv_url:'/test.csv'}));
}
async function until(test,label){for(let i=0;i<150;i++){if(test())return;await wait(20);}throw new Error('Timed out: '+label);}
function pass(name){checks.push(name);console.log('PASS',name);}
(async()=>{
 dom=await JSDOM.fromURL(base+(hf?'/ui':''),{resources:'usable',runScripts:'dangerously',pretendToBeVisual:true,virtualConsole:vc,beforeParse(w){
  if(hf){
   const parent={postMessage(message){
    const send=data=>w.dispatchEvent(new w.MessageEvent('message',{origin:w.location.origin,source:parent,data}));
    if(message.type==='dv-upload')setTimeout(()=>send({type:'dv-upload-result',id:message.id,result:{path:'/test/uploads/'+message.file.name}}),5);
    if(message.type==='dv-infer')setTimeout(()=>{
     const p=message.payload;
     if(p.kind==='image'){
      const predictions=Object.fromEntries((p.mode==='compare'?methods:[p.mode]).map(k=>[k,structuredClone(fixtures[k])]));
      if(p.sample_name)for(const rec of Object.values(predictions))rec.ground_truth={available:true,boxes:[[1,1,20,20,0]],n_objects:1,pseudo:true};
      send({type:'dv-result',result:{id:p.id,state:'done',message:'Complete',predictions,results:[]}});
     }else send({type:'dv-result',result:{id:p.id,state:videoFailure?'error':'done',message:videoFailure?'Bad video':'Complete',progress:100,results:videoFailure?[]:videoResults(w,p.mode)}});
    },60);
   }};
   Object.defineProperty(w,'parent',{value:parent,configurable:true});
  }
  w.Response=Response;
  w.fetch=async(url,opts={})=>{
   const endpoint=new URL(url,base);requests.push(endpoint.pathname+endpoint.search);
   const json=(value,status=200)=>({ok:status<400,status,json:async()=>structuredClone(value)});
   if(endpoint.pathname==='/api/image/predict'||endpoint.pathname==='/api/challenge/predict'){
    const chosen=endpoint.searchParams.get('mode');
    const data=Object.fromEntries((chosen==='compare'?methods:[chosen]).map(k=>[k,structuredClone(fixtures[k])]));
    if(endpoint.pathname.includes('challenge'))for(const rec of Object.values(data))rec.ground_truth={available:true,boxes:[[1,1,20,20,0]],n_objects:1,pseudo:true};
    return json(data);
   }
   if(endpoint.pathname==='/api/video'){cancelled=false;return json({id:'test-video'},202);}
   if(endpoint.pathname==='/api/video/cancel'){cancelled=true;return json({cancelled:true});}
   if(endpoint.pathname==='/api/video/status'){
    await wait(30);
    const results=videoResults(w,w.eval('mode()'));
    return json({state:cancelled?'cancelled':videoFailure?'error':'done',message:videoFailure?'Bad video':'Complete',progress:100,results:cancelled||videoFailure?[]:results});
   }
   return fetch(endpoint,opts);
  };
  w.HTMLMediaElement.prototype.load=function(){};w.HTMLMediaElement.prototype.pause=function(){};
  w.HTMLElement.prototype.scrollTo=function(x,y){this.scrollLeft=x;this.scrollTop=y;};
  w.HTMLCanvasElement.prototype.getContext=()=>({drawImage(){},strokeRect(){},fillRect(){},fillText(){},measureText(text){return{width:text.length*7}}});
  w.HTMLCanvasElement.prototype.toBlob=function(callback){callback(new Blob(['PNG test'],{type:'image/png'}));};
  w.Blob=Blob;
  Object.defineProperties(w.HTMLImageElement.prototype,{naturalWidth:{get(){return 640;}},naturalHeight:{get(){return 360;}},complete:{get(){return true;}}});
  w.Image=function(){const image=w.document.createElement('img');Object.defineProperty(image,'src',{get(){return image.getAttribute('src');},set(value){image.setAttribute('src',value);setTimeout(()=>imageFailure?image.onerror?.():image.onload?.(),imageDelay);}});return image;};
  w.URL.createObjectURL=blob=>{blobs.push(blob);return 'blob:fixture-'+blobs.length;};w.URL.revokeObjectURL=()=>{};
  const matches=w.Element.prototype.matches;
  w.Element.prototype.matches=function(selector){return selector===':popover-open'?this.hasAttribute('data-open'):matches.call(this,selector);};
  w.HTMLElement.prototype.showPopover=function(){this.setAttribute('data-open','');};w.HTMLElement.prototype.hidePopover=function(){this.removeAttribute('data-open');};
 }});
 const w=dom.window,d=w.document,$=id=>d.getElementById(id),tick=()=>wait(20);
 const change=(id,value)=>{const input=$(id);input.value=value;input.dispatchEvent(new w.Event('change',{bubbles:true}));};
 function file(id,file){const input=$(id);if(!input._mockFiles){input._mockFiles=[];Object.defineProperty(input,'files',{get(){return this._mockFiles;}});Object.defineProperty(input,'value',{get(){return this._mockFiles.length?'C:/fakepath/'+this._mockFiles[0].name:'';},set(value){if(!value)this._mockFiles=[];}});}input._mockFiles=[file];input.dispatchEvent(new w.Event('change',{bubbles:true}));}
 function method(key){const input=d.querySelector('[name=mode][value='+key+']');input.checked=true;input.dispatchEvent(new w.Event('change',{bubbles:true}));}
 await until(()=>w.eval('typeof records!=="undefined" && !!records && !!img')&&$('sampleDataset'),'startup');
 assert.equal(d.querySelectorAll('[name=mode]').length,5);pass('startup, 4 methods plus comparison');
 for(const key of [...methods,'compare']){
  method(key);await $('run').onclick();await tick();
  assert.equal(d.querySelectorAll('#outputs .result-panel').length,key==='compare'?4:1);
  assert.equal(d.querySelectorAll('#outputs .result-panel:not([hidden])').length,1);
  assert.equal(d.querySelectorAll('.results-head .inline-zoom-control:not([hidden])').length,1);
  assert(!d.querySelector('.media-zoom,.pair-controls,.image-zoom'));
 }
 pass('saved image rendering, method switching, one result and one zoom control visible');
 $('labels').checked=false;$('labels').dispatchEvent(new w.Event('change'));await $('run').onclick();await tick();assert($('outputs').querySelector('canvas'));$('labels').checked=true;$('labels').dispatchEvent(new w.Event('change'));await $('run').onclick();await tick();pass('label visibility toggle and rerender');
 for(const button of d.querySelectorAll('.result-switch button')){button.click();await tick();assert.equal(d.querySelectorAll('#outputs .result-panel:not([hidden])').length,1);assert.equal(d.querySelectorAll('.results-head .inline-zoom-control:not([hidden])').length,1);}
 pass('all result tabs keep exactly one zoom control');
 const inputZoom=d.querySelector('[aria-label="Mức phóng ảnh gốc"]');inputZoom.value='2';inputZoom.dispatchEvent(new w.Event('change'));assert.equal(inputZoom.value,'2');
 assert(d.querySelector('.media-heading h2').nextElementSibling.contains(inputZoom));pass('zoom controls beside titles, independent selections');
 $('conf').value='.8';$('conf').dispatchEvent(new w.Event('input'));assert.equal($('outputs').querySelector('canvas'),null);await $('run').onclick();await tick();
 assert.equal(d.querySelectorAll('.results-head .inline-zoom-control').length,4);
 w.showComparisonStats();assert($('comparisonStats').textContent.includes('Confidence ≥ 0.80'));pass('confidence invalidation, statistics and zoom cleanup');
 const prior=blobs.length;d.querySelector('.result-panel:not([hidden]) .downloads button').click();assert.equal(blobs.length,prior+1);
 d.querySelectorAll('.result-panel:not([hidden]) .downloads button')[1].click();assert((await blobs.at(-1).text()).startsWith('class,confidence,x1,y1,x2,y2'));pass('image PNG and prediction CSV download handlers');
 change('sampleDataset','challenge');await until(()=>w.eval('!!img')&&$('samples').children.length===10,'challenge');
 method('compare');await $('run').onclick();await tick();w.showComparisonStats();assert($('comparisonStats').textContent.includes('Roboflow'));pass('Roboflow selection, all methods and provenance warning');
 file('upload',{name:'custom.jpg',size:100});await until(()=>w.eval('current === "custom.jpg" && !!img'),'upload');
 change('source','video');change('source','image');assert.equal($('run').disabled,false,'returning before first inference must allow running');pass('uploaded image survives video round trip before first inference');
 for(const key of ['soep','soep_sahi','full','sahi']){method(key);assert.equal($('run').disabled,false);await $('run').onclick();await tick();}
 pass('uploaded image first-run readiness and all 4 methods');
 file('gtUpload',{name:'custom.txt',size:100,text:async()=>'0 .5 .5 .1 .1'});await tick();
 assert(methods.every(key=>w.eval('records')[key].ground_truth.n_objects===1));
 $('imageLabelStatus').querySelector('button').click();await tick();assert(methods.every(key=>!w.eval('records')[key].ground_truth.available));
 file('gtUpload',{name:'invalid.txt',size:100,text:async()=>'invalid'});await tick();assert.equal(w.uploadedImageLabel,null);
 pass('upload labels after inference, remove across cached methods, invalid labels');
 $('clear').click();await tick();assert.equal(w.eval('img'),null);assert.equal(w.eval('records'),null);assert($('run').disabled);assert.equal(d.querySelectorAll('.results-head .inline-zoom-control').length,0);pass('clear removes image, records, labels and result zoom controls');
 // Loading images is deliberately delayed to exercise clicks during async work.
 imageDelay=80;const first=$('samples').querySelector('button');first.click();$('clear').click();await wait(110);
 assert.equal(w.eval('img'),null,'clear must beat an in-flight sample image load');pass('clear wins over delayed sample load');
 change('sampleDataset','val');method('soep');await until(()=>w.eval('!!img && !!records'),'mode change during validation load');assert.equal($('run').disabled,false);pass('method changes during sample load keep run usable');
 file('upload',{name:'old-upload.jpg',size:100});$('samples').querySelector('button').click();await wait(110);assert(w.eval('current')!=='old-upload.jpg');pass('sample selection beats an earlier uploaded-image callback');
 imageFailure=true;file('upload',{name:'broken.jpg',size:100});await wait(110);assert($('run').disabled);assert($('inputStatus').textContent.includes('Không đọc được'));imageFailure=false;pass('corrupt uploaded image fails cleanly');
 change('source','video');assert(d.querySelector('.media-heading .inline-zoom-control').hidden);assert(d.querySelector('.image-label-upload').hidden);assert($('run').disabled);
 file('videoUpload',{name:'video.mp4',size:100});method('compare');await $('run').onclick();await tick();
 assert.equal(d.querySelectorAll('#outputs .video-result').length,4);assert.equal(w.currentVideoResults.length,4);assert.equal(d.querySelectorAll('.results-head .inline-zoom-control').length,0);
 assert.equal([...d.querySelectorAll('#outputs button')].filter(b=>b.textContent==='Thống kê').length,0);assert.equal(d.querySelectorAll('.result-panel:not([hidden]) .downloads a').length,2);pass('video comparison without statistics button; MP4/CSV links and zoom hidden');
 videoFailure=true;await $('run').onclick();assert($('outputs').textContent.includes('Bad video'));assert.equal($('run').disabled,false);videoFailure=false;pass('video errors restore controls');
 const run=$('run').onclick();await until(()=>$('cancelVideo')&&!$('cancelVideo').disabled,'cancel button');$('cancelVideo').click();await run;assert.equal($('status').textContent,'Đã dừng');pass('video cancellation and retry state');
 file('videoUpload',{name:'too-big.mp4',size:201*1024*1024});const before=requests.filter(r=>r.startsWith('/api/video?')).length;await $('run').onclick();assert.equal(requests.filter(r=>r.startsWith('/api/video?')).length,before);pass('oversize video blocked before upload');
 change('source','image');assert(!d.querySelector('.media-heading .inline-zoom-control').hidden);pass('image/video round trip');
 const report=[...d.querySelectorAll('.report-navigation button')].find(b=>b.textContent==='Kết quả thực nghiệm');report.click();await until(()=>d.querySelectorAll('.report-verdict').length===3,'report');
 for(const tab of d.querySelectorAll('.report-tabs button')){tab.click();assert.equal(d.querySelectorAll('.report-view:not([hidden])').length,1);assert(d.querySelector('.report-view:not([hidden]) table'));}
 pass('overall, per-class and speed experiment tabs');
 assert.deepEqual(errors,[]);pass('no unhandled frontend errors');
 const reportPath=path.join(__dirname,hf?'../../../.tmp/hf_release_qa/ui_results.json':'../../../.tmp/local_demo_qa/ui_results.json');
 fs.mkdirSync(path.dirname(reportPath),{recursive:true});
 fs.writeFileSync(reportPath,JSON.stringify({checks,errors},null,2));
 console.log('ALL UI INTEGRATION TESTS PASSED');
})().catch(error=>{console.error(error);process.exitCode=1;}).finally(()=>dom?.window.close());
