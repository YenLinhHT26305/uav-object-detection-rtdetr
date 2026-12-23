const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
const read=name=>fs.readFileSync(path.join(__dirname,'..',name),'utf8');

// Exercise file events and cached inference records without a browser or model.
class Element {
  constructor(tag='div'){this.tag=tag;this.children=[];this.files=[];this.value='';this.classList={toggle(){},add(){},remove(){}};}
  append(...nodes){this.children.push(...nodes);}
  closest(){return this.parent||this;}
  querySelector(){return this.child||null;}
  addEventListener(){}
  matches(){return false;}
  getAttribute(name){return this[name]||null;}
  setAttribute(name,value){this[name]=value;}
  before(node){this.inserted??=[];this.inserted.push(node);}
}
async function labels(){
  const ids=new Map();const $=id=>{if(!ids.has(id))ids.set(id,new Element());return ids.get(id);};
  $('source').value='image';$('upload').files=[{name:'image.jpg'}];$('inputImage').src='blob:custom';
  const heading=new Element(),card=new Element(),meta=new Element();card.child=meta;
  $('upload').parent=heading;$('inputImage').parent=card;
  const response={full:{width:100,height:200},soep:{width:100,height:200}};
  let renders=0;
  const context={$,records:response,window:{},document:{createElement:tag=>new Element(tag)},MutationObserver:class{observe(){}},render(){renders++;}};
  vm.runInNewContext(read('image_label_ui.js'),context);
  const status=meta.children[0],remove=status.children[1];
  async function load(text){$('gtUpload').files=[{name:'labels.txt',size:100,text:async()=>text}];await $('gtUpload').onchange();}
  await load('3 0.5 0.5 0.2 0.4');
  assert.equal(response.full.ground_truth.n_objects,1);
  assert.equal(JSON.stringify(response.soep.ground_truth.boxes),JSON.stringify([[40,60,60,140,3]]));
  assert.equal(renders,0,'adding labels before results does not render');
  $('outputs').child=new Element('canvas');
  await load('0 0.5 0.5 0.1 0.1\n0 0.5 0.5 0.1 0.1');
  assert.equal(response.full.ground_truth.n_objects,1,'duplicate rows are deduplicated');
  assert.equal(response.full.ground_truth.boxes[0][4],0,'replacement labels reach cached results');
  remove.onclick();
  assert.equal(response.full.ground_truth.available,false);
  assert.equal(response.soep.ground_truth.available,false,'removal clears every method');
  await load('invalid label');
  assert.equal(response.full.ground_truth.available,false,'invalid labels never retain old truth');
  await load('');
  assert.equal(response.full.ground_truth.available,true,'empty valid file represents no objects');
  assert.equal(response.full.ground_truth.n_objects,0);
  let finish;
  $('gtUpload').files=[{size:100,name:'slow.txt',text:()=>new Promise(resolve=>finish=resolve)}];
  const pending=$('gtUpload').onchange();remove.onclick();finish('3 0.5 0.5 0.2 0.2');await pending;
  assert.equal(context.window.uploadedImageLabel,null,'removal wins over an in-flight file read');
  const late={soep:{width:100,height:200,ground_truth:{available:true}}};
  context.window.applyUploadedImageLabels(late);
  assert.equal(late.soep.ground_truth.available,false,'late inference respects latest removed labels');
  $('inputImage').src='/image?name=validation.jpg';response.full.ground_truth={available:true,n_objects:127};
  remove.onclick();assert.equal(response.full.ground_truth.n_objects,127,'upload reset preserves sample truth');
  assert.ok(renders>=3,'changing/removing labels refreshes already visible results');
}
function soep(){
  const anchor=new Element(),nodes={source:{value:'image'},run:{disabled:true}};
  let videoChanges=0;nodes.source.onchange=()=>videoChanges++;
  const context={$:id=>nodes[id],img:{},records:null,methodName:key=>key,updateHelp(){},document:{createElement:tag=>new Element(tag),createTextNode:text=>text,querySelector:()=>anchor}};
  vm.runInNewContext(read('soep_ui.js'),context);
  for(const label of anchor.inserted){
    const radio=label.children[0];nodes.run.disabled=true;radio.onchange();
    assert.equal(nodes.run.disabled,false,'SOEP permits the first run without cached predictions');
    context.img=null;radio.onchange();assert.equal(nodes.run.disabled,true,'no image stays disabled');
    context.img={};nodes.source.value='video';radio.onchange();nodes.source.value='image';
  }
  assert.equal(videoChanges,2,'video readiness keeps its existing path');
}
(async()=>{await labels();soep();console.log('PASS: label replacement/removal/invalid/empty/race/sample preservation; SOEP first-run and video readiness');})().catch(error=>{console.error(error);process.exitCode=1;});
