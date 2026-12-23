/* Saved test-dev accuracy; speed is a separate validation benchmark. */
(() => {
  const node=(tag,text,cls)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;};
  const percent=v=>(v*100).toFixed(2).replace('.',',')+'%';
  const number=v=>v.toLocaleString('vi-VN',{maximumFractionDigits:2});
  const methodsOrder=['full','sahi','soep','soep_sahi'];
  let data,active='overall';
  const screen=node('section',undefined,'report-screen');screen.id='experimentReport';screen.hidden=true;
  const title=node('div',undefined,'report-title');
  const titleText=node('div');titleText.append(node('h2','Kết quả thực nghiệm'));
  title.append(titleText);screen.append(title);
  const conclusion=node('div',undefined,'report-conclusion');screen.append(conclusion);
  const tabs=node('nav',undefined,'report-tabs');tabs.setAttribute('aria-label','Nhóm kết quả');
  const views={};
  for(const [id,label] of [['overall','Độ chính xác tổng thể'],['classes','Kết quả từng lớp'],['speed','Độ trễ và tốc độ']]){
    const button=node('button',label);button.type='button';button.onclick=()=>{active=id;updateTabs();};button.dataset.view=id;tabs.append(button);
    const view=node('div',undefined,'report-view');view.hidden=id!==active;views[id]=view;
  }
  screen.append(tabs,...Object.values(views));document.querySelector('main').append(screen);
  const nav=node('nav',undefined,'report-navigation');nav.setAttribute('aria-label','Màn hình ứng dụng');
  const demoButton=node('button','Phát hiện đối tượng','active'),reportButton=node('button','Kết quả thực nghiệm');nav.append(demoButton,reportButton);
  document.querySelector('header > .wrap').append(nav);
  function showReport(show){
    $('detect').hidden=show;screen.hidden=!show;
    demoButton.classList.toggle('active',!show);reportButton.classList.toggle('active',show);
    document.querySelector('main').classList.toggle('show-experiment-report',show);
    if(show&&!data)load();
    if(!show)window.dispatchEvent(new Event('resize'));
  }
  demoButton.onclick=()=>showReport(false);reportButton.onclick=()=>showReport(true);
  function updateTabs(){for(const [id,view] of Object.entries(views))view.hidden=id!==active;for(const b of tabs.children){b.classList.toggle('active',b.dataset.view===active);b.setAttribute('aria-pressed',String(b.dataset.view===active));}}
  function makeTable(headers,rows){
    const wrap=node('div',undefined,'report-table-wrap'),table=node('table');
    const head=table.createTHead().insertRow();headers.forEach(h=>head.append(node('th',h)));
    const body=table.createTBody();rows.forEach(row=>{const tr=body.insertRow();row.forEach(value=>{const td=tr.insertCell();if(typeof value==='object'){td.textContent=value.text;td.classList.toggle('report-best',!!value.best);}else td.textContent=value;});});wrap.append(table);return wrap;
  }
  function note(text){return node('p',text,'report-note');}
  function sectionTitle(title,subtitle){const box=node('div',undefined,'report-section-heading');box.append(node('h3',title),note(subtitle));return box;}
  function bars(values,format,accuracy=false){
    const chart=node('div',undefined,'report-bars'),largest=Math.max(...values.map(v=>v.value));
    const max=accuracy?Math.max(.30,Math.ceil(largest/.05)*.05):Math.ceil(largest/200)*200;
    const caption=node('div',accuracy?'mAP50–95 (%) · Giá trị cao hơn tốt hơn':'Độ trễ (ms/ảnh) · Giá trị thấp hơn tốt hơn','report-bar-caption');chart.append(caption);
    const axis=node('div',undefined,'report-bar-axis');
    for(let i=0;i<=6;i++){const tick=node('span',accuracy?Math.round(max*i/6*100)+'%':Math.round(max*i/6).toLocaleString('vi-VN'));tick.style.left=i/6*100+'%';axis.append(tick);}
    const axisRow=node('div',undefined,'report-bar-row');axisRow.append(node('span'),axis,node('span'));chart.append(axisRow);
    values.forEach((entry,i)=>{const row=node('div',undefined,'report-bar-row');const track=node('div',undefined,'report-bar-track'),fill=node('div',undefined,'report-bar-fill');fill.style.width=(max?entry.value/max*100:0)+'%';fill.style.background=['#3b68c4','#168578','#8461c5','#d18a2c'][i];track.append(fill);row.append(node('span',entry.name),track,node('strong',format(entry.value)));chart.append(row);});return chart;
  }
  function render(){
    const models=data.methods.sort((a,b)=>methodsOrder.indexOf(a.key)-methodsOrder.indexOf(b.key));
    const base=models[0],baseSahi=models[1],best=models.reduce((a,b)=>a.metrics.mAP50_95>b.metrics.mAP50_95?a:b),fast=models.reduce((a,b)=>a.speed.latency_ms<b.speed.latency_ms?a:b);
    const diff=(best.metrics.mAP50_95-baseSahi.metrics.mAP50_95)*100;
    const conclusionHead=node('div',undefined,'report-conclusion-heading');
    conclusionHead.append(node('h3','Kết luận tổng thể'),node('span','Độ chính xác: test-dev · Tốc độ: validation','report-conclusion-scope'));
    const cards=node('div',undefined,'report-verdicts');
    function verdict(kind,label,name,value,unit,description){
      const card=node('article',undefined,'report-verdict '+kind);
      card.append(node('span',label,'report-verdict-label'),node('h4',name));
      const result=node('div',undefined,'report-verdict-result');result.append(node('strong',value),node('span',unit));
      card.append(result,node('p',description));cards.append(card);
    }
    verdict('accuracy','01 · Chính xác nhất',best.name,percent(best.metrics.mAP50_95),'mAP50–95',
      'Cao nhất trong 4 phương pháp; độ trễ '+number(best.speed.latency_ms)+' ms/ảnh.');
    verdict('fastest','02 · Nhanh nhất',fast.name,number(fast.speed.latency_ms),'ms/ảnh',
      number(fast.speed.fps)+' FPS · mAP50–95 '+percent(fast.metrics.mAP50_95)+'.');
    verdict('tradeoff','03 · Lựa chọn cân nhắc',baseSahi.name,percent(baseSahi.metrics.mAP50_95),'mAP50–95',
      'Thấp hơn phương pháp đứng đầu '+number(diff)+' điểm %, nhưng độ trễ thấp hơn '+number((1-baseSahi.speed.latency_ms/best.speed.latency_ms)*100)+'%.');
    conclusion.replaceChildren(conclusionHead,cards);
    const overall=views.overall;overall.replaceChildren(sectionTitle('Độ chính xác trên toàn bộ test-dev','1.610 ảnh · 75.102 đối tượng · Cùng 10 lớp · Đầu vào mạng 640 × 640 · mAP50–95 là tiêu chí xếp hạng chính'));
    const keys=['precision','recall','mAP50','mAP50_95'];
    const maxima=Object.fromEntries(keys.map(k=>[k,Math.max(...models.map(m=>m.metrics[k]))]));
    overall.append(makeTable(['Phương pháp','Precision','Recall','mAP50','mAP50–95','Δ mAP50–95 so với Baseline'],models.map(m=>[m.name,...keys.map(k=>({text:percent(m.metrics[k]),best:m.metrics[k]===maxima[k]})),m===base?'Mốc so sánh':'+'+number((m.metrics.mAP50_95-base.metrics.mAP50_95)*100)+' điểm %'])));
    overall.append(bars(models.map(m=>({name:m.name,value:m.metrics.mAP50_95})),percent,true));
    const classView=views.classes;classView.replaceChildren(sectionTitle('Độ chính xác theo từng lớp trên test-dev','AP đánh giá từng lớp; mAP là giá trị trung bình theo lớp. Ô xanh đánh dấu phương pháp có AP cao nhất ở lớp tương ứng.'));
    const control=node('label',undefined,'report-metric-control');control.append(node('span','Chỉ số: '));const select=node('select');
    for(const [value,label] of [['ap50_95','AP50–95'],['ap50','AP50']]){const o=node('option',label);o.value=value;select.append(o);}control.append(select);
    const classContent=node('div');classView.append(control,classContent);
    function renderClasses(){
      const key=select.value,wins=Object.fromEntries(models.map(m=>[m.key,0]));
      const rows=data.classes.map(name=>{const scores=models.map(m=>m.per_class.find(c=>c.name===name)[key]),top=Math.max(...scores);return [name,...scores.map((score,i)=>{if(score===top)wins[models[i].key]++;return {text:percent(score),best:score===top};})];});
      classContent.replaceChildren(makeTable(['Lớp',...models.map(m=>m.name)],rows),note('Số lớp đạt '+(key==='ap50'?'AP50':'AP50–95')+' cao nhất: '+models.map(m=>m.name+': '+wins[m.key]+'/10').join(' · ')));
    }
    select.onchange=renderClasses;renderClasses();
    const speed=views.speed;speed.replaceChildren(sectionTitle('Độ trễ và tốc độ suy luận','Nguồn đo: 200 ảnh validation · 50 lượt khởi động · Batch 1 · FP32 · Tesla T4. Chưa có phép đo độ trễ riêng trên test-dev.'));
    speed.append(makeTable(['Phương pháp','Trung bình (ms/ảnh)','Trung vị (ms/ảnh)','P95 (ms/ảnh)','FPS','Chậm hơn Baseline'],models.map(m=>[m.name,{text:number(m.speed.latency_ms),best:m===fast},number(m.speed.p50_ms),number(m.speed.p95_ms),{text:number(m.speed.fps),best:m===fast},number(m.speed.latency_ms/base.speed.latency_ms)+' lần'])));
    speed.append(bars(models.map(m=>({name:m.name,value:m.speed.latency_ms})),v=>number(v)+' ms'));
    speed.append(note('Độ trễ càng thấp càng tốt; FPS càng cao càng tốt. Phép đo bao gồm chia vùng, suy luận và gộp dự đoán; không bao gồm đọc ảnh, vẽ hộp và tính độ chính xác. Hai nhánh SAHI dùng cấu hình chồng lấn khác nhau: Baseline 15%, SOEP A1 20%.'));
  }
  async function load(){
    conclusion.textContent='Đang tải kết quả thực nghiệm…';reportButton.disabled=true;
    try{const response=await fetch('/api/experiment-summary');if(!response.ok)throw new Error('Không đọc được kết quả');data=await response.json();render();}
    catch(error){conclusion.replaceChildren(node('strong','Chưa tải được kết quả'),note(error.message));const retry=node('button','Thử lại');retry.onclick=load;conclusion.append(retry);}
    finally{reportButton.disabled=false;}
  }
  updateTabs();
})();
