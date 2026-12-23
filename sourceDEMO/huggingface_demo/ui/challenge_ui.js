/* Independent Roboflow Auto Label pack; manual review status is shown explicitly. */
(() => {
  const dock=document.querySelector('.samples-dock'),caption=dock.querySelector('span');
  const select=document.createElement('select');select.id='sampleDataset';
  select.innerHTML='<option value="val">Ảnh mẫu validation</option><option value="challenge">10 ảnh · Nhãn Roboflow</option>';
  caption.replaceWith(select);
  const note=document.createElement('div');note.className='challenge-note';note.hidden=true;
  note.style.cssText='font-size:12px;color:#915716;padding:5px 12px;background:#fff7e9;border-radius:8px';
  note.textContent='Roboflow Auto Label · 269 hộp nhãn · Chưa xác minh thủ công.';
  dock.after(note);
  let names=[],busy=false,ticket=0;
  const originalChoose=choose,originalRun=$('run').onclick;
  const originalUpload=$('upload').onchange;
  $('upload').onchange=async()=>{
    originalUpload();ticket++;const id=ticket;
    const file=$('upload').files[0];if(!file)return;
    note.hidden=true;
    const source=$('inputImage').getAttribute('src');
    try{const picture=await loadImage(source);if(id!==ticket||$('inputImage').getAttribute('src')!==source)return;img=picture;current=file.name;
      if($('source').value==='image')$('run').disabled=false;$('inputStatus').textContent=file.name+' · Ảnh tải lên · Có thể nhập nhãn .txt';
    }catch(error){$('inputStatus').textContent='Không đọc được ảnh tải lên.';}
  };
  function buttons(list,challenge){
    $('samples').replaceChildren();
    for(const name of list){const b=document.createElement('button');b.dataset.name=name;b.title=name;
      const image=document.createElement('img');image.src=(challenge?'/challenge-image?name=':'/image?name=')+encodeURIComponent(name);image.alt=name;
      b.append(image);b.onclick=()=>challenge?chooseChallenge(name):originalChoose(name);$('samples').append(b);
    }
  }
  async function chooseChallenge(name){
    const id=++ticket;current=name;records=null;img=null;invalidate();$('upload').value='';
    $('inputImage').src='/challenge-image?name='+encodeURIComponent(name);$('run').disabled=true;
    $('inputStatus').textContent=name+' · test-challenge · Nhãn Roboflow';
    document.querySelectorAll('.samples button').forEach(b=>b.classList.toggle('selected',b.dataset.name===name));
    try{
    const picture=await loadImage($('inputImage').src);if(id!==ticket||current!==name)return;img=picture;if($('source').value==='image')$('run').disabled=false;
    $('imageLabelStatus').querySelector('.image-label-message').textContent='Nhãn YOLO Roboflow được nạp khi bấm Xem kết quả';
    }catch(error){if(id===ticket&&current===name)$('inputStatus').textContent='Không đọc được ảnh mẫu Roboflow.';}
  }
  select.onchange=async()=>{
    const id=++ticket;note.hidden=select.value!=='challenge';records=null;img=null;current=null;$('run').disabled=true;invalidate();
    if(select.value==='challenge'){
      if(!names.length){try{const response=await fetch('/api/challenge');if(!response.ok)throw new Error();names=(await response.json()).samples;}catch(error){if(id===ticket)$('inputStatus').textContent='Không tải được bộ ảnh Roboflow. Hãy chọn lại bộ ảnh.';return;}}
      if(id!==ticket)return;
      buttons(names,true);if(names.length)await chooseChallenge(names[0]);
    }else{buttons(config.samples,false);await originalChoose(config.samples[0]);}
  };
  $('clear').addEventListener('click',()=>{ticket++;note.hidden=true;});
  $('run').onclick=async()=>{
    const file=$('upload').files[0],custom=!!file&&$('inputImage').getAttribute('src')?.startsWith('blob:');
    if($('source').value!=='image'||(!custom&&select.value!=='challenge')||!current)return originalRun();
    if(busy)return;busy=true;const name=current,id=ticket,chosen=mode();
    const controls=[select,...document.querySelectorAll('#source,#upload,#clear,[name=mode],.samples button')];
    controls.forEach(n=>n.disabled=true);$('run').disabled=true;$('status').textContent='Đang tải ảnh và chờ GPU…';
    try{
      const response=await fetch(custom?'/api/image/predict?mode='+chosen:'/api/challenge/predict?image='+encodeURIComponent(name)+'&mode='+chosen,{method:'POST',headers:{'X-DroneVision':'local'},...(custom?{body:file}:{})});
      const data=await response.json();if(!response.ok)throw new Error(data.error);
      if(custom)window.applyUploadedImageLabels(data);
      if(id!==ticket)return;records={...(records||{}),...data};render();
      if(!custom)$('imageLabelStatus').querySelector('.image-label-message').textContent='Đã nạp nhãn Roboflow · '+Object.values(data)[0].ground_truth.n_objects+' hộp';
    }catch(error){$('status').textContent='Không thể xử lý';$('inputStatus').textContent=error.message;}
    finally{busy=false;controls.forEach(n=>n.disabled=false);$('run').disabled=!img;}
  };
  document.addEventListener('change',e=>{if(e.target.name==='mode'&&$('source').value==='image')$('run').disabled=busy||!img;});
  const showStats=window.showComparisonStats;
  window.showComparisonStats=()=>{
    showStats();
    if(select.value==='challenge'&&$('source').value==='image'&&!$('inputImage').getAttribute('src')?.startsWith('blob:')){
      const warning=document.createElement('p');warning.className='challenge-warning';warning.style.cssText=note.style.cssText;
      warning.textContent='Đối chiếu với nhãn Roboflow Auto Label độc lập với 4 phương pháp của đề tài. Bộ nhãn chưa được xác minh thủ công.';
      const popup=$('comparisonStats');popup.querySelector('.challenge-warning')?.remove();popup.querySelector('.popup-heading')?.after(warning);
      popup.querySelectorAll('h3').forEach(h=>{if(h.textContent.includes('độ chính xác'))h.textContent='Kết quả đối chiếu với nhãn Roboflow trên ảnh';});
      const remarks=popup.querySelector('.stats-remarks');
      remarks?.querySelectorAll('li').forEach(li=>{if(li.textContent.includes('cao nhất trên ảnh này'))li.remove();});
    }
  };
  if(new URLSearchParams(location.search).get('demo')==='challenge'){
    const timer=setInterval(()=>{if(typeof config!=='undefined'&&config&&img){clearInterval(timer);select.value='challenge';select.onchange();}},100);
  }
})();
