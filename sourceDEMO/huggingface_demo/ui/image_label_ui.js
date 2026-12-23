/* Keep optional image labels next to the image upload, outside Settings. */
(() => {
  const imageInput=$('upload'),image=$('inputImage');
  const heading=imageInput.closest('.media-heading');
  const actions=document.createElement('div');actions.className='input-upload-actions';
  heading.append(actions);
  actions.append(imageInput.closest('label'),$('videoUpload').closest('label'));
  const label=document.createElement('label');label.className='upload image-label-upload';
  label.title='Nhãn YOLO của ảnh tải lên: class x_center y_center width height';
  label.innerHTML='＋ Nhập nhãn .txt<input id="gtUpload" type="file" accept=".txt,text/plain" hidden disabled>';
  actions.append(label);
  const status=document.createElement('div');status.id='imageLabelStatus';status.className='image-label-status';
  status.setAttribute('aria-live','polite');
  const text=document.createElement('span');text.className='image-label-message';
  const remove=document.createElement('button');remove.type='button';remove.textContent='Bỏ nhãn';remove.hidden=true;
  status.append(text,remove);
  const meta=image.closest('.card').querySelector('.input-meta');meta.append(status);
  let version=0;
  window.uploadedImageLabel=null;
  // Labels are independent of inference: update every cached method together.
  window.applyUploadedImageLabels=(data)=>{
    const rows=window.uploadedImageLabel?.rows;
    for(const rec of Object.values(data||{}))rec.ground_truth=rows?{
      available:true,boxes:rows.map(([c,x,y,w,h])=>[(x-w/2)*rec.width,(y-h/2)*rec.height,(x+w/2)*rec.width,(y+h/2)*rec.height,c]),n_objects:rows.length
    }:{available:false};
  };
  function refreshEvaluation(){
    if(!image.getAttribute('src')?.startsWith('blob:'))return;
    window.applyUploadedImageLabels(records);
    if($('outputs').querySelector('canvas'))render();
    if($('comparisonStats')?.matches(':popover-open'))window.showComparisonStats();
  }
  function sync(){
    const video=$('source').value==='video',custom=!!imageInput.files[0]&&image.getAttribute('src')?.startsWith('blob:');
    label.hidden=video;status.hidden=video;meta.classList.toggle('has-label-status',!video);
    $('gtUpload').disabled=!custom;label.classList.toggle('disabled',!custom);
    if(window.uploadedImageLabel){
      text.textContent=window.uploadedImageLabel.name+' · '+window.uploadedImageLabel.rows.length+' đối tượng';
      status.classList.add('has-file');remove.hidden=false;
    }else{
      text.textContent=custom?'Nhãn YOLO .txt · Không bắt buộc':image.getAttribute('src')?.startsWith('/image?')?'Ảnh mẫu · Đã có nhãn chuẩn':'Tải ảnh lên để thêm nhãn YOLO · Không bắt buộc';
      status.classList.remove('has-file');remove.hidden=true;
    }
  }
  function reset(){version++;window.uploadedImageLabel=null;$('gtUpload').value='';sync();refreshEvaluation();}
  remove.onclick=reset;
  $('gtUpload').onchange=async()=>{
    const file=$('gtUpload').files[0];if(!file)return;
    const ticket=++version;
    window.uploadedImageLabel=null;
    refreshEvaluation();
    try{
      if(file.size>2*1024*1024)throw new Error('File nhãn tối đa 2 MB.');
      const content=await file.text();if(ticket!==version)return;
      const rows=[],seen=new Set();
      for(const [i,line] of content.replace(/^\uFEFF/,'').split(/\r?\n/).entries()){
        if(!line.trim())continue;
        const row=line.trim().split(/\s+/).map(Number),[cls,x,y,w,h]=row;
        if(row.length!==5||!row.every(Number.isFinite)||!Number.isInteger(cls)||cls<0||cls>9||x<0||x>1||y<0||y>1||w<=0||w>1||h<=0||h>1)
          throw new Error('Dòng '+(i+1)+' không đúng nhãn YOLO 10 lớp.');
        const key=row.join(',');if(!seen.has(key)){seen.add(key);rows.push(row);}
      }
      window.uploadedImageLabel={name:file.name,rows};sync();refreshEvaluation();
    }catch(error){
      if(ticket!==version)return;
      $('gtUpload').value='';sync();text.textContent=error.message;
    }
  };
  new MutationObserver(reset).observe(image,{attributes:true,attributeFilter:['src']});
  $('source').addEventListener('change',sync);
  $('clear').addEventListener('click',reset);
  sync();
})();
