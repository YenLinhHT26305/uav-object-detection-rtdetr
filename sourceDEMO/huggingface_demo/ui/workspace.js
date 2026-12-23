/* Arrange existing controls without changing inference, confidence or annotation size. */
(() => {
  const detect=$('detect'),oldGrid=detect.querySelector('.grid'),aside=oldGrid.querySelector('aside'),outputCard=$('outputs').closest('.card');
  const toolbar=document.createElement('div');toolbar.className='workspace-tools';
  detect.prepend(toolbar);
  const sourceGroup=document.createElement('div');sourceGroup.className='tool-group';sourceGroup.innerHTML='<span>Dữ liệu</span>';toolbar.append(sourceGroup);sourceGroup.append($('source'));$('source').style.cssText='';
  const modes=aside.querySelector('.modes');toolbar.append(modes);
  const confidence=document.createElement('div');confidence.className='confidence-control';confidence.innerHTML='<label for="conf">Confidence</label>';confidence.append($('confValue'),$('conf'));toolbar.append(confidence);
  const actions=aside.querySelector('.actions');toolbar.append(actions);
  const settings=document.createElement('div');settings.className='workspace-popup';settings.id='workspaceSettings';settings.setAttribute('popover','auto');
  document.body.append(settings);
  settings.classList.add('settings-dialog');
  settings.innerHTML='<div class="popup-heading settings-heading"><div><strong>Tùy chọn</strong><span>Hiển thị kết quả và cách xử lý dữ liệu</span></div><button popovertarget="workspaceSettings" popovertargetaction="hide" aria-label="Đóng tùy chọn">Đóng</button></div><section class="settings-section"><h3>Hiển thị</h3><div class="popup-controls"></div></section><section class="settings-section settings-method-section"><div class="settings-section-title"><h3>Phương pháp đang chọn</h3><span id="settingsMethod" class="settings-method-badge"></span></div><div id="settingsConfigRows" class="settings-config-grid"></div></section>';
  const settingsControls=settings.querySelector('.popup-controls');
  function settingToggle(id,title,description){const input=$(id),label=input.closest('label'),text=document.createElement('span');text.innerHTML='<b>'+title+'</b><small>'+description+'</small>';label.className='settings-toggle';label.replaceChildren(text,input);settingsControls.append(label);}
  settingToggle('labels','Tên lớp và độ tin cậy','Hiện tên lớp và điểm confidence cạnh hộp dự đoán.');
  settings.querySelector('.settings-method-section').append($('modeHelp'));
  const strideLabel=aside.querySelector('label[for="stride"]'),strideGroup=document.createElement('section');strideGroup.className='settings-section settings-video';strideGroup.innerHTML='<h3>Xử lý video</h3><div class="settings-stride-row"></div><p>Video tối đa 200 MB. Frame trên Full HD được thu nhỏ khi xử lý; N có thể tự tăng theo ngân sách GPU. File gốc giữ nguyên.</p>';settings.querySelector('.settings-method-section').before(strideGroup);strideGroup.querySelector('.settings-stride-row').append(strideLabel,$('stride'));strideLabel.textContent='Khoảng lấy frame';$('stride').style.cssText='';
  function updateSettingsMethod(){const m=mode(),pending=false;$('settingsMethod').textContent=m==='compare'?'So sánh 4 phương pháp':methodName(m);$('settingsMethod').classList.toggle('pending',pending);const rows=pending?[['Mô hình','Chờ checkpoint'],['Suy luận','Chưa tích hợp']]:[['Đầu vào mạng','640 × 640 px'],['Lớp đối tượng','10 lớp VisDrone'],['Số hộp tối đa','300 / ảnh'],['Cách suy luận',m==='sahi'||m==='soep_sahi'||m==='compare'?'Vùng cắt + toàn ảnh':'Toàn ảnh']];if(m==='soep'||m==='soep_sahi'||m==='compare')rows.push(['Checkpoint SOEP','A1 · không SPDConv/NWD']);if(m==='sahi'||m==='soep_sahi'||m==='compare')rows.push(['Vùng cắt / chồng lấn',m==='compare'?'512 × 512 px · Baseline: 15% · SOEP A1: 20%':m==='soep_sahi'?'512 × 512 px / 20%':'512 × 512 px / 15%'],['Gộp theo lớp','NMS · IoU 0,4']);$('settingsConfigRows').innerHTML=rows.map(([name,value])=>'<div><span>'+name+'</span><strong>'+value+'</strong></div>').join('');}
  document.addEventListener('change',e=>{if(e.target.name==='mode')updateSettingsMethod();});updateSettingsMethod();
  const settingsButton=document.createElement('button');settingsButton.className='settings-button';settingsButton.textContent='⚙ Tùy chọn';settingsButton.setAttribute('popovertarget',settings.id);toolbar.append(settingsButton);
  const panes=document.createElement('div');panes.className='workspace-panes';
  const inputCard=document.createElement('div');inputCard.className='card';const heading=document.createElement('div');heading.className='media-heading';heading.innerHTML='<h2>Input · Ảnh gốc</h2>';
  const uploadImage=$('upload').closest('label'),uploadVideo=$('videoUpload').closest('label');heading.append(uploadImage,uploadVideo);inputCard.append(heading);
  const media=document.createElement('div');media.className='input-media';
  const imageControls=$('imageControls'),videoControls=$('videoControls'),inputImage=$('inputImage'),inputVideo=$('inputVideo'),videoInfo=$('videoInfo');
  const sampleDock=document.createElement('div');sampleDock.className='samples-dock';sampleDock.innerHTML='<span>Ảnh mẫu validation</span>';sampleDock.append($('samples'));
  imageControls.replaceChildren(inputImage);videoControls.replaceChildren(inputVideo);media.append(imageControls,videoControls);inputCard.append(media);
  const inputTitle=document.createElement('div');inputTitle.className='media-title-controls';heading.prepend(inputTitle);inputTitle.append(heading.querySelector('h2'));
  const inputZoom=window.attachInlineImageZoom(imageControls,inputImage,'Mức phóng ảnh gốc',inputTitle);
  const inputMeta=document.createElement('div');inputMeta.className='input-meta';inputMeta.append(videoInfo);inputCard.append(inputMeta);
  const arrow=document.createElement('div');arrow.className='transfer-arrow';arrow.setAttribute('aria-label','Đầu vào chuyển qua kết quả');arrow.innerHTML='<span><svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M4 12h16m-6-6 6 6-6 6"/></svg></span>';
  outputCard.querySelector('.results-head h2').textContent='Output · Kết quả';
  const outputTitle=outputCard.querySelector('.results-head h2').parentElement;outputTitle.classList.add('media-title-controls');
  const key=document.createElement('div');key.className='legend-dock';key.innerHTML='<strong>Chú thích màu</strong>';key.append($('colorLegend'));
  const status=document.createElement('div');status.className='workspace-status';status.append($('inputStatus'));
  panes.append(inputCard,arrow,outputCard);detect.replaceChildren(toolbar,panes,sampleDock,key,status);
  // Long notes stay available in a popup, not below the output frame.
  outputCard.querySelectorAll(':scope > .note').forEach(n=>n.remove());
  const syncSource=()=>{const video=$('source').value==='video';inputZoom.hidden=video;uploadImage.hidden=video;uploadVideo.hidden=!video;sampleDock.hidden=video;strideGroup.hidden=!video;heading.querySelector('h2').textContent=video?'Input · Video gốc':'Input · Ảnh gốc';};$('source').addEventListener('change',syncSource);syncSource();
  const notice=document.querySelector('.notice');notice.title=notice.textContent;
  const switcher=document.createElement('div');switcher.className='result-switch';switcher.hidden=true;outputCard.querySelector('.results-head').insertBefore(switcher,$('status'));
  let selectedOutput=0;
  function compactResults(){
    const panels=[...$('outputs').querySelectorAll(':scope > .result-panel')];
    panes.classList.toggle('multiple-outputs',panels.length>1);
    panels.forEach(panel=>{
      if(panel.dataset.compact)return;panel.dataset.compact='1';
      if(panel.dataset.pending==='true')return;
      const video=panel.querySelector(':scope > video');
      if(video){panel.classList.add('video-result');const stage=document.createElement('div');stage.className='result-video-media';video.before(stage);stage.append(video);}

      const footer=document.createElement('div');footer.className='compact-result-footer';
      const stats=panel.querySelector('.stats'),downloads=panel.querySelector('.downloads');if(stats)footer.append(stats);if(downloads)footer.append(downloads);
      stats?.querySelectorAll('.stat').forEach(stat=>{
        const caption=stat.querySelector('span');if(!caption)return;
        stat.title=caption.textContent;
        if(caption.textContent.includes('Hộp sau lọc'))caption.textContent='Dự đoán';
        else if(caption.textContent.includes('Lượt gọi'))caption.textContent='Lượt suy luận';
        else if(caption.textContent.includes('Thời gian'))caption.textContent='Thời gian';
        else if(caption.textContent.includes('Frame'))caption.textContent='Frame đã xử lý';
        stat.prepend(caption);
      });
      for(const node of [...panel.children])if(node.classList.contains('evaluation')||node.classList.contains('counts')||node.classList.contains('note'))node.remove();
      if(!video){const info=document.createElement('button');info.textContent='Thống kê';info.onclick=()=>window.showComparisonStats();footer.append(info);}panel.append(footer);
      const canvas=panel.querySelector('canvas');
      if(canvas){const stage=document.createElement('div');stage.className='result-image-media';canvas.before(stage);panel.zoomControl=window.attachInlineImageZoom(stage,canvas,'Mức phóng ảnh kết quả',outputTitle);}
    });
    const signature=panels.map(p=>p.querySelector('.panel-title strong')?.textContent||'').join('|');
    if(switcher.dataset.signature!==signature){switcher.dataset.signature=signature;selectedOutput=0;switcher.replaceChildren();panels.forEach((panel,i)=>{const b=document.createElement('button'),title=panel.querySelector('.panel-title strong')?.textContent||'';b.textContent=title.includes('SOEP')&&title.includes('SAHI')?methodName('soep_sahi'):title.includes('SOEP')?methodName('soep'):title.includes('SAHI')?methodName('sahi'):methodName('full');b.onclick=()=>{selectedOutput=i;displayPanels(panels)};switcher.append(b);});}
    displayPanels(panels);
    outputTitle.querySelectorAll('.inline-zoom-control').forEach(control=>{if(!panels.some(panel=>panel.zoomControl===control))control.remove();});
  }
  function displayPanels(panels){
    switcher.hidden=panels.length<2;
    panels.forEach((p,i)=>{p.hidden=panels.length>1&&i!==selectedOutput;if(p.zoomControl)p.zoomControl.hidden=p.hidden;});
    [...switcher.children].forEach((b,i)=>b.classList.toggle('selected',i===selectedOutput));
    window.dispatchEvent(new Event('resize'));
  }
  new MutationObserver(compactResults).observe($('outputs'),{childList:true,subtree:true});
  compactResults();
  // Match the actual rendered media height, including after video metadata arrives.
  function equalizeMedia(){
    const headerHeight=outputCard.querySelector('.results-head').getBoundingClientRect().height;
    if(headerHeight>0&&heading.style.minHeight!==headerHeight+'px')heading.style.minHeight=headerHeight+'px';
    const outputMedia=$('outputs').querySelector('.result-panel:not([hidden]) > .result-video-media,.result-panel:not([hidden]) > .result-image-media');
    panes.classList.toggle('has-result',!!outputMedia);
    panes.classList.toggle('has-video-result',!!outputMedia?.classList.contains('result-video-media'));
    if(!outputMedia){media.style.height='';media.style.flex='';return;}
    const rect=outputMedia.getBoundingClientRect();
    if(rect.height>0){const desired=rect.height+'px';if(media.style.height!==desired){media.style.flex='0 0 '+desired;media.style.height=desired;}}
  }
  const scheduleEqualize=()=>requestAnimationFrame(equalizeMedia);
  if(window.ResizeObserver){const observer=new ResizeObserver(scheduleEqualize);observer.observe(outputCard);observer.observe($('outputs'));}
  $('outputs').addEventListener('loadedmetadata',scheduleEqualize,true);
  new MutationObserver(scheduleEqualize).observe($('outputs'),{childList:true,subtree:true,attributes:true,attributeFilter:['hidden']});
  window.addEventListener('resize',scheduleEqualize);
  // This demo exposes only the inference workspace.
  document.querySelector('.tabs')?.remove();
  $('experiments').hidden=true;
  $('about').hidden=true;
  $('detect').classList.add('active');
})();
