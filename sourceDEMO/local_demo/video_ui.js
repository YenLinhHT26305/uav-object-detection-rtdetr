/* Video uploads use actual inference; image examples still use saved predictions. */
(() => {
  let activeJob = null;
  const oldSourceChange = $('source').onchange;
  const oldUploadChange = $('videoUpload').onchange;
  const oldClear = $('clear').onclick;
  function ready() {
    
    if ($('source').value !== 'video') return;
    window.currentVideoResults=[];
    const file = $('videoUpload').files[0];
    $('run').disabled = !file || !!activeJob;
    $('run').textContent = mode() === 'compare' ? 'So sánh 4 phương pháp' : 'Chạy phát hiện video';
    $('status').textContent = file ? 'Sẵn sàng xử lý video' : 'Chọn video';
    $('inputStatus').textContent = window.isVideoTrackingEnabled?.()?'BoT-SORT đang bật · Số đối tượng theo ID là ước lượng. N theo khoảng lấy frame đã chọn.':'Chạy phát hiện đối tượng bằng checkpoint đã huấn luyện.';
    $('outputs').className = 'outputs';
    $('outputs').innerHTML = '<div class="empty"><div><strong>Phát hiện đối tượng trên video</strong>Tải video, chọn phương pháp rồi bấm chạy.<br>Video đầu ra không có âm thanh.<br>Chọn N &gt; 1 để xử lý ít frame hơn.'+(window.isVideoTrackingEnabled?.()?'<br>BoT-SORT đang bật · Ước lượng đối tượng theo ID.':'')+'</div></div>';
  }
  function controls(running) {
    document.querySelectorAll('#source,#conf,#labels,#stride,#videoUpload,#upload,#clear,#showLegend,[name=mode],.samples button').forEach(e => {
      e.disabled = running;
    });
    $('run').disabled = running;
  }
  $('source').onchange = () => { oldSourceChange(); ready(); };
  $('videoUpload').onchange = () => { oldUploadChange(); ready(); };
  $('clear').onclick = () => { oldClear(); ready(); };
  $('stride').onchange = () => { invalidate(); ready(); };
  document.querySelectorAll('[name=mode]').forEach(e => {
    e.onchange = () => { updateHelp(); ready(); };
  });
  $('conf').oninput = () => {
    $('confValue').textContent = Number($('conf').value).toFixed(2).replace('.', ',');
    invalidate(); ready();
  };
  $('labels').onchange = () => { invalidate(); ready(); };
  const help = document.querySelector('#videoControls p');
  help.textContent = 'N = 1: xử lý mỗi frame. N > 1: FPS đầu ra bằng FPS gốc/N. BoT-SORT gán ID; số ID chỉ là ước lượng.';
  document.querySelector('.notice').textContent = 'Ảnh mẫu dùng dự đoán đã lưu. Video tải lên chạy phát hiện thật bằng checkpoint RT-DETR-L V1. Bản local xử lý trên CPU nên video dài và SAHI có thể mất nhiều thời gian. Ảnh tự tải lên cũng chạy suy luận thật.';
  function showResults(results) {
    window.currentVideoResults=results;
    $('outputs').className = 'outputs' + (results.length > 1 ? ' compare' : '');
    $('outputs').innerHTML = '';
    results.forEach(r => {
      const panel = document.createElement('div');
      panel.className = 'result-panel';
      panel.innerHTML = `<div class="panel-title"><strong>${methodName(r.mode)} · Video kết quả</strong><span>Đã suy luận</span></div>
        <video controls playsinline preload="metadata" style="width:100%;max-height:480px;background:#172638" src="${r.video_url}"></video>
        <div class="stats"><div class="stat"><b>${r.frames_processed}</b><span>Frame đã xử lý</span></div><div class="stat"><b>${r.processing_seconds.toFixed(1)} s</b><span>Thời gian xử lý & xuất</span></div></div>
        <div class="counts"></div><div class="downloads"><a href="${r.video_url}?download=1" download>Tải video MP4</a><a href="${r.csv_url}?download=1" download>Tải CSV theo frame</a></div>
        <div class="note" style="padding:0 14px 14px">FPS video: ${r.output_fps.toFixed(2)} · N = ${r.stride} · Không âm thanh.<br>Tổng ${r.detections} lượt phát hiện qua các frame; không phải số đối tượng duy nhất.</div>`;
      const counts = panel.querySelector('.counts');
      if(r.tracking_enabled){
        const stat=document.createElement('div');stat.className='stat';stat.innerHTML='<b>'+r.unique_tracks+'</b><span>Đối tượng ước lượng</span>';
        stat.title='ID xuất hiện từ '+r.track_min_observations+' frame được xử lý · BoT-SORT';panel.querySelector('.stats').append(stat);
      }
      Object.entries(r.counts).filter(([,n]) => n).forEach(([name,n]) => {
        const span = document.createElement('span');span.className = 'chip';span.textContent = name + ': ' + n;counts.append(span);
      });
      if(window.videoStatsElement)panel.append(window.videoStatsElement(r));
      $('outputs').append(panel);
    });
    
  }
  function showVideoError(message){
    $('status').textContent='Không thể xử lý video';$('inputStatus').textContent=message;
    const box=document.createElement('div');box.className='empty';
    const text=document.createElement('div'),title=document.createElement('strong'),detail=document.createElement('p');
    title.textContent='Không thể xử lý video';detail.textContent=message;text.append(title,detail);box.append(text);
    $('outputs').replaceChildren(box);
  }
  async function runVideo() {
    
    const file = $('videoUpload').files[0];
    if (!file) {showVideoError('Hãy tải video lên trước khi chạy.');return;}
    if (activeJob) {$('status').textContent='Video đang được xử lý. Hãy đợi hoặc bấm Dừng xử lý.';return;}
    if (file.size > 200*1024*1024) {
      showVideoError('Video đang chọn có dung lượng '+(file.size/1024/1024).toFixed(1)+' MB. Giới hạn tải video là 200 MB.');return;
    }
    activeJob = 'uploading'; controls(true);
    $('outputs').className = 'outputs';
    $('outputs').innerHTML = '<div class="card"><h3 id="videoProgressText">Đang nhận video…</h3><progress id="videoProgress" max="100" value="0" style="width:100%;margin:16px 0"></progress><div class="small muted">Kết quả sẽ xuất hiện khi xử lý xong.</div><button id="cancelVideo" style="margin-top:16px" disabled>Dừng xử lý</button></div>';
    $('status').textContent = 'Đang xử lý';
    try {
      const q = new URLSearchParams({mode:mode(),conf:$('conf').value,stride:$('stride').value,labels:$('labels').checked?'1':'0'});
      q.set('tracking',window.isVideoTrackingEnabled?.()?'1':'0');
      const annotation=window.annotationStyle();
      q.set('font',annotation.font);q.set('line',annotation.line);q.set('limit',annotation.limit);q.set('legend',annotation.legend?'1':'0');
      const response = await fetch('/api/video?' + q, {method:'POST',headers:{'Content-Type':'application/octet-stream','X-DroneVision':'local'},body:file});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Không thể gửi video.');
      activeJob = data.id;
      $('cancelVideo').disabled = false;
      $('cancelVideo').onclick = async () => {
        $('cancelVideo').disabled = true;
        $('videoProgressText').textContent = 'Đang dừng sau lượt xử lý hiện tại…';
        await fetch('/api/video/cancel?id=' + activeJob,{method:'POST',headers:{'X-DroneVision':'local'}});
      };
      while (true) {
        const res = await fetch('/api/video/status?id=' + activeJob);
        const job = await res.json();
        if (!res.ok) throw new Error(job.error || 'Không đọc được trạng thái.');
        if(job.effective_stride){
          const select=$('stride'),value=String(job.effective_stride);
          if(![...select.options].some(o=>o.value===value)){
            const option=document.createElement('option');option.value=value;option.textContent='Tự động (N = '+value+')';select.append(option);
          }
          select.value=value;
          window.dispatchEvent(new Event('tracking-plan-change'));
        }
        $('videoProgressText').textContent = job.message;
        $('videoProgress').value = Number.isFinite(Number(job.progress)) ? Number(job.progress) : 0;
        if (['done','error','cancelled'].includes(job.state)) {
          if (job.results.length) showResults(job.results);
          if (job.state === 'error') throw new Error(job.message);
          $('status').textContent = job.state === 'done' ? (mode()==='compare'?'Đã có 4/4 kết quả':'Đã xuất video kết quả') : 'Đã dừng';
          const result=job.results[0];
          if(result?.width)$('inputStatus').textContent='Đã xử lý ở '+result.width+' × '+result.height+' · N = '+result.stride+' · File gốc giữ nguyên.';
          if (job.state === 'cancelled' && !job.results.length) {
            $('outputs').innerHTML = '<div class="empty"><div><strong>Đã dừng xử lý</strong>Bạn có thể đổi cấu hình và chạy lại.</div></div>';
          }
          break;
        }
        await new Promise(resolve => setTimeout(resolve,1000));
      }
    } catch (error) {
      showVideoError(error.message);
    } finally {
      activeJob = null; controls(false);
      $('run').disabled = !$('videoUpload').files[0];
      $('run').textContent = 'Chạy lại video';
    }
  }
  window.runDroneVisionVideo=runVideo;
  $('run').onclick = () => $('source').value === 'video' ? window.runDroneVisionVideo() : render();
})();
