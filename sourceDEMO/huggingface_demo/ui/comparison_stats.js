/* Compare the same image at the current confidence; never infer dataset mAP. */
(() => {
  const allMethods=['full','sahi','soep','soep_sahi'];
  const selectedMethods=()=>mode()==='compare'?allMethods:[mode()];
  const pct=v=>v===null?'Không tính được':(v*100).toFixed(1).replace('.',',')+'%';
  const delta=v=>v===null?'Không tính được':(v>0?'+':'')+v.toFixed(1).replace('.',',')+' điểm %';
  const popup=document.createElement('div');
  popup.id='comparisonStats';popup.className='workspace-popup result-info comparison-stats';
  popup.setAttribute('popover','auto');document.body.append(popup);

  function heading(text,tag='h3'){
    const node=document.createElement(tag);node.textContent=text;return node;
  }
  function table(headers,rows){
    const wrapper=document.createElement('div');wrapper.className='comparison-table-wrap';
    const element=document.createElement('table');element.className='comparison-table';
    const head=element.createTHead().insertRow();
    headers.forEach(title=>{const cell=document.createElement('th');cell.textContent=title;if(title==='Có nhãn')cell.className='class-gt-column';head.append(cell);});
    const body=element.createTBody();
    rows.forEach(values=>{const row=body.insertRow();values.forEach(value=>{
      const cell=row.insertCell();
      if(value&&typeof value==='object'){cell.textContent=value.text;cell.className=value.best?'comparison-best':'';}
      else cell.textContent=String(value);
    });});
    wrapper.append(element);return wrapper;
  }
  function bestCells(rows,key,maximize=true){
    const values=rows.map(r=>r.stats?.[key]).filter(v=>v!==null&&v!==undefined);
    return values.length?(maximize?Math.max(...values):Math.min(...values)):null;
  }
  function imageRemarks(rows,truth,compare){
    const panel=document.createElement('section');panel.className='stats-remarks';
    panel.append(heading('Nhận xét nhanh','h4'));
    const list=document.createElement('ul');panel.append(list);
    const add=text=>list.append(heading(text,'li'));
    const completed=rows.filter(r=>r.record);
    if(!truth.available){
      for(const r of completed)add(methodName(r.key)+' có '+r.detections.length+' dự đoán vượt ngưỡng confidence đang chọn.');
      add('Chưa có nhãn chuẩn để nhận xét mức độ phát hiện đúng hoặc bỏ sót.');
      return panel;
    }
    for(const r of completed){
      const s=r.stats;
      add(methodName(r.key)+' tìm thấy '+s.tp+'/'+s.gt+' đối tượng có nhãn, bỏ sót '+s.fn+' và có '+s.fp+' dự đoán sai/trùng. mAP50–95 trên ảnh: '+pct(s.map50_95)+'.');
    }
    if(compare){
      const best=bestCells(completed,'map50_95');
      if(best!==null){
        const winners=completed.filter(r=>r.stats.map50_95===best);
        add(winners.map(r=>methodName(r.key)).join(' và ')+(winners.length>1?' cùng có':' có')+' mAP50–95 cao nhất trên ảnh này: '+pct(best)+'.');
      }
    }else if(completed.length){
      const classes=completed[0].stats.classes;
      for(const [key,label,unit] of [['fn','Bỏ sót nhiều nhất','đối tượng'],['fp','Dự đoán sai/trùng nhiều nhất','hộp']]){
        const maximum=Math.max(0,...classes.map(c=>c[key]));
        if(maximum>0){
          const names=classes.filter(c=>c[key]===maximum).map(c=>config.classes[c.cls]);
          add(label+': '+names.join(', ')+' ('+maximum+' '+unit+(names.length>1?' mỗi lớp':'')+').');
        }
      }
    }
    return panel;
  }
  function exportButton(headers,rows,name,label='Tải bảng so sánh CSV'){
    const button=document.createElement('button');button.className='stats-download';button.textContent=label;
    button.onclick=()=>{
      const escape=value=>'"'+String(value??'').replaceAll('"','""')+'"';
      const csv=[headers,...rows].map(row=>row.map(escape).join(',')).join('\n');
      download(new Blob(['\ufeff'+csv],{type:'text/csv;charset=utf-8'}),name);
    };
    return button;
  }
  function imageComparison(){
    const methods=selectedMethods(),compare=methods.length>1;
    const content=document.createElement('div'),confidence=Number($('conf').value);
    const available=typeof records==='object'&&records?records:{};
    const truth=methods.map(key=>available[key]?.ground_truth).find(gt=>gt?.available)||{available:false};
    const rows=methods.map(key=>{
      const record=available[key],detections=record?.detections.filter(d=>d[4]>=confidence);
      const stats=record?evaluateImageDetections(truth,detections):null;
      const ap=record?evaluateImageAP(truth,record.detections):null;
      if(stats&&ap){stats.map50=ap.map50;stats.map50_95=ap.map50_95;stats.classes.forEach(c=>Object.assign(c,ap.classes.find(a=>a.cls===c.cls)));}
      return {key,record,detections,stats};
    });
    const context=heading((typeof current==='string'?current+' · ':'')+'Confidence ≥ '+confidence.toFixed(2)+' · '+(truth.available?'Có '+truth.boxes.length+' đối tượng có nhãn · Ghép đúng lớp, IoU ≥ 0,50':'Không có nhãn chuẩn · Chỉ so sánh dự đoán'),'p');
    context.className='comparison-context';content.append(context,imageRemarks(rows,truth,compare));
    if(truth.available){
      const note=heading('AP/mAP tính trên ảnh đang xem từ toàn bộ dự đoán có sẵn, theo 101 mức Recall; không lọc theo thanh Confidence. mAP lấy trung bình các lớp có nhãn trong ảnh, không phải kết quả toàn bộ tập dữ liệu. TP, FP, FN, Precision và Recall dùng ngưỡng Confidence đang chọn.','p');
      note.className='comparison-note';content.append(note);
    }
    if(truth.available){
      content.append(heading(compare?'So sánh độ chính xác trên ảnh đang xem':'Độ chính xác trên ảnh đang xem'));
      const baseline=rows.find(r=>r.key==='full')?.stats;
      const headers=['Phương pháp','Đúng · TP','Sai/trùng · FP','Bỏ sót · FN','Precision','Recall','mAP50–95'];
      const values=rows.map(r=>{
        if(!r.record)return [methodName(r.key),...Array(headers.length-1).fill('Chưa chạy')];
        const s=r.stats;
        const difference=baseline?.map50_95!=null&&s.map50_95!=null?(s.map50_95-baseline.map50_95)*100:null;
        const metric=key=>({text:pct(s[key]),best:compare&&s[key]!==null&&s[key]===bestCells(rows,key)});
        return [methodName(r.key),s.tp,s.fp,s.fn,metric('precision'),metric('recall'),metric('map50_95')];
      });
      content.append(table(headers,values));
    }else{
      content.append(heading(compare?'Số dự đoán của bốn phương pháp':'Số dự đoán'),table(['Phương pháp','Dự đoán sau lọc','Lượt suy luận'],rows.map(r=>[methodName(r.key),r.record?r.detections.length:'Chưa chạy',r.record?r.record.tiles:'Chưa chạy'])));
      const note=heading('Không có nhãn chuẩn nên không tính TP, FP, FN, Precision, Recall hoặc mAP. Nhiều dự đoán hơn không đồng nghĩa chính xác hơn.','p');note.className='comparison-note';content.append(note);
    }
    content.append(heading(truth.available?(compare?'So sánh kết quả theo lớp':'Kết quả theo lớp'):'Thống kê dự đoán theo lớp'));
    if(!compare){
      const r=rows[0];
      const headers=truth.available?['Lớp','Có nhãn','Dự đoán','Đúng · TP','Sai · FP','Bỏ sót · FN','Precision','Recall','AP50','AP50–95']:['Lớp','Dự đoán','Tỷ trọng','Confidence TB'];
      const values=config.classes.map((name,cls)=>{
        if(!r.record)return [name,...Array(headers.length-1).fill('Chưa chạy')];
        const dets=r.detections.filter(d=>d[5]===cls);
        if(!truth.available)return [name,dets.length,pct(r.detections.length?dets.length/r.detections.length:0),dets.length?pct(dets.reduce((sum,d)=>sum+d[4],0)/dets.length):'Không có dự đoán'];
        const stats=r.stats.classes.find(s=>s.cls===cls);
        return [name,truth.boxes.filter(g=>g[4]===cls).length,dets.length,stats?.tp||0,stats?.fp||0,stats?.fn||0,
          stats?.precision==null?'Không tính':pct(stats.precision),stats?.recall==null?'Không tính':pct(stats.recall),stats?.ap50==null?'Không có nhãn':pct(stats.ap50),stats?.ap50_95==null?'Không có nhãn':pct(stats.ap50_95)];
      });
      const single=table(headers,values);single.classList.add('single-class-table');
      content.append(single);return content;
    }
    const control=document.createElement('label');control.className='class-metric-picker';
    const select=document.createElement('select');
    const options=truth.available?[['ap50_95','AP50–95'],['recall','Recall'],['precision','Precision'],['tp','Đúng · TP'],['fn','Bỏ sót · FN'],['fp','Sai/trùng · FP']]:[['pred','Số dự đoán']];
    control.append(heading('Chỉ số so sánh','span'),select);
    for(const [value,label] of options){const option=document.createElement('option');option.value=value;option.textContent=label;select.append(option);}
    const result=document.createElement('div');
    content.append(control,result);
    function renderClassComparison(){
      const key=select.value,rate=['ap50_95','precision','recall'].includes(key);
      const values=[];
      config.classes.forEach((name,cls)=>{
        const gt=truth.available?truth.boxes.filter(g=>g[4]===cls).length:0;
        const counts=rows.map(r=>r.detections?.filter(d=>d[5]===cls).length||0);
        if(!gt&&!counts.some(Boolean))return;
        const scores=rows.map((r,i)=>!r.record?null:key==='pred'?counts[i]:r.stats?.classes.find(c=>c.cls===cls)?.[key]??null);
        const defined=scores.filter(v=>v!==null);
        const best=defined.length?(['fp','fn'].includes(key)?Math.min(...defined):Math.max(...defined)):null;
        values.push([name,...(truth.available?[gt]:[]),...rows.map((r,i)=>({
          text:!r.record?'Chưa chạy':scores[i]===null?'—':rate?pct(scores[i]):String(scores[i]),
          best:truth.available&&scores[i]!==null&&scores[i]===best
        }))]);
      });
      const compact=table(['Lớp',...(truth.available?['Có nhãn']:[]),...methods.map(methodName)],values);
      compact.classList.add('compact-class-comparison');
      result.replaceChildren(compact);
    }
    select.onchange=renderClassComparison;renderClassComparison();
    return content;
  }
  function videoComparison(){
    const methods=selectedMethods(),compare=methods.length>1;
    const content=document.createElement('div'),results=window.currentVideoResults||[];
    const rows=methods.map(key=>({key,result:results.find(r=>r.mode===key)}));
    const context=heading('Video chưa có nhãn chuẩn · Thống kê số đối tượng ước lượng và thời gian xử lý.','p');context.className='comparison-context';content.append(context);
    const remarks=document.createElement('section');remarks.className='stats-remarks';remarks.append(heading('Nhận xét nhanh','h4'));
    const list=document.createElement('ul');remarks.append(list);
    for(const {key,result:r} of rows){
      if(!r)continue;
      list.append(heading(methodName(key)+' xử lý '+r.frames_processed+' frame (N = '+r.stride+'), '+(r.tracking_enabled?'ước lượng '+r.unique_tracks+' đối tượng':'chưa bật tracking để ước lượng số đối tượng')+', hoàn tất xử lý và xuất trong '+r.processing_seconds.toFixed(1)+' giây.','li'));
      if(!compare&&r.tracking_enabled&&r.unique_tracks>0){
        const most=Math.max(...Object.values(r.unique_counts));
        const names=config.classes.filter(name=>r.unique_counts[name]===most);
        list.append(heading('Nhóm có nhiều đối tượng ước lượng nhất: '+names.join(', ')+' ('+most+' đối tượng'+(names.length>1?' mỗi lớp':'')+', '+pct(most/r.unique_tracks)+' tổng số ước lượng'+(names.length>1?' mỗi lớp':'')+').','li'));
      }
    }
    if(!list.children.length)list.append(heading('Chưa có kết quả xử lý cho phương pháp đang chọn.','li'));
    content.append(remarks,heading('Thông số xử lý video'));
    content.append(table(['Phương pháp','Frame xử lý','Số đối tượng ước lượng','Suy luận TB/frame','Xử lý và xuất'],rows.map(({key,result:r})=>r?[methodName(key),r.frames_processed,r.tracking_enabled?r.unique_tracks:'Không bật tracking',r.inference_ms_per_frame.toFixed(1)+' ms',r.processing_seconds.toFixed(1)+' s']:[methodName(key),...Array(4).fill('Chưa chạy')])));
    if(compare&&rows.some(r=>!r.result)){
      const note=heading('Chưa chạy: phương pháp chưa có kết quả trong lượt xử lý này.','p');note.className='comparison-note';content.append(note);
    }
    content.append(heading('Thống kê theo lớp'));
    const classTable=table(['Lớp',...rows.flatMap(()=>['Số đối tượng ước lượng','Tỷ trọng'])],config.classes.map(name=>[name,...rows.flatMap(({result:r})=>!r?['Chưa chạy','Không tính']:!r.tracking_enabled?['Không bật tracking','Không tính']:[r.unique_counts[name]||0,r.unique_tracks?pct((r.unique_counts[name]||0)/r.unique_tracks):'Không tính'])]));
    classTable.classList.add('video-class-table');
    const element=classTable.querySelector('table');
    if(compare){
      const group=element.tHead.insertRow(0),first=document.createElement('th');first.textContent='Lớp';first.rowSpan=2;group.append(first);
      for(const r of rows){const th=document.createElement('th');th.textContent=methodName(r.key);th.colSpan=2;group.append(th);}
      element.tHead.rows[1].deleteCell(0);
    }
    const total=element.createTFoot().insertRow();total.insertCell().textContent='Tổng';
    for(const {result:r} of rows){
      total.insertCell().textContent=!r?'Chưa chạy':r.tracking_enabled?r.unique_tracks:'Không bật tracking';
      total.insertCell().textContent=r?.tracking_enabled&&r.unique_tracks>0?'100%':'Không tính';
    }
    content.append(classTable);
    return content;
  }
  window.showComparisonStats=()=>{
    const header=document.createElement('div');header.className='popup-heading';
    const close=document.createElement('button');close.textContent='Đóng';close.setAttribute('popovertarget',popup.id);close.setAttribute('popovertargetaction','hide');
    const compare=mode()==='compare',video=$('source').value==='video';popup.classList.toggle('single-method',!compare);
    popup.classList.toggle('video-stats',video);
    header.append(heading(compare?'Thống kê và so sánh 4 phương pháp':'Thống kê · '+methodName(mode()),'strong'),close);
    popup.replaceChildren(header);
    popup.append(video?videoComparison():imageComparison());
    popup.showPopover?.();
  };
})();
