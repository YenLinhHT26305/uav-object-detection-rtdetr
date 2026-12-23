/* Per-image evaluation at the current confidence. Not dataset AP/mAP. */
(function(root){
  function overlap(a,b){const intersection=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))*Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1])),union=Math.max(0,a[2]-a[0])*Math.max(0,a[3]-a[1])+Math.max(0,b[2]-b[0])*Math.max(0,b[3]-b[1])-intersection;return union>0?intersection/union:0;}
  const ratio=(n,d)=>d?n/d:null;
  // 101-point interpolated AP, ranked by confidence, matched independently at each IoU.
  // Evaluate all available predictions, not only boxes retained by the display slider.
  root.evaluateImageAP=(truth,predictions)=>{
    if(!truth?.available)return null;
    const classes=[...new Set([...truth.boxes.map(g=>g[4]),...predictions.map(p=>p[5])])].sort((a,b)=>a-b);
    const results=classes.map(cls=>{
      const gt=truth.boxes.filter(g=>g[4]===cls);
      if(!gt.length)return {cls,ap50:null,ap50_95:null};
      const ranked=predictions.filter(p=>p[5]===cls).slice().sort((a,b)=>b[4]-a[4]);
      const aps=Array.from({length:10},(_,t)=>{
        const threshold=(50+t*5)/100,used=new Set(),precision=[],recall=[];
        let tp=0;
        ranked.forEach((p,index)=>{
          let match=-1,best=threshold;
          gt.forEach((g,i)=>{const iou=overlap(p,g);if(!used.has(i)&&iou>=best){best=iou;match=i;}});
          if(match!==-1){used.add(match);tp++;}
          precision.push(tp/(index+1));recall.push(tp/gt.length);
        });
        for(let i=precision.length-2;i>=0;i--)precision[i]=Math.max(precision[i],precision[i+1]);
        let sum=0,index=0;
        for(let point=0;point<=100;point++){
          while(index<recall.length&&recall[index]<point/100)index++;
          if(index<precision.length)sum+=precision[index];
        }
        return sum/101;
      });
      return {cls,ap50:aps[0],ap50_95:aps.reduce((a,b)=>a+b,0)/10};
    });
    const valid=results.filter(c=>c.ap50!==null);
    return {map50:valid.length?valid.reduce((s,c)=>s+c.ap50,0)/valid.length:null,
      map50_95:valid.length?valid.reduce((s,c)=>s+c.ap50_95,0)/valid.length:null,classes:results};
  };
  function summarize(gt,pred,tp){const fp=pred-tp,fn=gt-tp;return{gt,pred,tp,fp,fn,precision:ratio(tp,pred),recall:ratio(tp,gt),f1:ratio(2*tp,2*tp+fp+fn)};}
  root.evaluateImageDetections=(truth,predictions,threshold=.5)=>{
    if(!truth?.available)return null;
    const boxes=truth.boxes,candidates=[];
    predictions.forEach((p,pi)=>boxes.forEach((g,gi)=>{if(p[5]===g[4]){const iou=overlap(p,g);if(iou>=threshold)candidates.push({pi,gi,iou});}}));
    candidates.sort((a,b)=>b.iou-a.iou||a.pi-b.pi||a.gi-b.gi);
    const usedPred=new Set(),usedGt=new Set(),matches=[];
    for(const m of candidates)if(!usedPred.has(m.pi)&&!usedGt.has(m.gi)){matches.push(m);usedPred.add(m.pi);usedGt.add(m.gi);}
    const classes=[...new Set([...boxes.map(g=>g[4]),...predictions.map(p=>p[5])])].sort((a,b)=>a-b);
    return{...summarize(boxes.length,predictions.length,matches.length),iou_threshold:threshold,
      mean_iou:matches.length?matches.reduce((v,m)=>v+m.iou,0)/matches.length:null,
      classes:classes.map(cls=>{
        const classMatches=matches.filter(m=>predictions[m.pi][5]===cls);
        return {cls,...summarize(boxes.filter(g=>g[4]===cls).length,predictions.filter(p=>p[5]===cls).length,classMatches.length),
          mean_iou:classMatches.length?classMatches.reduce((sum,m)=>sum+m.iou,0)/classMatches.length:null};
      })};
  };
  if(!root.document)return;
  function metricCards(items){return '<div class="evaluation-cards">'+items.map(([label,value,detail])=>`<div><span>${label}</span><strong${String(value).length>12?' class="metric-unavailable"':''}>${value}</strong>${detail?'<small>'+detail+'</small>':''}</div>`).join('')+'</div>';}
  const percent=(v,empty='Không tính được')=>v===null?empty:(v*100).toFixed(1).replace('.',',')+'%';
  function breakdown(title,total,correct,other,otherName,kind){const width=total?correct/total*100:0;return `<div class="evaluation-breakdown"><div class="breakdown-title">${title}<b>${total}</b></div><div class="breakdown-bar" role="img" aria-label="${correct} đúng, ${other} ${otherName}"><span style="width:${width}%"></span><i class="${kind}" style="width:${total?100-width:0}%"></i></div><div class="breakdown-key"><span class="good">${correct} ${kind==='missed'?'đã tìm thấy':'đúng'}</span><span class="${kind}">${other} ${otherName}</span></div></div>`;}
  root.imageStatsElement=(record,detections,confidence)=>{
    const section=document.createElement('div');section.className='evaluation';
    const stats=root.evaluateImageDetections(record.ground_truth,detections);
    if(!stats){section.innerHTML='<p class="small muted">Không có nhãn chuẩn để xác định đúng/sai hoặc tính Precision, Recall, F1.</p>';return section;}
    section.innerHTML=`<p class="evaluation-condition">Ảnh có nhãn chuẩn · Confidence ≥ ${Number(confidence).toFixed(2)} · Đúng = đúng lớp và IoU ≥ 0,50</p>`+
      `<div class="evaluation-summary"><strong>Tìm thấy ${stats.tp} / ${stats.gt} đối tượng có nhãn</strong><span>${stats.pred} dự đoán gồm ${stats.tp} đúng và ${stats.fp} sai/trùng. Còn ${stats.fn} đối tượng bị bỏ sót.</span></div>`+
      '<div class="evaluation-breakdowns">'+breakdown('Đối tượng trong nhãn chuẩn',stats.gt,stats.tp,stats.fn,'bỏ sót','missed')+breakdown('Các hộp mô hình dự đoán',stats.pred,stats.tp,stats.fp,'sai / trùng','incorrect')+'</div>'+
      metricCards([
        ['Precision · Độ đúng của dự đoán',percent(stats.precision,'Không có dự đoán'),`${stats.tp} đúng / ${stats.pred} dự đoán`],
        ['Recall · Tỷ lệ tìm thấy',percent(stats.recall,'Không có nhãn'),`${stats.tp} tìm thấy / ${stats.gt} thực tế`],
        ['F1 · Cân bằng Precision/Recall',percent(stats.f1), 'Kết hợp độ đúng và khả năng tìm đủ'],
        ['IoU · Độ khớp hộp đúng',percent(stats.mean_iou,'Chưa có hộp đúng'),`Trung bình trên ${stats.tp} cặp ghép đúng`]])+
      '<h4 class="evaluation-table-title">Kết quả theo từng lớp</h4><table class="evaluation-table"><thead><tr><th>Lớp</th><th>Có nhãn</th><th>Dự đoán</th><th>Đúng</th><th>Sai/trùng</th><th>Bỏ sót</th><th>Precision</th><th>Recall</th></tr></thead><tbody>'+stats.classes.map(r=>`<tr><td>${config.classes[r.cls]}</td><td>${r.gt}</td><td>${r.pred}</td><td class="number-good">${r.tp}</td><td class="${r.fp?'number-error':''}">${r.fp}</td><td class="${r.fn?'number-missed':''}">${r.fn}</td><td>${r.precision===null?'<span class="metric-reason">Không có dự đoán</span>':percent(r.precision)}</td><td>${r.recall===null?'<span class="metric-reason">Không có nhãn</span>':percent(r.recall)}</td></tr>`).join('')+'</tbody></table>'+
      '<p class="evaluation-note">“Không có dự đoán”: Precision không xác định vì không có hộp dự đoán để chấm, không đồng nghĩa 0%. Recall vẫn bằng 0% nếu có nhãn nhưng không tìm thấy đối tượng.</p>'+
      '<details class="evaluation-explanation"><summary>Cách tính và phạm vi đánh giá</summary><p class="evaluation-note">Mỗi nhãn và mỗi dự đoán chỉ ghép một lần, ưu tiên cặp có IoU cao hơn. Sai lớp hoặc không đủ IoU được tính là dự đoán sai (FP); nhãn chưa được ghép là bỏ sót (FN). Các chỉ số này tính trên ảnh đang xem tại ngưỡng hiện tại, không phải trung bình theo lớp của toàn dataset. Không suy ra AP/mAP từ các số đếm này.</p></details>';
    const button=document.createElement('button');button.textContent='Tải thống kê CSV';button.className='stats-download';button.onclick=()=>{const rows=['class,ground_truth,predictions,TP,FP,FN,precision,recall,F1',...stats.classes.map(r=>[config.classes[r.cls],r.gt,r.pred,r.tp,r.fp,r.fn,r.precision??'',r.recall??'',r.f1??''].join(','))];download(new Blob(['\ufeff'+rows.join('\n')],{type:'text/csv;charset=utf-8'}),'image_evaluation.csv');};section.append(button);
    return section;
  };
  root.videoStatsElement=result=>{
    const section=document.createElement('div');section.className='evaluation';
    section.innerHTML='<p class="evaluation-condition">Video không có nhãn chuẩn · Chỉ thống kê dự đoán</p>'+metricCards([
      ['Frame đã xử lý',result.frames_processed],['Tổng lượt phát hiện',result.detections],
      ['Lượt phát hiện/frame',(result.detections/result.frames_processed).toFixed(1)],['Thời gian xử lý',result.processing_seconds.toFixed(1)+' s']])+
      `<p class="evaluation-note">Confidence ≥ ${result.confidence.toFixed(2)} · Xử lý mỗi ${result.stride} frame · Thời gian suy luận trung bình ${result.inference_ms_per_frame.toFixed(1)} ms/frame. Một đối tượng xuất hiện qua nhiều frame sẽ được đếm nhiều lượt; không phải số đối tượng duy nhất. Chưa có nhãn nên không báo TP/FP/FN, Precision, Recall, F1 hoặc mAP.</p>`;
    return section;
  };
})(typeof window==='undefined'?globalThis:window);
