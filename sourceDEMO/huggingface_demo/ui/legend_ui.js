/* Moderately sized labels and contrast outlines, with a shared class palette. */
(() => {
  const section=document.createElement('details');section.open=true;
  section.innerHTML='<summary>Chú thích màu hộp</summary><div id="colorLegend" style="display:grid;gap:5px;margin-top:12px"></div>';
  $('labels').closest('label').after(section);
  const vi=['Người đi bộ','Người','Xe đạp','Ô tô','Xe van','Xe tải','Xe ba bánh','Xe ba bánh có mái','Xe buýt','Xe máy'];
  window.annotationStyle=()=>({font:13,line:2,limit:0,legend:false});
  window.annotationFooterHeight=()=>0;
  window.drawAnnotations=(ctx,detections,w,h,labels)=>{
    const scale=w/960,font=Math.max(13,15*scale),line=Math.max(2,2.5*scale),padding=Math.max(3,4*scale);ctx.font=`600 ${font}px Segoe UI`;
    for(const [x1,y1,x2,y2,score,cls] of detections){ctx.lineWidth=line+2;ctx.strokeStyle='#0a0a0a';ctx.strokeRect(x1,y1,x2-x1,y2-y1);ctx.lineWidth=line;ctx.strokeStyle=colors[cls];ctx.strokeRect(x1,y1,x2-x1,y2-y1);if(labels){const text=config.classes[cls]+' '+score.toFixed(2),bh=font+padding*2,bw=Math.min(w,ctx.measureText(text).width+padding*3),x=Math.max(0,Math.min(x1,w-bw)),top=Math.max(0,y1>=bh+2?y1-bh-2:Math.min(h-bh,y2+2));ctx.fillStyle='#121212';ctx.fillRect(x,top,bw,bh);ctx.fillStyle=colors[cls];ctx.fillRect(x,top,padding,bh);ctx.fillStyle='#fff';ctx.textBaseline='top';ctx.fillText(text,x+padding*2,top+padding);}}
  };
  fetch('/api/config').then(r=>r.json()).then(data=>{colors.splice(0,colors.length,...data.palette);data.classes.forEach((name,i)=>{const entry=document.createElement('div');entry.className='small';entry.innerHTML=`<span style="display:inline-block;width:13px;height:13px;border:1px solid #667;margin-right:7px;background:${data.palette[i]}"></span>${name} · ${vi[i]}`;$('colorLegend').append(entry);});});
})();
