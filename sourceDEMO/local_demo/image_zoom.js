/* Direct, independent zoom and panning inside the two existing image panes. */
(() => {
  window.attachInlineImageZoom=(host,picture,label,controlsHost=host)=>{
    const viewport=document.createElement('div');viewport.className='inline-zoom-viewport';
    viewport.tabIndex=0;viewport.setAttribute('aria-label',label+' · kéo hoặc cuộn để di chuyển');
    const content=document.createElement('div');content.className='inline-zoom-content';
    content.append(picture);viewport.append(content);host.append(viewport);
    const control=document.createElement('label');control.className='inline-zoom-control';control.append(document.createTextNode('Mức phóng'));
    const select=document.createElement('select');select.setAttribute('aria-label',label);
    for(const [value,text] of [['fit','Vừa khung'],['1','100%'],['1.5','150%'],['2','200%'],['3','300%']]){
      const option=document.createElement('option');option.value=value;option.textContent=text;select.append(option);
    }
    control.append(select);controlsHost.append(control);
    picture.draggable=false;
    const dimensions=()=>picture.tagName==='CANVAS'?[picture.width,picture.height]:picture.complete&&picture.getAttribute('src')?[picture.naturalWidth,picture.naturalHeight]:[0,0];
    function resize(){
      const [width,height]=dimensions(),vw=viewport.clientWidth,vh=viewport.clientHeight;
      select.disabled=!width||!height;
      if(!width||!height||!vw||!vh)return;
      const scale=select.value==='fit'?Math.min(vw/width,vh/height):Number(select.value);
      const w=Math.max(1,Math.round(width*scale)),h=Math.max(1,Math.round(height*scale));
      picture.style.setProperty('width',w+'px','important');picture.style.setProperty('height',h+'px','important');
      content.style.width=Math.max(vw,w)+'px';content.style.height=Math.max(vh,h)+'px';
    }
    select.onchange=()=>{resize();viewport.scrollTo(0,0);};
    picture.addEventListener('load',()=>{resize();viewport.scrollTo(0,0);});
    if(picture.tagName==='IMG')new MutationObserver(()=>{select.value='fit';resize();viewport.scrollTo(0,0);}).observe(picture,{attributes:true,attributeFilter:['src']});
    let drag=null;
    viewport.onpointerdown=e=>{if(e.button!==0||e.target!==picture)return;drag={x:e.clientX,y:e.clientY,left:viewport.scrollLeft,top:viewport.scrollTop};viewport.setPointerCapture(e.pointerId);viewport.classList.add('dragging');e.preventDefault();};
    viewport.onpointermove=e=>{if(drag){viewport.scrollLeft=drag.left+drag.x-e.clientX;viewport.scrollTop=drag.top+drag.y-e.clientY;}};
    viewport.onpointerup=viewport.onpointercancel=()=>{drag=null;viewport.classList.remove('dragging');};
    if(window.ResizeObserver)new ResizeObserver(resize).observe(host);
    resize();
    return control;
  };
})();
