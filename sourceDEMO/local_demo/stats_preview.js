/* Explicitly synthetic layout data; never written into currentVideoResults. */
(() => {
  function preview(){
    const examples=[
      ['full',[1,0,0,31,1,0,0,0,0,1],490,71.6],
      ['sahi',[3,1,1,34,1,0,0,0,0,3],1050,132.4],
      ['soep',[2,0,1,32,1,0,0,0,0,2],530,79.2]
    ];
    const results=examples.map(([mode,counts,ms,seconds])=>({mode,frames_processed:96,stride:5,
      processing_seconds:seconds,inference_ms_per_frame:ms,tracking_enabled:true,
      tracker:'BoT-SORT',track_min_observations:3,unique_tracks:counts.reduce((a,b)=>a+b,0),
      unique_counts:Object.fromEntries(config.classes.map((name,i)=>[name,counts[i]]))}));
    window.showComparisonStats({previewResults:results});
  }
  function addButton(){
    if($('source').value!=='video'||!$('outputs').querySelector(':scope > .empty')||$('previewVideoStats'))return;
    const button=document.createElement('button');button.id='previewVideoStats';button.textContent='Xem thử thống kê 3 phương pháp';button.className='stats-preview-button';button.onclick=preview;
    $('outputs').querySelector('.empty>div').append(button);
  }
  new MutationObserver(addButton).observe($('outputs'),{childList:true,subtree:true});
  $('source').addEventListener('change',addButton);
  if(new URLSearchParams(location.search).get('preview')==='video-stats'){
    let attempts=0;
    const ready=setInterval(()=>{
      if(typeof config!=='undefined'&&config?.classes){
        clearInterval(ready);
        $('source').value='video';$('source').dispatchEvent(new Event('change'));
        const compare=document.querySelector('.workspace-tools [name=mode][value=compare]');compare.checked=true;compare.dispatchEvent(new Event('change'));
        preview();
      }else if(++attempts>=100)clearInterval(ready);
    },50);
  }
})();
