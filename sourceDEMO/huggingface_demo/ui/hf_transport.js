/* Only the transport changes on Spaces; image/video UI stays shared with local. */
(() => {
  const uploads=new Map(),jobs=new Map(),cancelled=new Set();
  const originalFetch=window.fetch.bind(window);
  const requestId=()=>crypto.randomUUID().replaceAll('-','');
  const response=(value,status=200)=>new Response(JSON.stringify(value),{status,headers:{'Content-Type':'application/json'}});
  function send(type,extra={}){parent.postMessage({type,...extra},location.origin);}
  function uploadFile(file){return new Promise((resolve,reject)=>{
    if(parent===window){reject(new Error('Mở ứng dụng qua tab App của Space để tải tệp và chạy ZeroGPU.'));return;}
    const id=requestId();const timer=setTimeout(()=>{uploads.delete(id);reject(new Error('Upload chưa hoàn tất. Hãy kiểm tra kết nối và thử lại.'));},90000);
    uploads.set(id,{resolve,reject,timer});send('dv-upload',{id,file});
  });}
  window.addEventListener('message',event=>{
    if(event.origin!==location.origin||event.source!==parent)return;
    const data=event.data;
    if(data?.type==='dv-upload-result'){
      const item=uploads.get(data.id);if(!item)return;clearTimeout(item.timer);uploads.delete(data.id);
      if(data.error)item.reject(new Error(data.error));else item.resolve(data.result);
    }else if(data?.type==='dv-result'){
      const result=data.result;
      if(result?.id&&jobs.has(result.id)&&!cancelled.has(result.id))jobs.set(result.id,result);
    }
  });
  function createRequest(payload){
    jobs.set(payload.id,{id:payload.id,state:'queued',message:'Đang chờ lượt GPU…',progress:0,results:[],queued_at:Date.now()});
    send('dv-infer',{payload});
  }
  function jobState(id){
    const job=jobs.get(id);
    if(job?.queued_at&&Date.now()-job.queued_at>300000){job.state='error';job.message='Chưa nhận được GPU sau thời gian chờ. Hãy kiểm tra quota của Space rồi thử lại.';}
    return job;
  }
  async function imageResult(payload){
    createRequest(payload);
    try{
      while(true){
        const job=jobState(payload.id);$('status').textContent=job.message;
        if(job.state==='error'||job.state==='cancelled')throw new Error(job.message);
        if(job.state==='done')return response(job.predictions);
        await new Promise(resolve=>setTimeout(resolve,300));
      }
    }finally{jobs.delete(payload.id);}
  }
  window.fetch=async(input,options={})=>{
    const url=new URL(String(input),location.href);
    if(url.origin!==location.origin)return originalFetch(input,options);
    const post=options.method==='POST';
    if(post&&['/api/image/predict','/api/challenge/predict','/api/video'].includes(url.pathname)){
      try{
        const image=url.pathname!=='/api/video',sample=url.pathname==='/api/challenge/predict';
        const file=options.body;
        const max=image?30:200;
        if(!sample&&(!file||file.size>max*1024*1024))return response({error:(image?'Ảnh':'Video')+' tối đa '+max+' MB.'},400);
        const uploaded=sample?null:await uploadFile(file);
        const id=requestId();
        const payload={id,kind:image?'image':'video',mode:url.searchParams.get('mode')||'full',conf:Number(url.searchParams.get('conf')||.6),stride:Number(url.searchParams.get('stride')||5),labels:image?true:url.searchParams.get('labels')==='1',tracking:!image,annotation:annotationStyle()};
        if(sample)payload.sample_name=url.searchParams.get('image');else payload.path=uploaded.path;
        if(image)return await imageResult(payload);
        createRequest(payload);return response({id},202);
      }catch(error){return response({error:error.message},400);}
    }
    if(url.pathname==='/api/video/status')return response(jobState(url.searchParams.get('id'))||{state:'error',message:'Không tìm thấy tác vụ.',results:[]});
    if(url.pathname==='/api/video/cancel'&&post){
      const id=url.searchParams.get('id');cancelled.add(id);jobs.set(id,{id,state:'cancelled',message:'Đã dừng xử lý.',progress:0,results:[]});send('dv-stop',{id});return response({cancelled:true});
    }
    return originalFetch(input,options);
  };
})();
