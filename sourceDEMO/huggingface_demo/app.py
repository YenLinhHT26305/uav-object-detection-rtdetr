"""Approved HTML workspace, with queued Gradio events for Hugging Face ZeroGPU."""
import os,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
WORK=Path(os.environ.get('DRONEVISION_WORKDIR',str(Path(tempfile.gettempdir())/'dronevision_hf')))
os.environ.setdefault('GRADIO_TEMP_DIR',str(WORK/'uploads'))
os.environ.setdefault('YOLO_CONFIG_DIR',str(WORK/'ultralytics_settings'))
Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True,exist_ok=True)
import spaces  # Must precede torch and model imports on ZeroGPU.
import gradio as gr
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,HTMLResponse
import csv,json
import inference as engine

engine.preload()  # Place on CUDA at startup; never run a forward pass here.
EXAMPLES=json.loads((ROOT/'inputs/examples/predictions.json').read_text(encoding='utf-8'))
REPORTS=json.loads((ROOT/'inputs/sahi_optuna/reports.json').read_text(encoding='utf-8'))
SPEED=list(csv.DictReader((ROOT/'inputs/sahi_optuna/inference_speed.csv').open(encoding='utf-8')))
EXPERIMENT_SUMMARY=json.loads((ROOT/'inputs/experiment_summary.json').read_text(encoding='utf8'))

def prepare_inference(evt:gr.EventData):
    # EventData cannot be unpickled in the ZeroGPU worker. Convert it on CPU;
    # the queued GPU event below receives only ordinary JSON-compatible data.
    return json.loads(json.dumps(evt._data if isinstance(evt._data,dict) else {}))

@spaces.GPU(duration=120)
def infer(payload:dict):
    yield from engine.run_request(payload)

def inference_failed(payload:dict):
    return dict(id=payload.get('id',''),state='error',
                message='Tác vụ GPU không hoàn tất. Hãy thử lại hoặc xem Logs → Container để biết nguyên nhân.',
                progress=0,results=[])

def stop(evt:gr.EventData):
    return dict(id=evt._data.get('id',''),state='cancelled',message='Đã yêu cầu dừng xử lý.',progress=0,results=[])

BRIDGE_JS="""
const frame=element.querySelector('iframe');
window.DroneVisionFrame=frame;
// HF measures the embedded document to resize its outer iframe. Using 100dvh
// for another iframe can feed that measurement back into itself. Cap the
// workspace from the physical screen, which does not grow with the document.
function fitWorkspace(){
  const embedded=window.parent!==window;
  const screenHeight=window.screen?.availHeight||1000;
  const budget=screenHeight-(embedded?160:140);
  const height=Math.max(480,Math.min(900,budget,embedded?900:window.innerHeight));
  document.documentElement.style.setProperty('--dv-height',height+'px');
  frame.style.height=height+'px';
}
fitWorkspace();
window.addEventListener('resize',fitWorkspace);
window.addEventListener('message',async(event)=>{
  if(event.origin!==location.origin||event.source!==frame.contentWindow)return;
  const data=event.data;
  if(data?.type==='dv-upload'){
    try{const result=await upload(data.file);frame.contentWindow.postMessage({type:'dv-upload-result',id:data.id,result},location.origin);}
    catch(error){frame.contentWindow.postMessage({type:'dv-upload-result',id:data.id,error:String(error)},location.origin);}
  }else if(data?.type==='dv-infer'){trigger('click',data.payload);}
  else if(data?.type==='dv-stop'){trigger('stop',{id:data.id});}
});
"""
SEND_RESULT="""(value)=>{if(value&&window.DroneVisionFrame)window.DroneVisionFrame.contentWindow.postMessage({type:'dv-result',result:value},location.origin);} """
with gr.Blocks(title='DroneVision',fill_height=True,fill_width=True,analytics_enabled=False,delete_cache=(300,3600)) as demo:
    ui=gr.HTML('<iframe title="DroneVision" src="/ui" style="border:0;width:100%;height:720px;display:block" allow="fullscreen"></iframe>',js_on_load=BRIDGE_JS,apply_default_css=False,elem_id='dronevision-shell')
    reply=gr.JSON(elem_id='dronevision-response',show_label=False)
    request=gr.JSON(elem_id='dronevision-request',show_label=False)
    prepare=ui.click(prepare_inference,outputs=request,api_name='prepare_inference',show_progress='hidden',queue=False)
    run=prepare.then(infer,inputs=request,outputs=reply,api_name='infer',show_progress='hidden',concurrency_limit=1)
    run.failure(inference_failed,inputs=request,outputs=reply,queue=False,show_progress='hidden')
    reply.change(fn=None,inputs=reply,js=SEND_RESULT,queue=False)
    run.then(fn=None,inputs=reply,js=SEND_RESULT,queue=False)
    ui.stop(stop,outputs=reply,cancels=[run],queue=False,show_progress='hidden',api_name='stop')
demo.queue(default_concurrency_limit=1,max_size=8)
app=FastAPI()

@app.get('/ui',response_class=HTMLResponse)
def workspace():return HTMLResponse((ROOT/'ui/index.html').read_text(encoding='utf-8'),headers={'Cache-Control':'no-cache'})
@app.get('/api/config')
def config():return dict(samples=list(EXAMPLES),classes=engine.NAMES,palette=engine.PALETTE,speed=SPEED,live_inference=engine.MODEL is not None,max_video_frames=engine.MAX_VIDEO_FRAMES,max_model_calls=engine.MAX_MODEL_CALLS)
@app.get('/api/predictions')
def predictions(image:str):
    if image not in EXAMPLES:raise HTTPException(404,'Ảnh mẫu không hợp lệ.')
    return EXAMPLES[image]
@app.get('/api/results')
def reports(split:str='test'):
    if split not in REPORTS:raise HTTPException(404,'Tập đánh giá không hợp lệ.')
    return REPORTS[split]
@app.get('/image')
def example_image(name:str):
    if name not in EXAMPLES:raise HTTPException(404,'Ảnh mẫu không hợp lệ.')
    return FileResponse(ROOT/'inputs/examples/images'/name)
@app.get('/api/experiment-summary')
def experiment_summary():return EXPERIMENT_SUMMARY
@app.get('/api/challenge')
def challenge():return dict(samples=engine.CHALLENGE_NAMES)
@app.get('/challenge-image')
def challenge_image(name:str):
    if name not in engine.CHALLENGE_NAMES:raise HTTPException(404,'Ảnh không hợp lệ.')
    return FileResponse(engine.CHALLENGE/'images'/name)
@app.get('/plot')
def plot(name:str):
    allowed=['optuna_search.png','test_ap_per_class.png','latency_comparison.png']+[f'{s}/{f}/BoxPR_curve.png' for s in ['val','test'] for f in ['full','sahi_t512_o15_i40']]
    if name not in allowed:raise HTTPException(404,'Hình không hợp lệ.')
    return FileResponse(ROOT/'inputs/sahi_optuna/plots'/name)
ASSETS={'video_ui.js','legend_ui.js','workspace.js','workspace.css','soep_ui.js','result_stats.js','hf_transport.js','comparison_stats.js','image_label_ui.js','tracking_ui.js','image_zoom.js','experiment_report.js','experiment_report.css','challenge_ui.js'}
def asset_response(filename):
    def response():return FileResponse(ROOT/'ui'/filename,headers={'Cache-Control':'no-cache'})
    return response
for filename in ASSETS:app.add_api_route('/'+filename,asset_response(filename),methods=['GET'])
CSS='''html{--dv-height:720px}html,body{margin:0!important;overflow:hidden!important;height:var(--dv-height)!important;min-height:0!important}.gradio-container{max-width:none!important;padding:0!important;height:var(--dv-height)!important;min-height:0!important}#dronevision-response,#dronevision-request,footer{display:none!important}#dronevision-shell{padding:0!important;border:0!important;margin:0!important;height:var(--dv-height)!important;min-height:0!important}'''
app=gr.mount_gradio_app(app,demo,path='/',allowed_paths=[str(engine.OUTPUT.resolve())],max_file_size='200mb',show_error=True,ssr_mode=False,css=CSS,footer_links=[])
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='0.0.0.0',port=int(os.environ.get('PORT','7860')))
