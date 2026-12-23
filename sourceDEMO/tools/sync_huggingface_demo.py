"""Synchronize the approved local UI/data; keep the ZeroGPU transport/runtime."""
from pathlib import Path
import sys, shutil, json, hashlib, zipfile

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'sourceDEMO/local_demo'
TARGET=ROOT/'sourceDEMO/huggingface_demo'
sys.path.insert(0,str(SOURCE))
import server

backup=ROOT/'.tmp/hf_before_sync_20261210.zip'
if not backup.exists():
    with zipfile.ZipFile(backup,'w',zipfile.ZIP_DEFLATED) as z:
        for folder in [TARGET/'ui',TARGET/'inputs/soep',TARGET/'inputs/examples']:
            for path in folder.rglob('*'):
                if path.is_file():z.write(path,path.relative_to(TARGET))
        for path in TARGET.glob('*.py'):z.write(path,path.name)
        for name in ['README.md']:z.write(TARGET/name,name)

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')

files=['index.html','video_ui.js','legend_ui.js','workspace.js','workspace.css',
       'soep_ui.js','result_stats.js','comparison_stats.js','image_label_ui.js',
       'tracking_ui.js','image_zoom.js','experiment_report.js','experiment_report.css','challenge_ui.js']
for name in files:shutil.copy2(SOURCE/name,TARGET/'ui'/name)
html=TARGET/'ui/index.html'
html.write_text(html.read_text(encoding='utf8').replace('</html>','<script src="/hf_transport.js?v=20261210"></script></html>'),encoding='utf8')
for name in ['annotations.py','image_labels.py','soep_modules.py','video_tracking.py']:
    shutil.copy2(SOURCE/name,TARGET/name)
# The same UI handlers are reused; only environment-specific messages change.
for name in ['challenge_ui.js','video_ui.js','workspace.js']:
    path=TARGET/'ui'/name
    text=path.read_text(encoding='utf8').replace('Đang suy luận trên CPU…','Đang tải ảnh và chờ GPU…')
    text=text.replace('Bản local xử lý trên CPU nên video dài và SAHI có thể mất nhiều thời gian.','Bản ZeroGPU xử lý qua hàng đợi GPU.')
    text=text.replace('N theo khoảng lấy frame đã chọn.','N có thể tự tăng theo ngân sách GPU.')
    path.write_text(text,encoding='utf8')

examples={}
for name in server.SAMPLES:
    reference=server.PREDICTIONS['full'][name]
    truth=server.read_ground_truth(server.IMAGES.parent/'labels'/(Path(name).stem+'.txt'),reference['width'],reference['height'])
    examples[name]={key:{**values[name],'ground_truth':truth} for key,values in server.PREDICTIONS.items()}
    image=TARGET/'inputs/examples/images'/name;image.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(server.IMAGES/name,image)
write(TARGET/'inputs/examples/predictions.json',examples)
write(TARGET/'inputs/experiment_summary.json',server.experiment_summary())
reports={split:{key:json.loads((server.RESULTS/split/folder/'metrics.json').read_text(encoding='utf8'))
               for key,folder in [('full','full'),('sahi',server.vr.SAHI_CONFIG['name'])]} for split in ['val','test']}
write(TARGET/'inputs/sahi_optuna/reports.json',reports)
for name in ['selected_sahi.json','inference_speed.csv']:
    shutil.copy2(server.RESULTS/name,TARGET/'inputs/sahi_optuna'/name)
for path in (TARGET/'inputs/sahi_optuna/plots').rglob('*.png'):
    source=server.RESULTS/path.relative_to(TARGET/'inputs/sahi_optuna/plots')
    if source.is_file():shutil.copy2(source,path)

shutil.copy2(server.vr.SOEP_BUNDLE/'selected_sahi.json',TARGET/'inputs/soep/selected_sahi.json')
for source,relative in [(server.vr.CHECKPOINT,'inputs/baseline/best.pt'),(server.vr.SOEP_CHECKPOINT,'inputs/soep/best.pt')]:
    target=TARGET/relative
    if not target.is_file() or hashlib.sha256(target.read_bytes()).digest()!=hashlib.sha256(source.read_bytes()).digest():shutil.copy2(source,target)
write(TARGET/'inputs/soep/metadata.json',dict(checkpoint_sha256=server.vr.SOEP_SELECTION['checkpoint_sha256'],
      variant='A1: SOEP, no SPDConv, no NWD, no Mosaic',training_run=server.vr.SOEP_CHECKPOINT.parents[1].name,input_size=640,max_det=300))
for folder in ['images','labels']:
    destination=TARGET/'inputs/challenge'/folder;destination.mkdir(parents=True,exist_ok=True)
    for path in (server.DEMO/folder).iterdir():
        if path.is_file():shutil.copy2(path,destination/path.name)
shutil.copy2(server.DEMO/'metadata.json',TARGET/'inputs/challenge/metadata.json')
print('Synced: 4 methods, A1 weights, 8 validation samples, 10 Roboflow images, experiment report and approved UI.')
