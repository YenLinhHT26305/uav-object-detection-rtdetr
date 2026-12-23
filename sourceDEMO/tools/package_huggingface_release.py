"""Create a self-contained, verified Spaces release without local training data."""
from pathlib import Path
from datetime import datetime
import json,hashlib,zipfile,ast,re,shutil
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'sourceDEMO/huggingface_demo'
OUT=ROOT/'outputs/deploy'
OUT.mkdir(parents=True,exist_ok=True)
RELEASE=datetime.now().strftime('%Y%m%d_%H%M%S')
STAGE=OUT/f'dronevision_release_{RELEASE}'
STAGE.mkdir(exist_ok=True)
entries=['app.py','inference.py','annotations.py','image_labels.py','soep_modules.py','video_tracking.py',
         'requirements.txt','packages.txt','README.md']
entries.extend(path.relative_to(SOURCE).as_posix() for path in (SOURCE/'ui').iterdir() if path.suffix in ('.html','.js','.css'))
for folder in ['inputs/examples/images','inputs/sahi_optuna','inputs/challenge']:
    entries.extend(path.relative_to(SOURCE).as_posix() for path in (SOURCE/folder).rglob('*') if path.is_file())
entries+=['inputs/examples/predictions.json','inputs/experiment_summary.json','inputs/baseline/best.pt',
          'inputs/soep/best.pt','inputs/soep/metadata.json','inputs/soep/selected_sahi.json']
entries=sorted(set(entries))
for name in entries:
    source=SOURCE/name
    assert source.is_file(),name
    if source.suffix=='.py':ast.parse(source.read_text(encoding='utf8'))
    target=STAGE/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
for model,metadata in [('baseline','inputs/sahi_optuna/selected_sahi.json'),('soep','inputs/soep/selected_sahi.json')]:
    actual=hashlib.sha256((STAGE/f'inputs/{model}/best.pt').read_bytes()).hexdigest()
    assert actual==json.loads((STAGE/metadata).read_text(encoding='utf8'))['checkpoint_sha256']
html=(STAGE/'ui/index.html').read_text(encoding='utf8')
for asset in re.findall(r'<script src="/([^"?]+)',html):assert (STAGE/'ui'/asset).is_file(),asset
assert len(json.loads((STAGE/'inputs/examples/predictions.json').read_text(encoding='utf8')))==8
assert len(json.loads((STAGE/'inputs/experiment_summary.json').read_text(encoding='utf8'))['methods'])==4
assert len(list((STAGE/'inputs/challenge/images').glob('*.jpg')))==10
manifest={'space':'LinhHuynh263/dronevision-demo','release':RELEASE,'methods':['full','sahi','soep','soep_sahi'],
          'files':[{ 'path':name,'bytes':(STAGE/name).stat().st_size,'sha256':hashlib.sha256((STAGE/name).read_bytes()).hexdigest()} for name in entries]}
(OUT/f'dronevision_release_{RELEASE}_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
archive=OUT/f'dronevision_release_{RELEASE}.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for name in entries:z.write(STAGE/name,name)
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'stage':str(STAGE),'zip':str(archive),'files':len(entries),'size_mb':round(archive.stat().st_size/1024**2,2),'sha256':hashlib.sha256(archive.read_bytes()).hexdigest()}))
