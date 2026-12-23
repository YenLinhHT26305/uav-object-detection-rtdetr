"""Read local notebook contracts and original experiment artifacts, without executing cells."""
import ast
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
INPUTS=ROOT/'sourceDEMO/huggingface_demo/inputs'
RUNS={
    'baseline':ROOT/'outputs/rt_detr_sahi_optuna/results/baseline_sahi_full_optuna/full',
    'soep':ROOT/'outputs/rtdetr_soep_sahi_optuna/results/soep_a1_sahi_full_optuna/full',
}
NOTEBOOKS=['rt_detr_l_baseline.ipynb','a1-soep-10classe.ipynb','rt_detr_l_baseline_sahi_optuna.ipynb','rt_detr_l_soep_a1_sahi_optuna.ipynb']


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def notebook(path):
    cells=load(path)['cells']
    code='\n\n'.join(''.join(line for line in c['source'] if not line.lstrip().startswith(('%','!'))) for c in cells if c['cell_type']=='code')
    return ast.parse(code),cells


def assignment(tree,name):
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):
            value=node.value
            if isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=='dict':
                return {k.arg:ast.literal_eval(k.value) for k in value.keywords}
            return ast.literal_eval(value)
    raise ValueError('Notebook thiếu cấu hình '+name)


@lru_cache(maxsize=1)
def catalog():
    sources=[];trees={}
    for name in NOTEBOOKS:
        path=ROOT/'notebook'/name
        tree,cells=notebook(path);trees[name]=tree
        sources.append(dict(path='notebook/'+name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            cells=[dict(index=i,text=''.join(c['source']).splitlines()[0][:110] if c['source'] else '') for i,c in enumerate(cells) if any(k in ''.join(c['source']) for k in ['class SOEPFusion','A1_CONFIG =','A1_AUG =','SEARCH_SPACE =','study = optuna.create_study','LOCKED_SELECTION ='])]))
    a1=trees[NOTEBOOKS[1]]
    config=assignment(a1,'A1_CONFIG');aug=assignment(a1,'A1_AUG')
    assert config==dict(use_soep=True,use_spd=False,use_coordatt=True,use_hf=True,use_nwd=False,augmentation='baseline')
    assert aug==dict(mosaic=0.,close_mosaic=0,mixup=0.)
    local=ast.parse((HERE/'soep_modules.py').read_text(encoding='utf-8'))
    expected={n.name:ast.dump(n,include_attributes=False) for n in a1.body if isinstance(n,ast.ClassDef)}
    for node in local.body:
        if isinstance(node,ast.ClassDef):assert ast.dump(node,include_attributes=False)==expected[node.name],node.name
    studies={}
    for key,name in [('baseline',NOTEBOOKS[2]),('soep',NOTEBOOKS[3])]:
        tree=trees[name];run=RUNS[key]
        selection=load(INPUTS/('sahi_optuna' if key=='baseline' else 'soep')/'selected_sahi.json')
        assert assignment(tree,'SEARCH_SPACE')==selection['settings']['search_space']
        for name,value in [('SEED',42),('IMGSZ',640),('EVAL_CONF',.001),('MAX_DET',300)]:
            assert assignment(tree,name)==value,name
        assert assignment(tree,'reference_params')==dict(tile_size=640,overlap=.2,merge_iou=.5)
        sampler=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='TPESampler')
        assert next(ast.literal_eval(k.value) for k in sampler.keywords if k.arg=='n_startup_trials')==3
        sliced=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='get_sliced_prediction')
        kwargs={k.arg:k.value for k in sliced.keywords}
        for name,value in [('perform_standard_pred',True),('auto_slice_resolution',False),('postprocess_type','NMS'),('postprocess_match_metric','IOU'),('postprocess_class_agnostic',False)]:
            assert ast.literal_eval(kwargs[name])==value,name
        for constant,setting in [('N_TRIALS','n_trials'),('SEARCH_IMAGES','search_images'),('TOP_K','top_k')]:
            assert assignment(tree,constant)==selection['settings'][setting]
        assert selection['settings']['sahi_add_full_image'] and selection['settings']['sahi_postprocess']=='NMS'
        # Verify we read the exact checkpoint's run rather than an older tile-only study.
        original=load(run/'selected_sahi.json')
        assert original['checkpoint_sha256']==selection['checkpoint_sha256'] and original['config']==selection['config']
        with (run/'optuna_trials.csv').open(encoding='utf-8-sig',newline='') as f:
            trials=[dict(trial=int(r['trial']),score=float(r['mAP50_95_subset']),tile_size=int(r['tile_size']),
                overlap=float(r['overlap']),merge_iou=float(r['merge_iou']),cache_hit=r['cache_hit'].lower()=='true',seconds=float(r['elapsed_seconds'])) for r in csv.DictReader(f)]
        with (run/'validation_comparison.csv').open(encoding='utf-8-sig',newline='') as f:
            validation=[dict(name=r['configuration'],images=int(r['n_images']),score=float(r['mAP50_95'])) for r in csv.DictReader(f)]
        assert len(trials)==selection['settings']['n_trials']
        selected=next(v for v in validation if v['name']==selection['config']['name'])
        assert selected['score']==selection['validation_mAP50_95']
        studies[key]=dict(selection=selection,trials=trials,validation=validation,
            unique=len({(t['tile_size'],t['overlap'],t['merge_iou']) for t in trials}),
            source=str(run.relative_to(ROOT)).replace('\\','/'),notebook='notebook/'+name)
    summary=load(INPUTS/'experiment_summary.json')
    return dict(studies=studies,experiment=summary,sources=sources,training=dict(config=config,augmentation=aug),
        checks=[dict(name='Ba lớp SOEP khớp AST notebook',passed=True),dict(name='A1 no SPD / no NWD / no Mosaic theo code thực thi',passed=True),
            dict(name='Cấu hình tìm kiếm khớp cả hai notebook',passed=True),dict(name='Đúng study SAHI + FI và checkpoint',passed=True),
            dict(name='Điểm cấu hình đã chọn khớp toàn validation',passed=True)],
        warning='SOEP A1 dùng HF và CoordAtt, tắt SPDConv, NWD và Mosaic theo cấu hình thực thi và metadata.')
