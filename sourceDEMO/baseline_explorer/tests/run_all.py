"""Run acceptance scripts sequentially against the running CPU server."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'sourceDEMO/baseline_explorer'
default_local=ROOT/('.venv/Scripts/python.exe' if os.name=='nt' else '.venv/bin/python')
if not default_local.exists():default_local=ROOT/('local_demo/.venv/Scripts/python.exe' if os.name=='nt' else 'local_demo/.venv/bin/python')
LOCAL=Path(os.environ.get('DV_LOCAL_PYTHON',str(default_local if default_local.exists() else sys.executable)))
BROWSER=Path(os.environ.get('DV_BROWSER_PYTHON',str(LOCAL)))
(HERE/'_qa').mkdir(parents=True,exist_ok=True)
rows=[]
for name,exe in [('test_api.py',LOCAL),('test_ui.py',BROWSER),('test_proposal.py',LOCAL),
    ('test_proposal_ui.py',BROWSER),('test_motivation.py',LOCAL),('test_motivation_ui.py',BROWSER),
    ('test_proposal_edges.py',LOCAL),('test_samples.py',LOCAL),('test_launch.py',BROWSER)]:
    print('\nRUN '+name,flush=True);started=time.perf_counter()
    result=subprocess.run([str(exe),str(HERE/'tests'/name)],cwd=ROOT)
    rows.append(dict(script=name,passed=result.returncode==0,seconds=round(time.perf_counter()-started,2)))
    (HERE/'_qa/suite_results.json').write_text(json.dumps(dict(passed=all(r['passed'] for r in rows),runs=rows),indent=2),encoding='utf-8')
    if result.returncode:raise SystemExit(result.returncode)
print('ALL ACCEPTANCE SCRIPTS PASSED',flush=True)
