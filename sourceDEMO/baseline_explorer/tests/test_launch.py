"""Verify fresh startup and reuse of a running server without opening extra tabs."""
import json
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import launch

with patch.object(sys,'argv',['launch.py']),patch.object(launch.webbrowser,'open') as open_browser:
    launch.main()
    open_browser.assert_called_once_with('http://127.0.0.1:7862')
print('PASS Reuse running server and open its page',flush=True)
exe=Path(sys.executable)
log=HERE/'_qa/startup.log'
with log.open('w',encoding='utf-8') as handle:
    process=subprocess.Popen([str(exe),str(HERE/'launch.py'),'--port','7863','--no-browser'],stdout=handle,stderr=subprocess.STDOUT,creationflags=0x08000000)
    try:
        for _ in range(120):
            if launch.is_ready('http://127.0.0.1:7863'):break
            assert process.poll() is None,log.read_text(encoding='utf-8')
            time.sleep(.5)
        else:raise AssertionError('Fresh launcher did not become ready')
        print('PASS Fresh server starts in the existing CPU environment',flush=True)
    finally:
        process.terminate()
        process.wait(timeout=15)
(HERE/'_qa/startup_results.json').write_text(json.dumps(dict(passed=True,checks=['Reuse existing CPU server and open browser','Fresh startup through local environment'])),encoding='utf-8')
