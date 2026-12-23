"""Start the local CPU explorer and open the browser only when it is ready."""
import argparse
import json
import threading
import time
import urllib.error
import urllib.request
import webbrowser


def is_ready(url):
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url+'/api/health',timeout=1) as response:
            data=json.load(response)
        return data.get('ok') is True and data.get('device')=='cpu'
    except (OSError,ValueError,urllib.error.URLError):
        return False


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=7862)
    parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args()
    url=f'http://127.0.0.1:{args.port}'
    if is_ready(url):
        print('Explorer already running: '+url,flush=True)
        if not args.no_browser:webbrowser.open(url)
        return
    if not args.no_browser:
        def open_when_ready():
            for _ in range(120):
                if is_ready(url):
                    webbrowser.open(url)
                    return
                time.sleep(.5)
        threading.Thread(target=open_when_ready,daemon=True).start()
    from server import app
    import uvicorn
    print('CPU explorer: '+url+' (Ctrl+C to stop)',flush=True)
    uvicorn.run(app,host='127.0.0.1',port=args.port,log_level='warning')


if __name__=='__main__':
    main()
