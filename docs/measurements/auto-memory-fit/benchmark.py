import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument('root', type=Path)
parser.add_argument('--argusd', type=Path)
parser.add_argument('--only', nargs='+', default=['stock_default','stock_fit_on','stock_fit_off','argus_default','argus_working'])
parser.add_argument('--replicates', type=int, default=5)
args = parser.parse_args()
root=args.root.absolute()
model=root/'stories260K.gguf'
workloads={
    'short':'Once upon a time, a small red bird',
    'long':' '.join(['Once the red bird watched a green frog beside the river.']*2)+' The bird decided to',
}
def port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        return sock.getsockname()[1]
def req(p,path,body=None,timeout=15):
    request=urllib.request.Request('http://127.0.0.1:%d%s'%(p,path),
        data=json.dumps(body).encode() if body is not None else None,
        headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=timeout) as r:
        return json.load(r)
def startup(p,child,errlog,seconds=20):
    start=time.monotonic()
    while time.monotonic()-start<seconds:
        if child.poll() is not None: raise ValueError('process exited: %d'%child.returncode)
        if errlog.is_file():
            tail=errlog.read_text(errors='replace')[-4000:]
            if 'initial managed llama-server launch failed' in tail: raise ValueError('initial managed launch failed')
        try:
            return req(p,'/health',timeout=0.4), (time.monotonic()-start)*1000
        except (OSError, ValueError): time.sleep(0.05)
    raise TimeoutError('not ready after %.1f s'%seconds)
def procstats(pid):
    vals={}
    try: lines=Path('/proc/%d/status'%pid).read_text().splitlines()
    except OSError: return vals
    for l in lines:
        if l.startswith(('VmRSS:', 'VmHWM:', 'Threads:')):
            k,v=l.split(':',1)
            vals[k]=v.strip()
    return vals
def commandline(pid):
    try:
        return Path('/proc/%d/cmdline'%pid).read_bytes().decode().rstrip('\x00').split('\x00')
    except OSError: return []
def median_field(r,key):
    vals=[a[key] for a in r if a.get(key) is not None]
    return round(statistics.median(vals),3) if vals else None

summary={}
for mode in args.only:
    case=root/('run-'+mode+'-'+str(time.time_ns()))
    case.mkdir(exist_ok=True)
    log=case/'run.log'
    gateway=port()
    backend=gateway if mode.startswith('stock') else port()
    rows={k:[] for k in workloads}
    cfg=None
    if mode.startswith('stock'):
        argv=[str(root/'stock/build/bin/llama-server'),'-m',str(model),'--host','127.0.0.1','--port',str(backend)]
        if mode=='stock_fit_on':
            argv+=['--fit','on']
        elif mode=='stock_fit_off':
            argv+=['--fit','off']
        backend_log=log
    else:
        rt=case/'runtime'
        backend_log=rt/'llama-server.log'
        cfg={'llama_server_bin':str(root/'patched/build-cpu-portable/bin/llama-server'),
           'llama_server_model':str(model),'llama_server_port':backend,'host':'127.0.0.1','port':gateway}
        if mode=='argus_working':
            cfg.update(device_mode='cpu',num_ctx=128,kv_cache_type='f16',flash_attn='auto')
        cfg_path=case/'config.json'
        cfg_path.write_text(json.dumps(cfg))
        argv=[str(args.argusd or (root/'rust-target/debug/argusd')),'--config',str(cfg_path),
            '--runtime-dir',str(rt),'--manage-backend']
    entry=summary[mode]={'config':cfg,'launch_argv':argv}
    try:
        with log.open('w') as fd:
            env={k:v for k,v in os.environ.items() if not (k.startswith('ARGUS_') or k.startswith('LLAMA_ARG_'))}
            env.update(ARGUS_REPO_ROOT=str(root/'argus'),NO_PROXY='127.0.0.1,localhost')
            child=subprocess.Popen(argv, stdout=fd,stderr=subprocess.STDOUT,cwd=case,env=env,start_new_session=True)
            try:
                started=time.monotonic()
                _health,elapsed=startup(backend,child,log)
                entry['ready_ms']=round(elapsed,1)
                pid=child.pid if gateway==backend else int((rt/'backend.pid').read_text())
                entry['backend_argv']=commandline(pid)
                for i in range(-1,args.replicates):
                    for label in (workloads if i%2==0 else reversed(workloads)):
                        body={'prompt':workloads[label],'max_tokens':32,'temperature':0,'seed':42,
                              'cache_prompt':False,'stream':False}
                        start=time.perf_counter_ns()
                        response=req(gateway,'/v1/completions',body)
                        ms=(time.perf_counter_ns()-start)/1e6
                        if i<0: continue
                        usage=response.get('usage',{})
                        timing=response.get('timings') or response.get('choices',[{}])[0].get('timings') or {}
                        tokens=usage.get('completion_tokens')
                        rows[label].append({'prompt_tokens':usage.get('prompt_tokens'),'completion_tokens':tokens,
                            'wall_ms':ms,'wall_tokens_per_s':tokens*1000/ms if tokens else None,
                            'prefill_per_s':timing.get('prompt_per_second'),'decode_per_s':timing.get('predicted_per_second'),
                            'output_hash':hashlib.sha256(response['choices'][0]['text'].encode()).hexdigest()})
                entry['backend_memory']=procstats(pid)
                if pid!=child.pid: entry['gateway_memory']=procstats(child.pid)
            finally:
                with contextlib.suppress(ProcessLookupError): os.killpg(child.pid,signal.SIGTERM)
                try: child.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError): os.killpg(child.pid,signal.SIGKILL)
                    child.wait()
    except (OSError,ValueError,KeyError) as exc:
       entry['error']=str(exc)
       if isinstance(exc,urllib.error.HTTPError):
           entry['http_body']=exc.read().decode(errors='replace')[:500]
    entry['backend_log']=str(backend_log)
    if backend_log.is_file():
        t=backend_log.read_text(errors='replace')
        pats=('n_ctx_train','n_ctx\\s*=','n_ctx_per_seq','n_threads','llama_params_fit','fit_params','KV buffer size',
              'ggml.*type','type_k =','type_v =','error|failed','prompt eval time',' eval time','cache_prompt')
        entry['log_signals']=[l for l in t.splitlines() if any(re.search(p,l,re.I) for p in pats)][:32]
    entry['workloads']={k:{'runs':v,'median_wall_ms':median_field(v,'wall_ms'),
                           'median_wall_tokens_per_s':median_field(v,'wall_tokens_per_s'),
                           'median_prefill_per_s':median_field(v,'prefill_per_s'),
                           'median_decode_per_s':median_field(v,'decode_per_s')} for k,v in rows.items()}
    print(json.dumps({mode:entry}),flush=True)
out=root/('results-'+'-'.join(args.only)+'.json')
out.write_text(json.dumps(summary,indent=2))
