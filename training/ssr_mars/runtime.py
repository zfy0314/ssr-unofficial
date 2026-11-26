"""Local authenticated RPC and phase/event recording."""
import contextlib, json, os, time, traceback
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Client, Listener
from pathlib import Path


def event(name, **data):
    row = dict(event=name, time=time.time(), pid=os.getpid(), **data)
    line = json.dumps(row, default=str)
    print(line, flush=True)
    if os.environ.get('SSR_EVENTS'):
        with open(os.environ['SSR_EVENTS'], 'a') as f:
            f.write(line + '\n')
    return row


@contextlib.contextmanager
def phase(name, **data):
    start = time.perf_counter()
    event('phase_start', phase=name, **data)
    try:
        yield
    finally:
        event('phase_end', phase=name, seconds=time.perf_counter()-start, **data)


def rpc(run, service, request, timeout=3600):
    run = Path(run)
    with Client(str(run / (service + '.sock')), family='AF_UNIX', authkey=(run/'rpc.key').read_bytes()) as conn:
        conn.send(request)
        if not conn.poll(timeout):
            raise TimeoutError(f'{service} RPC exceeded {timeout}s')
        result = conn.recv()
        if not result['ok']:
            raise RuntimeError(f"{service}: {result['error']}\n{result['traceback']}")
        return result['value']


def serve(run, service, handler, workers=1):
    run = Path(run)
    path = run/(service+'.sock')
    path.unlink(missing_ok=True)
    pool = ThreadPoolExecutor(max_workers=workers)
    def handle(conn):
        with conn:
            try:
                request = conn.recv()
                value = {'pid':os.getpid()} if request['op']=='ping' else handler(request)
                conn.send(dict(ok=True, value=value))
            except BaseException as e:
                event('request_error', service=service, error=repr(e), traceback=traceback.format_exc())
                conn.send(dict(ok=False, error=repr(e), traceback=traceback.format_exc()))
    with Listener(str(path), family='AF_UNIX', authkey=(run/'rpc.key').read_bytes()) as listener:
        os.chmod(path, 0o600)
        event('service_ready', service=service)
        while True:
            pool.submit(handle, listener.accept())
